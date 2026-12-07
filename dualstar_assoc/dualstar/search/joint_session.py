"""Versioned, candidate-only comparison of baseline and joint TCA bounds.

The shared session owns initialization, fitting, tree splits and recovery. The
method lives in the hashed configuration, so each checkpoint binds one arm.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import psutil

from dualstar.search.assignment import (
    competition_assignment, integer_assignment, lower_cost_float, quantize_lower_costs,
)
from dualstar.search.coverage import _cell_from_node
from dualstar.search.joint_b1 import joint_b1_cost_lower
from dualstar.search.session import NumericSearchConfig, _Session
from dualstar.utils import local_time, sha256_file, write_json


METHOD_SESSION_VERSION = "tca-method-coverage-search-v1"
BOUND_METHODS = ("b0_b1_v1", "joint_b1_v2")


@dataclass(frozen=True)
class MethodSearchConfig(NumericSearchConfig):
    bound_method: str = "joint_b1_v2"
    method_session_version: str = METHOD_SESSION_VERSION

    def validate(self):
        super().validate()
        if self.bound_method not in BOUND_METHODS:
            raise ValueError("Unknown TCA bound method")
        if self.method_session_version != METHOD_SESSION_VERSION:
            raise ValueError("Unknown TCA method session version")


class _MethodSession(_Session):
    def __init__(self, path, output, config, task_sha256, resume):
        config.validate()
        super().__init__(path, output, config, task_sha256, resume)
        if resume and self.state["events"]:
            # The legacy parent spreads the pending reservation over the event
            # so pending.kind replaces the event type. Normalize only here.
            event = self.state["events"][-1]
            if event["kind"] in {"node_step", "center_fit", "initial_fit", "initial_ranking"}:
                event["operation_kind"] = event["kind"]
                event["kind"] = "interrupted_operation"
        self._budget_deadline = self.deadline
        self.state["timing"].setdefault("queue", 0.)
        self._verify_method_nodes()

    def reserve(self, kind, deadline, attempt_id=None):
        # A hard interruption keeps the full logical reservation even when the
        # outer worker stops earlier to leave time for final ledger publication.
        if kind in {"node_step", "center_fit"}:
            deadline = self._budget_deadline
        super().reserve(kind, deadline, attempt_id)

    def _verify_method_nodes(self):
        for node in self.state["nodes"].values():
            if node["bound_status"] == "numerical_bound_only" and (
                node.get("bound_method") != self.config.bound_method
                or node.get("bound_revision") != METHOD_SESSION_VERSION
            ):
                raise ValueError("Evaluated cell has a different bound method or version")

    def save(self):
        self._verify_method_nodes()
        super().save()

    def evaluate(self, node):
        if self.config.bound_method == "b0_b1_v1":
            super().evaluate(node)
        else:
            cell = _cell_from_node(node)
            started = time.monotonic()
            fallback_reason = None
            try:
                bounds = joint_b1_cost_lower(
                    self.batch, cell, v_floor=self.config.v_floor,
                )
            except (ArithmeticError, ValueError) as exc:
                # This is a queue-only numeric route. An arithmetic problem may
                # lose work, but must never manufacture a positive lower bound.
                zero = np.zeros((self.batch.n_a, self.batch.n_b), dtype=np.float64)
                bounds = SimpleNamespace(edge_lower=zero, baseline_edge_lower=zero)
                fallback_reason = f"{type(exc).__name__}: {exc}"
            node["bound_seconds"] = time.monotonic() - started
            self.state["timing"]["bound"] += node["bound_seconds"]
            costs = quantize_lower_costs(bounds.edge_lower, scale_bits=self.config.scale_bits)
            started = time.monotonic()
            ordinary = integer_assignment(costs)
            node["assignment_seconds"] = time.monotonic() - started
            self.state["timing"]["assignment"] += node["assignment_seconds"]
            if not ordinary.feasible or not ordinary.dual_verified:
                raise AssertionError("Joint finite matrix has no verified ordinary assignment")
            node.update(
                lower_all_integer=ordinary.integer_cost,
                lower_all_float=lower_cost_float(ordinary.integer_cost, scale_bits=self.config.scale_bits),
                assignment_mapping=list(ordinary.mapping), assignment_dual_verified=True,
                joint_baseline_positive_edges=int(np.count_nonzero(bounds.baseline_edge_lower)),
                joint_tightened_edges=int(np.count_nonzero(bounds.edge_lower > bounds.baseline_edge_lower)),
                combined_positive_edges=int(np.count_nonzero(bounds.edge_lower)),
                bound_status="numerical_bound_only",
            )
            if fallback_reason is not None:
                node["numeric_zero_fallback_reason"] = fallback_reason
            incumbent = self.state["incumbent"]
            if incumbent is not None:
                started = time.monotonic()
                competition = competition_assignment(costs, incumbent["mapping_columns"])
                node["competition_seconds"] = time.monotonic() - started
                self.state["timing"]["competition"] += node["competition_seconds"]
                competing = competition.competing
                if not competing.feasible or not competing.dual_verified:
                    raise AssertionError("Joint finite matrix has no verified competing assignment")
                node.update(
                    competition_incumbent_version=self.state["incumbent_version"],
                    lower_comp_integer=competing.integer_cost,
                    lower_comp_float=lower_cost_float(competing.integer_cost, scale_bits=self.config.scale_bits),
                    competing_mapping=list(competing.mapping),
                    forbidden_assignments=[
                        {"mapping": list(result.mapping), "integer_cost": result.integer_cost,
                         "dual_verified": result.dual_verified}
                        for result in competition.forbidden_edge_results
                    ],
                )
        node.update(bound_method=self.config.bound_method, bound_revision=METHOD_SESSION_VERSION)


def search_method(public_path: Path, output: Path, *, config: MethodSearchConfig | None = None,
                  task_sha256: str = "artificial_method_comparison", resume: bool = False,
                  stop_after_steps: int | None = None, stop_deadline: float | None = None) -> dict:
    """Run either arm with the shared cumulative search and recovery contract."""
    config = config or MethodSearchConfig()
    config.validate()
    if stop_after_steps is not None and (type(stop_after_steps) is not int or stop_after_steps < 0):
        raise ValueError("stop_after_steps must be a nonnegative integer")
    if stop_deadline is not None and not math.isfinite(stop_deadline):
        raise ValueError("stop_deadline must be a finite monotonic timestamp")
    session = _MethodSession(public_path, output, config, task_sha256, resume)
    if stop_deadline is not None:
        session.deadline = min(session.deadline, stop_deadline)
    steps = 0
    reason = "frontier_exhausted_unresolved"
    try:
        session.save()
        if not session.state["initialization"]["done"] and time.monotonic() < session.deadline:
            session.initialize()
            session.save()
        while True:
            rss = psutil.Process().memory_info().rss / 1024**2
            session.state["peak_rss_mib"] = max(session.state["peak_rss_mib"], rss)
            if rss > config.max_rss_mib:
                reason = "memory_limit"
                break
            if time.monotonic() >= session.deadline:
                reason = "time_limit"
                break
            if stop_after_steps is not None and steps >= stop_after_steps:
                reason = "step_pause"
                break
            queue_started = time.monotonic()
            active = [node for node in session.state["nodes"].values() if node["status"] == "active"]
            if not active:
                session.state["timing"]["queue"] += time.monotonic() - queue_started
                break
            node, used_depth_probe = session.select_node(active)
            session.state["timing"]["queue"] += time.monotonic() - queue_started
            session.reserve("node_step", session.deadline)
            reason = session.step(node)
            session.state["pending_operation"] = None
            steps += 1
            session.state["steps"] += 1
            session.state["zero_bound_depth_probe_count"] += int(used_depth_probe)
            if steps % config.checkpoint_every == 0 or reason in {"incumbent_restart", "node_limit"}:
                session.save()
            if reason == "node_limit":
                break
        return session.publish(reason, steps)
    except BaseException as exc:
        write_json(Path(output) / "failure.json", {
            "recorded_at": local_time(), "status": "failed", "error_type": type(exc).__name__,
            "error": str(exc), "checkpoint_sha256": sha256_file(session.checkpoint) if session.checkpoint.is_file() else None,
            "bound_method": config.bound_method, "method_session_version": METHOD_SESSION_VERSION,
            "interval_certified": False, "confirmed_match": False,
        })
        raise
