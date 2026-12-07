"""Persistent candidate-only TCA exploration. Float bounds never remove cells.

This diagnostic shares one cumulative wall budget across initialization, cell
bounds, center proposals, fitting, fresh-input replay and checkpoint I/O. Atomic
operations can overrun that soft deadline; this is not the production runner.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import importlib.metadata
import itertools
import math
from pathlib import Path
import platform
import time

import numpy as np
import psutil

from dualstar.baselines.g0 import _json_safe, _ranking_score
from dualstar.geometry.objective import observations_for_mapping
from dualstar.geometry.refinement import fit_mapping
from dualstar.io.v3_reader import read_scene
from dualstar.runner import _solver_sources
from dualstar.search.assignment import (
    competition_assignment, integer_assignment, lower_cost_float, quantize_lower_costs,
)
from dualstar.search.b1 import combined_cost_lower
from dualstar.search.candidates import fit_center_mapping, propose_center_mappings
from dualstar.search.coverage import _cell_from_node, _node, _write_ledger, verify_coverage
from dualstar.search.pose_charts import root_cells, split_cell
from dualstar.utils import canonical_hash, local_time, read_json, sha256_file, write_json
from dualstar.verification import verify_candidate


SCHEMA = "tca-persistent-numeric-search-v1"


@dataclass(frozen=True)
class NumericSearchConfig:
    max_seconds: float = 60.
    max_nodes: int = 256  # Total created nodes across incumbent epochs.
    min_halfwidth: float = 2.**-8
    max_new_mapping_refines: int = 64
    initial_mapping_limit: int = 8
    initial_budget_fraction: float = .20
    refine_depth_stride: int = 5
    seed: int = 20261117
    five_point_subsets: int = 1
    max_nfev: int = 200
    ftol: float = 1e-10
    xtol: float = 1e-10
    gtol: float = 1e-10
    v_floor: float = 1e-24
    scale_bits: int = 32
    normalization_tolerance: float = 1e-8
    max_rss_mib: int = 2048
    checkpoint_every: int = 16
    zero_bound_depth_stride: int = 0

    def validate(self):
        positive = ("max_seconds", "v_floor", "ftol", "xtol", "gtol", "normalization_tolerance")
        if any(not math.isfinite(getattr(self, key)) or getattr(self, key) <= 0 for key in positive):
            raise ValueError("Budgets, tolerances and variance floor must be finite and positive")
        for key, minimum in (("max_nodes", 24), ("max_new_mapping_refines", 0),
                             ("initial_mapping_limit", 0), ("refine_depth_stride", 1),
                             ("five_point_subsets", 0), ("max_nfev", 1), ("max_rss_mib", 1),
                             ("checkpoint_every", 1)):
            if type(getattr(self, key)) is not int or getattr(self, key) < minimum:
                raise ValueError(f"Invalid {key}")
        if self.max_new_mapping_refines > 64 or self.initial_mapping_limit > 8:
            raise ValueError("mapping_generator_v1 allows at most 64 mappings and 8 initial fits")
        if type(self.seed) is not int or type(self.scale_bits) is not int or not 0 <= self.scale_bits <= 64:
            raise ValueError("Invalid seed or scale_bits")
        if not math.isfinite(self.min_halfwidth) or not 0 <= self.min_halfwidth <= 1:
            raise ValueError("Invalid min_halfwidth")
        if not math.isfinite(self.initial_budget_fraction) or not 0 <= self.initial_budget_fraction <= .20:
            raise ValueError("initial_budget_fraction must be in [0,.20]")
        if (type(self.zero_bound_depth_stride) is not int or self.zero_bound_depth_stride < 0
                or self.zero_bound_depth_stride == 1):
            raise ValueError("zero_bound_depth_stride must be zero or an integer >= 2")


def _roots(version: int) -> dict:
    nodes = {cell.cell_id: _node(cell) for cell in root_cells()}
    for node in nodes.values():
        node.update(incumbent_version=version, proposals=None, refine_considered=False,
                    competition_incumbent_version=None, lower_comp_integer=None,
                    lower_comp_float=None, competing_mapping=None, forbidden_assignments=[])
    return nodes


def verify_session_state(state: dict, config: NumericSearchConfig) -> dict:
    """Check version/attempt invariants in addition to geometric coverage."""
    coverage = verify_coverage(state["nodes"])
    version, incumbent = state["incumbent_version"], state["incumbent"]
    if type(version) is not int or version < 0 or (incumbent is None) != (version == 0):
        raise ValueError("Invalid incumbent version")
    n = state["n"]
    candidates = state["candidates"]
    mappings = [tuple(row["mapping_columns"]) for row in candidates]
    if (len(set(mappings)) != len(mappings) or len(mappings) > config.max_new_mapping_refines
            or any(sorted(mapping) != list(range(n)) for mapping in mappings)):
        raise ValueError("Attempted mappings must be distinct full permutations within the budget")
    feasible = []
    pending = state.get("pending_operation")
    if pending is not None:
        if (pending.get("kind") not in {"initial_ranking", "initial_fit", "center_fit", "node_step"}
                or not math.isfinite(pending.get("reserved_seconds", float("nan")))
                or pending["reserved_seconds"] < 0):
            raise ValueError("Invalid pending operation")
        attempt_id = pending.get("attempt_id")
        if attempt_id is not None and (type(attempt_id) is not int or attempt_id not in range(len(candidates))
                                      or candidates[attempt_id]["status"] != "started"):
            raise ValueError("Pending fit and candidate attempt disagree")
    for index, candidate in enumerate(candidates):
        if candidate["attempt_id"] != index:
            raise ValueError("Candidate attempt IDs are not contiguous")
        if candidate["status"] not in {"started", "interrupted", "failed", "no_pose", "infeasible_pose", "feasible"}:
            raise ValueError("Invalid candidate attempt status")
        if candidate["status"] == "feasible":
            if ((candidate.get("fresh_input_replay") or {}).get("status") != "passed"
                    or not math.isfinite(candidate["upper_J"]) or candidate["upper_J"] < 0):
                raise ValueError("A feasible upper bound lacks successful fresh-input replay")
            feasible.append(candidate)
        if candidate["status"] == "started" and (pending is None or pending.get("attempt_id") != index):
            raise ValueError("An unfinished fit must retain its pending reservation")
    if incumbent is not None:
        if not feasible or incumbent["attempt_id"] not in range(len(candidates)):
            raise ValueError("Incumbent has no feasible candidate")
        chosen = candidates[incumbent["attempt_id"]]
        if (chosen["status"] != "feasible" or chosen["mapping_columns"] != incumbent["mapping_columns"]
                or chosen["upper_J"] != incumbent["upper_J"]
                or incumbent["upper_J"] != min(row["upper_J"] for row in feasible)):
            raise ValueError("Incumbent and best replayed candidate disagree")
    elif feasible:
        raise ValueError("A feasible candidate was not adopted")
    for node in state["nodes"].values():
        if node["incumbent_version"] != version:
            raise ValueError("Cell belongs to a stale incumbent version")
        evaluated = node["bound_status"] == "numerical_bound_only"
        if evaluated and incumbent is not None:
            if (node["competition_incumbent_version"] != version
                    or type(node["lower_comp_integer"]) is not int or node["lower_comp_integer"] < 0
                    or not math.isfinite(node["lower_comp_float"])
                    or node["lower_comp_float"] != lower_cost_float(node["lower_comp_integer"], scale_bits=config.scale_bits)
                    or len(node["forbidden_assignments"]) != n):
                raise ValueError("Stale or missing competing bound")
            competing_mapping = node["competing_mapping"]
            if (not isinstance(competing_mapping, list)
                    or sorted(competing_mapping) != list(range(n))):
                raise ValueError("Competing result is not a complete permutation")
            if node["competing_mapping"] == incumbent["mapping_columns"]:
                raise ValueError("Competing mapping equals the excluded incumbent")
        elif (node["competition_incumbent_version"] is not None
              or node["lower_comp_integer"] is not None or node["lower_comp_float"] is not None):
            raise ValueError("Unevaluated or incumbent-free cell has a competing bound")
    if not math.isfinite(state["elapsed_seconds"]) or state["elapsed_seconds"] < 0:
        raise ValueError("Invalid cumulative elapsed time")
    if type(state.get("steps")) is not int or state["steps"] < 0:
        raise ValueError("Invalid cumulative search steps")
    stride = config.zero_bound_depth_stride
    max_probes = state["steps"] // stride if stride else 0
    if (type(state.get("zero_bound_depth_probe_count")) is not int
            or not 0 <= state["zero_bound_depth_probe_count"] <= max_probes):
        raise ValueError("Invalid cumulative zero-bound depth-probe count")
    archived_nodes = sum(archive["coverage"]["node_count"] for archive in state["archives"])
    if (type(state["total_created_nodes"]) is not int
            or state["total_created_nodes"] != archived_nodes + coverage["node_count"]):
        raise ValueError("Total node count differs from archived and active trees")
    initialization = state["initialization"]
    if (initialization["ranked"] < 0 or initialization["fit_cursor"] < 0
            or initialization["fit_cursor"] > len(initialization["selected_mappings"])
            or initialization["ranked"] > math.factorial(n)
            or initialization["elapsed_seconds"] < 0):
        raise ValueError("Invalid initialization cursor")
    return coverage


class _Session:
    def __init__(self, path, output, config, task_sha256, resume):
        self.started = self.accounted_at = time.monotonic()
        self.path, self.output, self.config = Path(path), Path(output), config
        self.batch = read_scene(self.path, normalization_tolerance=config.normalization_tolerance)
        self.batch.require_core(k_supported=(2, 3))
        self.sources = _solver_sources()
        self.semantic = {
            "schema_version": SCHEMA, "scene_id": self.batch.scene_id,
            "input_hash": self.batch.input_hash, "task_sha256": task_sha256,
            "source_hash": canonical_hash(self.sources), "config": asdict(config),
            "mapping_generator": "persistent_center_diagnostic_v1",
            "initialization_contract": "All permutations ranked within 20% allocation or center-only fallback with ranking_complete=false; no partial ranking advertised as global top8.",
            "quality_gate_policy": "Core input validation, finite pose/J and fresh positive-depth replay; Jacobian/depth conditioning recorded as diagnostics; confirmation gates not calibrated.",
            "queue_rule": ("periodic_depth_preference_for_tied_evaluated_zero_competition"
                           if config.zero_bound_depth_stride else
                           "L_comp_if_incumbent_else_L_all_then_unevaluated_then_depth_then_cell_id"),
            "pruning": False, "confirmation_policy": "candidate_only",
            "python": platform.python_version(),
            "packages": {key: importlib.metadata.version(key) for key in
                         ("numpy", "scipy", "opencv-python-headless", "threadpoolctl")},
        }
        self.semantic_hash = canonical_hash(self.semantic)
        self.output.mkdir(parents=True, exist_ok=True)
        self.checkpoint = self.output / "checkpoint.json"
        self.journal = self.output / "operation.json"
        self.generation = 0
        if resume:
            saved = read_json(self.checkpoint)
            if (saved.get("semantic") != self.semantic or saved.get("semantic_hash") != self.semantic_hash
                    or saved.get("source_files") != self.sources
                    or saved.get("state_hash") != canonical_hash(saved.get("state"))):
                raise ValueError("Resume rejected: source/input/config/task/checkpoint changed")
            self.state = saved["state"]
            self.generation = saved["generation"]
            self.checkpoint_digest = sha256_file(self.checkpoint)
            if ((self.output / "summary.json").exists() or (self.output / "cells.jsonl").exists()) and not self.state["published_artifacts"]:
                raise ValueError("Resume rejected: uncommitted published artifacts exist")
            for name, digest in self.state["published_artifacts"].items():
                if not (self.output / name).is_file() or sha256_file(self.output / name) != digest:
                    raise ValueError("Resume rejected: published artifact changed")
            for archive in self.state["archives"]:
                archive_path = self.output / archive["file"]
                if not archive_path.is_file() or sha256_file(archive_path) != archive["sha256"]:
                    raise ValueError("Resume rejected: archived incumbent coverage changed")
            verify_session_state(self.state, config)
            if self.journal.is_file():
                journal = read_json(self.journal)
                if (journal.get("semantic_hash") != self.semantic_hash
                        or journal.get("payload_hash") != canonical_hash(journal.get("payload"))):
                    raise ValueError("Resume rejected: operation journal identity/content changed")
                payload = journal["payload"]
                generation = payload["checkpoint_generation"]
                if (type(generation) is not int or generation > self.generation
                        or (generation == self.generation and payload["checkpoint_sha256"] != self.checkpoint_digest)):
                    raise ValueError("Resume rejected: operation journal/checkpoint mismatch")
                if generation == self.generation:
                    if self.state["pending_operation"] is not None:
                        raise ValueError("Resume rejected: conflicting pending operations")
                    elapsed = payload["elapsed_seconds"]
                    if not math.isfinite(elapsed) or elapsed < self.state["elapsed_seconds"]:
                        raise ValueError("Resume rejected: operation journal elapsed time regressed")
                    self.state["elapsed_seconds"] = elapsed
                    self.state["pending_operation"] = payload["operation"]
                    verify_session_state(self.state, config)
            pending = self.state["pending_operation"]
            if pending is not None:
                # A killed optimizer must not regain its unmeasured allocation.
                self.state["elapsed_seconds"] += pending["reserved_seconds"]
                if pending.get("attempt_id") is not None:
                    self.state["candidates"][pending["attempt_id"]]["status"] = "interrupted"
                self.state["events"].append({"kind": "interrupted_operation", **pending})
                if pending["kind"].startswith("initial"):
                    self.state["initialization"]["done"] = True
                self.state["pending_operation"] = None
        else:
            if any(self.output.iterdir()):
                raise ValueError("Output directory must be new or empty")
            self.state = {
                "n": self.batch.n_a, "nodes": _roots(0), "incumbent_version": 0,
                "incumbent": None, "candidates": [], "archives": [], "events": [],
                "elapsed_seconds": 0., "steps": 0, "zero_bound_depth_probe_count": 0,
                "total_created_nodes": 24,
                "initialization": {"done": False, "ranked": 0, "ranking_complete": False,
                                   "ranked_top": [], "selected_mappings": [],
                                   "fit_cursor": 0, "elapsed_seconds": 0.},
                "timing": {key: 0. for key in ("ranking", "bound", "assignment", "competition",
                                               "proposal", "fit", "replay", "io")},
                "pending_operation": None, "published_artifacts": {}, "peak_rss_mib": 0.,
            }
        self.deadline = self.started + max(0., config.max_seconds - self.state["elapsed_seconds"])

    def account(self):
        now = time.monotonic()
        self.state["elapsed_seconds"] += now - self.accounted_at
        self.accounted_at = now

    def save(self):
        started = time.monotonic()
        self.account()
        verify_session_state(self.state, self.config)
        self.generation += 1
        write_json(self.checkpoint, {
            "schema_version": SCHEMA, "generation": self.generation,
            "recorded_at": local_time(), "semantic": self.semantic,
            "semantic_hash": self.semantic_hash, "source_files": self.sources,
            "state": self.state, "state_hash": canonical_hash(self.state),
        })
        self.checkpoint_digest = sha256_file(self.checkpoint)
        if self.journal.is_file():
            journal = read_json(self.journal)
            if journal["payload"]["checkpoint_generation"] < self.generation:
                self.journal.unlink()
        self.state["timing"]["io"] += time.monotonic() - started

    def reserve(self, kind, deadline, attempt_id=None):
        self.state["pending_operation"] = {
            "kind": kind, "attempt_id": attempt_id,
            "reserved_seconds": max(0., deadline - time.monotonic()),
        }
        if kind == "node_step":
            # Constant-size write-ahead budget journal. A killed node operation
            # restores the last complete covering tree and consumes the unused
            # allocation; no uncommitted work gains wall time on resume.
            started = time.monotonic()
            self.account()
            payload = {
                "checkpoint_generation": self.generation,
                "checkpoint_sha256": self.checkpoint_digest,
                "elapsed_seconds": self.state["elapsed_seconds"],
                "operation": self.state["pending_operation"],
            }
            write_json(self.journal, {"semantic_hash": self.semantic_hash,
                                      "payload": payload, "payload_hash": canonical_hash(payload)})
            self.state["timing"]["io"] += time.monotonic() - started
        else:
            # Fits and initialization cursors are committed before execution.
            self.save()

    def _adopt(self, row):
        old = self.state["incumbent"]
        if old is not None and row["upper_J"] >= old["upper_J"]:
            return False
        different = old is None or old["mapping_columns"] != row["mapping_columns"]
        if different:
            if self.state["total_created_nodes"] + 24 > self.config.max_nodes:
                raise ValueError("Insufficient node budget to restart a complete 24-root epoch")
            version = self.state["incumbent_version"]
            archive = {"incumbent_version": version, "incumbent": old,
                       "nodes": self.state["nodes"], "coverage": verify_coverage(self.state["nodes"])}
            name = f"epochs/{version:04d}_{canonical_hash(archive)[:16]}.json"
            write_json(self.output / name, archive)
            self.state["archives"].append({"file": name, "sha256": sha256_file(self.output / name),
                                           "incumbent_version": version,
                                           "coverage": archive["coverage"]})
            self.state["incumbent_version"] += 1
            self.state["nodes"] = _roots(self.state["incumbent_version"])
            self.state["total_created_nodes"] += 24
        self.state["incumbent"] = {key: row[key] for key in ("attempt_id", "mapping_columns", "upper_J")}
        self.state["events"].append({"kind": "incumbent_update", "attempt_id": row["attempt_id"],
                                     "incumbent_version": self.state["incumbent_version"],
                                     "mapping_changed": different, "upper_J": row["upper_J"]})
        return different

    def fit(self, mapping, cell, deadline, *, initial=False, center_J=None):
        mapping = tuple(mapping)
        if any(tuple(row["mapping_columns"]) == mapping for row in self.state["candidates"]):
            return False
        if len(self.state["candidates"]) >= self.config.max_new_mapping_refines or time.monotonic() >= deadline:
            return False
        incumbent = self.state["incumbent"]
        needs_new_epoch = incumbent is None or incumbent["mapping_columns"] != list(mapping)
        if needs_new_epoch and self.state["total_created_nodes"] + 24 > self.config.max_nodes:
            return False
        row = {"attempt_id": len(self.state["candidates"]), "mapping_columns": list(mapping),
               "mapping_ids": [[int(a), int(self.batch.tracklet_ids_b[j])]
                               for a, j in zip(self.batch.tracklet_ids_a, mapping)],
               "source_cell_id": cell.cell_id if cell else None,
               "source_incumbent_version": self.state["incumbent_version"],
               "center_J": center_J, "status": "started", "fresh_input_replay": None}
        self.state["candidates"].append(row)
        self.reserve("initial_fit" if initial else "center_fit", deadline, row["attempt_id"])
        started = time.monotonic()
        kwargs = {key: getattr(self.config, key) for key in
                  ("five_point_subsets", "max_nfev", "ftol", "xtol", "gtol", "v_floor")}
        try:
            if cell is None:
                feasible, any_pose, diagnostics = fit_mapping(
                    observations_for_mapping(self.batch, mapping), input_hash=self.batch.input_hash,
                    global_seed=self.config.seed, seed_family="shared_mapping_fit_v1", deadline=deadline, **kwargs)
            else:
                feasible, any_pose, diagnostics = fit_center_mapping(
                    self.batch, cell, mapping, seed=self.config.seed, deadline=deadline, **kwargs)
            row["fit_diagnostics"] = _json_safe(diagnostics)
            candidate = feasible if feasible is not None else any_pose
            row["status"] = "no_pose" if candidate is None else "infeasible_pose"
            if diagnostics.get("timed_out") and feasible is None:
                row["status"] = "interrupted"
            if candidate is not None and candidate.objective is not None and math.isfinite(candidate.objective.J):
                row.update(J=float(candidate.objective.J), q=candidate.objective.q,
                           pose={"R": candidate.rotation.tolist(), "t": candidate.translation.tolist()},
                           pose_source=candidate.source,
                           geometry_diagnostics=_json_safe(getattr(candidate, "diagnostics", {})))
        except Exception as exc:
            row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            self.state["pending_operation"] = None
            raise
        finally:
            elapsed = time.monotonic() - started
            row["fit_seconds"] = elapsed
            self.state["timing"]["fit"] += elapsed
        changed = False
        if feasible is not None and "J" in row:
            started = time.monotonic()
            try:
                replay = verify_candidate(self.path, {
                    "input_hash": self.batch.input_hash, "predicted_mapping": row["mapping_ids"],
                    "pose": row["pose"], "J": row["J"],
                }, v_floor=self.config.v_floor, normalization_tolerance=self.config.normalization_tolerance)
                row.update(status="feasible", fresh_input_replay=replay,
                           upper_J=max(row["J"], replay["J"]))
            except ValueError as exc:
                if sha256_file(self.path) != self.batch.input_hash:
                    raise ValueError("Public input changed during candidate replay") from exc
                row.update(status="infeasible_pose", fresh_input_replay={"status": "failed", "error": str(exc)})
            finally:
                elapsed = time.monotonic() - started
                row["replay_seconds"] = elapsed
                self.state["timing"]["replay"] += elapsed
            if row["status"] == "feasible":
                changed = self._adopt(row)
        self.state["pending_operation"] = None
        return changed

    def initialize(self):
        initial = self.state["initialization"]
        allocation = self.config.max_seconds * self.config.initial_budget_fraction
        deadline = min(self.deadline, time.monotonic() + max(0., allocation - initial["elapsed_seconds"]))
        started = time.monotonic()
        try:
            if self.config.initial_mapping_limit == 0:
                initial["done"] = True
            elif not initial["ranking_complete"] and initial["ranked"] < math.factorial(self.batch.n_a):
                self.reserve("initial_ranking", deadline)
                ranking_started = time.monotonic()
                ranked = [(float(score), tuple(mapping)) for score, mapping in initial["ranked_top"]]
                prepared = observations_for_mapping(self.batch, range(self.batch.n_a))
                remaining = itertools.islice(itertools.permutations(range(self.batch.n_a)), initial["ranked"], None)
                for mapping in remaining:
                    if time.monotonic() >= deadline:
                        break
                    score, _ = _ranking_score(self.batch, mapping, self.config.v_floor, prepared=prepared)
                    initial["ranked"] += 1
                    if math.isfinite(score):
                        ranked.append((score, mapping))
                        ranked.sort()
                        del ranked[self.config.initial_mapping_limit:]
                    initial["ranked_top"] = [[score, list(value)] for score, value in ranked]
                    if initial["ranked"] % 256 == 0:
                        self.save()
                initial["ranking_complete"] = initial["ranked"] == math.factorial(self.batch.n_a)
                initial["selected_mappings"] = [list(mapping) for _, mapping in ranked] if initial["ranking_complete"] else []
                self.state["timing"]["ranking"] += time.monotonic() - ranking_started
                self.state["pending_operation"] = None
            selected = initial["selected_mappings"]
            while initial["fit_cursor"] < len(selected) and time.monotonic() < deadline:
                mapping = selected[initial["fit_cursor"]]
                initial["fit_cursor"] += 1
                self.fit(mapping, None, deadline, initial=True)
            initial["done"] = True
        finally:
            initial["elapsed_seconds"] += time.monotonic() - started

    def evaluate(self, node):
        started = time.monotonic()
        bounds = combined_cost_lower(self.batch, _cell_from_node(node), v_floor=self.config.v_floor)
        node["bound_seconds"] = time.monotonic() - started
        self.state["timing"]["bound"] += node["bound_seconds"]
        costs = quantize_lower_costs(bounds.edge_lower, scale_bits=self.config.scale_bits)
        started = time.monotonic()
        ordinary = integer_assignment(costs)
        node["assignment_seconds"] = time.monotonic() - started
        self.state["timing"]["assignment"] += node["assignment_seconds"]
        if not ordinary.feasible or not ordinary.dual_verified:
            raise AssertionError("Finite complete edge matrix has no verified assignment")
        node.update(lower_all_integer=ordinary.integer_cost,
                    lower_all_float=lower_cost_float(ordinary.integer_cost, scale_bits=self.config.scale_bits),
                    assignment_mapping=list(ordinary.mapping), assignment_dual_verified=True,
                    b0_positive_edges=int(np.count_nonzero(bounds.b0.edge_lower)),
                    b1_positive_edges=int(np.count_nonzero(bounds.b1.edge_lower)),
                    combined_positive_edges=int(np.count_nonzero(bounds.edge_lower)),
                    bound_status="numerical_bound_only")
        incumbent = self.state["incumbent"]
        if incumbent is not None:
            started = time.monotonic()
            competition = competition_assignment(costs, incumbent["mapping_columns"])
            node["competition_seconds"] = time.monotonic() - started
            self.state["timing"]["competition"] += node["competition_seconds"]
            competing = competition.competing
            if not competing.feasible or not competing.dual_verified:
                raise AssertionError("N>=5 finite complete matrix must have a verified competitor")
            node.update(competition_incumbent_version=self.state["incumbent_version"],
                        lower_comp_integer=competing.integer_cost,
                        lower_comp_float=lower_cost_float(competing.integer_cost, scale_bits=self.config.scale_bits),
                        competing_mapping=list(competing.mapping), forbidden_assignments=[
                            {"mapping": list(result.mapping), "integer_cost": result.integer_cost,
                             "dual_verified": result.dual_verified}
                            for result in competition.forbidden_edge_results])

    def priority(self, node):
        lower = (node["lower_comp_integer"] if self.state["incumbent"] is not None
                 else node["lower_all_integer"])
        return (0 if lower is None else lower, node["bound_status"] != "not_evaluated",
                node["depth"], node["cell_id"])

    def select_node(self, active):
        normal = min(active, key=self.priority)
        stride = self.config.zero_bound_depth_stride
        # Use cumulative steps so resuming or replacing an incumbent does not restart the cadence.
        if (self.state["incumbent"] is None or not stride
                or (self.state["steps"] + 1) % stride != 0
                or normal["bound_status"] != "numerical_bound_only"
                or normal["lower_comp_integer"] != 0):
            return normal, False
        tied_zero = [node for node in active
                     if node["bound_status"] == "numerical_bound_only"
                     and node["lower_comp_integer"] == 0]
        if len(tied_zero) < 2:
            return normal, False
        deepest = min(tied_zero, key=lambda node: (-node["depth"], node["cell_id"]))
        return deepest, deepest is not normal

    def step(self, node):
        if node["bound_status"] == "not_evaluated":
            self.evaluate(node)
            return "evaluated"  # Re-sort before expanding the newly known bound.
        cell = _cell_from_node(node)
        at_width = float(np.max(cell.halfwidth)) <= self.config.min_halfwidth
        if node["proposals"] is None:
            started = time.monotonic()
            incumbent = self.state["incumbent"]
            proposals = propose_center_mappings(
                self.batch, cell, incumbent=incumbent["mapping_columns"] if incumbent else None,
                v_floor=self.config.v_floor)
            node["proposals"] = [{"mapping_columns": list(p.mapping), "center_J": p.cost} for p in proposals]
            node["proposal_seconds"] = time.monotonic() - started
            self.state["timing"]["proposal"] += node["proposal_seconds"]
        if not node["refine_considered"]:
            node["refine_considered"] = True
            if cell.depth == 0 or cell.depth % self.config.refine_depth_stride == 0 or at_width:
                attempted = {tuple(row["mapping_columns"]) for row in self.state["candidates"]}
                proposal = next((p for p in node["proposals"] if tuple(p["mapping_columns"]) not in attempted), None)
                if proposal is not None and self.fit(proposal["mapping_columns"], cell, self.deadline, center_J=proposal["center_J"]):
                    return "incumbent_restart"
        if at_width:
            node["status"] = "unresolved"
            return "unresolved"
        if self.state["total_created_nodes"] + 2 > self.config.max_nodes:
            return "node_limit"
        children = split_cell(cell)
        if children is None:
            node.update(status="unresolved", unresolved_reason="floating_midpoint_not_distinguishable")
            return "unresolved"
        child_nodes = [_node(child) for child in children]
        for child_node in child_nodes:
            # Inherit only the schema defaults, never the parent's exclusion.
            child_node.update(incumbent_version=self.state["incumbent_version"], proposals=None,
                              refine_considered=False, competition_incumbent_version=None,
                              lower_comp_integer=None, lower_comp_float=None, competing_mapping=None,
                              forbidden_assignments=[])
            self.state["nodes"][child_node["cell_id"]] = child_node
        node.update(status="split", children=[child["cell_id"] for child in child_nodes])
        self.state["total_created_nodes"] += 2
        return "split"

    def publish(self, stop_reason, steps_this_call):
        self.account()
        coverage = verify_session_state(self.state, self.config)
        if sha256_file(self.path) != self.batch.input_hash or _solver_sources() != self.sources:
            raise ValueError("Input or solver source changed during numeric session")
        io_started = time.monotonic()
        _write_ledger(self.output / "cells.jsonl", self.state["nodes"])
        write_json(self.output / "candidates.json", self.state["candidates"])
        self.state["timing"]["io"] += time.monotonic() - io_started
        self.account()
        frontier = [self.state["nodes"][key] for key in coverage["coverage_frontier_ids"]]
        evaluated = [node for node in frontier if node["bound_status"] == "numerical_bound_only"]
        incumbent = self.state["incumbent"]
        replayed = self.state["candidates"][incumbent["attempt_id"]] if incumbent else None
        complete = incumbent is not None and len(evaluated) == len(frontier)
        lowers = [node["lower_comp_float"] if node["lower_comp_float"] is not None else 0. for node in frontier]
        summary = {
            "schema_version": SCHEMA, "recorded_at": local_time(), "scene_id": self.batch.scene_id,
            "semantic_hash": self.semantic_hash, "source_hash": self.semantic["source_hash"],
            "input_hash": self.batch.input_hash, "task_sha256": self.semantic["task_sha256"],
            "state": "bounded_incomplete", "prediction_state": "candidate_match" if incumbent else "undetermined",
            "stop_reason": stop_reason, "confirmation_policy": "candidate_only",
            "precision_mode": "prototype_float64", "bound_status": "numerical_bound_only",
            "confirmed_match": False, "interval_certified": False, "formal_bound_validity_established": False,
            "incumbent_version": self.state["incumbent_version"], "incumbent": incumbent,
            "predicted_mapping": replayed["mapping_ids"] if replayed else [],
            "pose": replayed["pose"] if replayed else None, "J": replayed["J"] if replayed else None,
            "q": replayed["q"] if replayed else None,
            "candidate_fits": len(self.state["candidates"]),
            "feasible_upper_bounds": sum(c["status"] == "feasible" for c in self.state["candidates"]),
            "pose_refine_calls": sum(c.get("fit_diagnostics", {}).get("fits", 0) for c in self.state["candidates"]),
            "initialization": self.state["initialization"], "incumbent_updates": self.state["events"],
            "archived_epochs": self.state["archives"], "total_created_nodes": self.state["total_created_nodes"],
            "steps_this_call": steps_this_call, "steps_total": self.state["steps"],
            "frontier_evaluated_count": len(evaluated), "frontier_evaluated_fraction": len(evaluated)/len(frontier),
            "queue_rule": self.semantic["queue_rule"],
            "zero_bound_depth_stride": self.config.zero_bound_depth_stride,
            "zero_bound_depth_probe_count": self.state["zero_bound_depth_probe_count"],
            "frontier_evaluated_chart_volume_fraction": sum(2.**-node["depth"] for node in evaluated)/24.,
            "competition_frontier_complete": complete,
            "minimum_competing_lower_numerical_only": min(lowers) if incumbent else None,
            "positive_competing_frontier_cells": sum(value > 0 for value in lowers),
            "elapsed_seconds_cumulative": self.state["elapsed_seconds"],
            "elapsed_seconds_this_call": time.monotonic() - self.started,
            "timing_seconds_cumulative": dict(self.state["timing"]), "peak_rss_mib": self.state["peak_rss_mib"],
            "budget_scope": "Cumulative soft deadline across resume, input/source checks, initialization, bounds, proposals, fitting, replay and checkpoint I/O; atomic operations and final publication may overrun. RSS checked between operations; no hard process isolation.",
            "cell_ledger_sha256": sha256_file(self.output / "cells.jsonl"),
            "candidate_ledger_sha256": sha256_file(self.output / "candidates.json"), **coverage,
        }
        write_json(self.output / "summary.json", summary)
        self.state["published_artifacts"] = {name: sha256_file(self.output / name)
                                             for name in ("cells.jsonl", "candidates.json", "summary.json")}
        self.save()
        return summary


def search_numeric(public_path: Path, output: Path, *, config: NumericSearchConfig | None = None,
                   task_sha256: str = "in_memory_diagnostic", resume: bool = False,
                   stop_after_steps: int | None = None) -> dict:
    """Run/resume a diagnostic; voluntary step pauses grant no extra wall budget."""
    config = config or NumericSearchConfig()
    config.validate()
    if stop_after_steps is not None and (type(stop_after_steps) is not int or stop_after_steps < 0):
        raise ValueError("stop_after_steps must be a nonnegative integer")
    session = _Session(public_path, output, config, task_sha256, resume)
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
            active = [node for node in session.state["nodes"].values() if node["status"] == "active"]
            if not active:
                reason = "frontier_exhausted_unresolved"
                break
            node, used_depth_probe = session.select_node(active)
            # Every potentially expensive node operation has a durable budget
            # reservation, including bounds and proposals when no fit runs.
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
        # The last atomic checkpoint is the recovery point. An exception during
        # an operation must not publish partially mutated in-memory state.
        write_json(Path(output) / "failure.json", {
            "recorded_at": local_time(), "status": "failed", "error_type": type(exc).__name__,
            "error": str(exc), "checkpoint_sha256": sha256_file(session.checkpoint),
            "interval_certified": False, "confirmed_match": False,
        })
        raise
