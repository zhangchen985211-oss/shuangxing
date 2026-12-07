"""Replay the artificial F16 wedge integration without a numerical proposer."""

from dataclasses import replace
from fractions import Fraction
from pathlib import Path

from dualstar.evaluation.f16_local_replay import verify_witness
from dualstar.evaluation.f16_native_epoch_replay_v2 import NativeEpochReplayV2
from dualstar.evaluation.f16_search_replay import _indexed_proofs, _pose_graph, _records
from dualstar.f16_native_contract import NativeEpochPolicy
from dualstar.f16_search_contract import read_vector, vector_record
from dualstar.utils import canonical_hash, sha256_file
from f16_wedge_product_boundary_replay_20261122 import (
    RID, ROUTE, TID, checked_wedge_edges, load_cases as load_boundary_cases, wedge_brackets,
)


METHOD = "f16-native-epoch-wedge-integration-prototype-v1"
SCHEMA = "f16-native-epoch-wedge-evidence-v1"
ARMS = ("separator", "separator_wedge")
POLICY = NativeEpochPolicy(1, 12, 4, 2, 60, 12)
SETUP = (
    ("seed", "anchor-0", None),
    ("seed", "anchor-1", None),
    *(("rotate", "R" + ROUTE[:i], None) for i in range(len(ROUTE))),
    ("probe", RID, TID),
    ("sphere", RID, TID),
    ("rotate", RID, None),
)
BOUNDARY_INDEX = len(SETUP) - 3
DESCENDANTS = {(f"{RID}{digit}", f"{TID}/{k}") for digit in (0, 1) for k in range(4)}
FULL_CONTROLS = {"competition_unresolved": "unresolved", "competition_ambiguous": "ambiguous"}


def load_cases(path: Path):
    cases = {name: replace(case, policy=POLICY) for name, case in load_boundary_cases(path).items()}
    strict = cases["strict_boundary"]
    for name in FULL_CONTROLS:
        # The old (0,0) becomes a rival edge rather than an incumbent edge.
        cases[name] = replace(strict, scene_id=name, bearing_b=(strict.bearing_b[0][::-1],))
    return cases


def fixture_seed_pose(case):
    """Artificial shared pose; the unresolved control deliberately withholds two proofs."""
    if case.scene_id not in FULL_CONTROLS:
        raise ValueError("This witness seed is reserved for the artificial competition controls")
    scale = 10**6
    rational = lambda values: vector_record(Fraction(x, scale) for x in values)
    return {
        "cell_id": "fixture-seed",
        "quaternion_wxyz": rational((3859737, 3570667, 1771334, 0)),
        "baseline_a": rational((-1370118, 3010948, -1238685)),
        "witnesses": [
            {"key": [0, i, j], "point_a": rational((0, 0, (scale, 4987947)[j]))}
            for i in range(2) for j in range(2)
            if i == j or case.scene_id == "competition_ambiguous"
        ],
    }


class NativeWedgeReplayV1(NativeEpochReplayV2):
    """Use the native partition, witness and competition state, with an artificial warmup."""

    def __init__(self, case, arm):
        if arm not in ARMS or case.policy != POLICY or case.shape != (2, 2):
            raise ValueError("Unexpected artificial wedge arm or budget")
        super().__init__(case)
        self.contract = {
            **self.contract,
            "schema": SCHEMA,
            "method": METHOD,
            "arm": arm,
            "fixture_seed": case.scene_id if case.scene_id in FULL_CONTROLS else None,
            "search_schedule": "registered_boundary_warmup_then_frontier_priority_probe",
            "rotation_probe_depth": len(ROUTE),  # Warmup only; the follow-up can probe wider cells.
            "warmup": [list(step) for step in SETUP],
            "cell_bound": "separator" if arm == ARMS[0] else "separator_and_widened_wedge",
        }
        self.wedge_verified_exclusions = 0
        self.boundary_probe = None

    def next_action(self):
        index = sum(self.counts.values())
        if index < len(SETUP):
            action = list(SETUP[index])
            if index == 1 and self.case.scene_id in FULL_CONTROLS:
                action[1] = "fixture-seed"
            return action, None
        if self.counts["seed"] + self.counts["probe"] >= self.case.policy.pose_budget:
            return None, "pose_budget"
        limit = len(self.best) - int(self._full())
        choices = []
        relevant = False
        for rid, rotation in self.active.items():
            for tid, leaf in rotation.cover.items():
                bound = self._priority(leaf)
                if bound > limit:
                    relevant = True
                    if not leaf.checked:
                        choices.append((-bound, (rid, tid) not in DESCENDANTS, rid, tid))
        if choices:
            _, _, rid, tid = min(choices)
            return ["probe", rid, tid], None
        return None, "cell_budget" if relevant else "bounds_closed"

    def _step_fixture_seed(self, event):
        _records(event, ("action", "pose"))
        pose = event["pose"]
        if pose != fixture_seed_pose(self.case):
            raise ValueError("Artificial shared-pose record differs from its fixture")
        q = read_vector(pose["quaternion_wxyz"], 4)
        baseline = read_vector(pose["baseline_a"], 3)
        graph = set()
        for (k, i, j), point, _ in _indexed_proofs(pose["witnesses"], self.case, "point_a"):
            if not verify_witness(self.case.bearing_a[k][i], self.case.bearing_b[k][j],
                                  q, baseline, self.case.epsilon_rad, point):
                raise ValueError("Artificial shared-pose witness does not replay")
            graph.add((i, j))
        graph = frozenset(graph)
        self.graphs[pose["cell_id"]] = graph
        candidate = self.matching(graph)
        if (-len(candidate), candidate) < (-len(self.best), self.best):
            self.best, self.best_pose = candidate, pose["cell_id"]
        self.counts["seed"] += 1

    def step(self, event):
        action, _ = self.next_action()
        if action is None or type(event) is not dict or event.get("action") != action:
            raise ValueError("Native wedge event does not match the reconstructed queue")
        op, rid, tid = action
        if op == "seed" and rid == "fixture-seed":
            self._step_fixture_seed(event)
            return
        if op != "probe":
            super().step(event)
            return

        _records(event, ("action", "pose", "bound", "wedge"))
        key = f"{rid}:{tid}"
        pose, bound = event["pose"], event["bound"]
        _records(bound, ("cell_id", "quaternion_wxyz", "exclusions"))
        if bound["cell_id"] != key:
            raise ValueError("Wedge proof belongs to another cell")
        node = self.node(rid, tid)
        boundary = (rid, tid) == (RID, TID)
        if boundary or event["wedge"]:
            brackets, _ = wedge_brackets(self.case, node, self.midpoints, bound)
        if self.contract["arm"] == ARMS[0] and event["wedge"] != []:
            raise ValueError("Separator-only arm has wedge certificates")
        if type(event["wedge"]) is not list:
            raise ValueError("Invalid wedge certificate list")
        certified = (checked_wedge_edges(brackets, event["wedge"])
                     if event["wedge"] else frozenset())
        if certified and certified & _pose_graph(self.case, node, self.midpoints, pose):
            raise ValueError("Wedge exclusion contradicts a center witness")

        # The native step checks the pose, separators and inherited exclusions before committing.
        super().step({"action": action, "pose": pose, "bound": bound})
        leaf = self.active[rid].cover[tid]
        new_edges = certified - leaf.deleted
        self.active[rid].cover[tid] = replace(leaf, deleted=leaf.deleted | new_edges)
        self.wedge_verified_exclusions += len(new_edges)
        if boundary:
            graph = self.complete - leaf.deleted - new_edges
            target = (0, 1) if self.case.scene_id in FULL_CONTROLS else (0, 0)
            self.boundary_probe = {
                "target_edge": list(target),
                "widened_status": brackets[target]["status"],
                "existing_edges": sorted(map(list, leaf.deleted)),
                "new_edges": sorted(map(list, new_edges)),
                "center_witnesses": sorted(map(list, self.graphs[key])),
                "upper": len(self.matching(graph)),
                "forbidden_upper": self._forbidden(graph) if self._full() else None,
            }

    def summary(self):
        return {**super().summary(), "wedge_verified_exclusions": self.wedge_verified_exclusions,
                "boundary_probe": self.boundary_probe}


def replay_prefix(case, arm, events):
    if type(events) is not list or len(events) > len(SETUP) + 1:
        raise ValueError("Invalid native wedge event prefix")
    state = NativeWedgeReplayV1(case, arm)
    for event in events:
        state.step(event)
    return state


def replay_case(case, arm, record):
    _records(record, ("contract", "events", "summary"))
    state = replay_prefix(case, arm, record["events"])
    if canonical_hash(record["contract"]) != canonical_hash(state.contract):
        raise ValueError("Native wedge evidence contract changed")
    summary = state.summary()
    if canonical_hash(summary) != canonical_hash(record["summary"]):
        raise ValueError("Native wedge summary differs from independent replay")
    return summary


def audit_arm(case, arm, record):
    summary = replay_case(case, arm, record)
    if (len(record["events"]) != len(SETUP) + 1 or summary["logical_stop"] != "pose_budget"
            or summary["counts"] != {"seed": 2, "rotate": 11, "sphere": 1, "probe": 2}
            or summary["product_frontier_count"] != 102 or summary["unchecked_cells"] != 101
            or summary["confirmed_match"]):
        raise ValueError("Unexpected completion, frontier or promotion of the artificial arm")
    early = replay_prefix(case, arm, record["events"][:BOUNDARY_INDEX]).summary()
    if (early["boundary_probe"] is not None or early["product_frontier_count"] != 88
            or early["unchecked_cells"] != 88 or early["counts"]["probe"] != 0
            or early["interval"][1] != 2 or early["logical_stop"] is not None):
        raise ValueError("Prefix before the boundary probe lost pending coverage")
    prefix = replay_prefix(case, arm, record["events"][:len(SETUP)])
    probe = summary["boundary_probe"]
    deleted = {tuple(edge) for edge in probe["existing_edges"] + probe["new_edges"]}
    actual = {(rid, tid): leaf.deleted for rid, outer in prefix.active.items()
              for tid, leaf in outer.cover.items() if leaf.deleted}
    expected = {cell: deleted for cell in DESCENDANTS} if deleted else {}
    if actual != expected or any(leaf.checked for outer in prefix.active.values()
                                 for leaf in outer.cover.values()):
        raise ValueError("Deleted edges or checked flags leaked across the split")
    if prefix.next_action()[0] != record["events"][-1]["action"]:
        raise ValueError("Follow-up queue did not consume the inherited bound")
    return {key: summary[key] for key in ("interval", "identity", "competition", "counts",
                                         "logical_stop", "product_frontier_count", "unchecked_cells",
                                         "wedge_verified_exclusions", "boundary_probe")} | {
        "followup_action": record["events"][-1]["action"],
        "inherited_cells": len(actual),
        "pre_probe_interval": early["interval"],
    }


def evaluate(fixture: Path, evidence):
    _records(evidence, ("method", "fixture_sha256", "cases"))
    cases = load_cases(fixture)
    if (evidence["method"] != METHOD or evidence["fixture_sha256"] != sha256_file(fixture)
            or type(evidence["cases"]) is not dict or set(evidence["cases"]) != set(cases)):
        raise ValueError("Native wedge evidence does not match the fixture")
    results = {}
    for name, case in cases.items():
        pair = evidence["cases"][name]
        _records(pair, ARMS)
        results[name] = {arm: audit_arm(case, arm, pair[arm]) for arm in ARMS}
        before, after = (results[name][arm] for arm in ARMS)
        probe_a, probe_b = before["boundary_probe"], after["boundary_probe"]
        # Only the optional bound certificate may differ before the split.
        left, right = (pair[arm]["events"][:len(SETUP)] for arm in ARMS)
        if ([{k: v for k, v in e.items() if k != "wedge"} for e in left]
                != [{k: v for k, v in e.items() if k != "wedge"} for e in right]):
            raise ValueError("Paired arms do not share the same warmup proposals")
        expected = {
            "strict_boundary": ("disjoint", [[0, 0]], 2, 1),
            "retain_after_widening": ("intersect", [], 2, 2),
            "existing_separator_control": ("disjoint", [], 1, 1),
            **{key: ("disjoint", [[0, 1]], 2, 1) for key in FULL_CONTROLS},
        }[name]
        if (probe_b["widened_status"], probe_b["new_edges"], probe_a["upper"], probe_b["upper"]) != expected:
            raise ValueError(f"Unexpected boundary result: {name}")
        for row in (before, after):
            if (row["interval"] != ([2, 2] if name in FULL_CONTROLS else [1, 2])
                    or row["identity"] != FULL_CONTROLS.get(name, "not_applicable")):
                raise ValueError(f"Unexpected global interval or identity: {name}")
        if name in FULL_CONTROLS:
            if (probe_a["forbidden_upper"] != [2, 2] or probe_b["forbidden_upper"] != [1, 1]
                    or any(row["competition"]["upper"] != 2 for row in (before, after))):
                raise ValueError("A local rival bound was not tightened or was treated as global")
        if name == "strict_boundary" or name in FULL_CONTROLS:
            if (tuple(before["followup_action"][1:]) not in DESCENDANTS
                    or tuple(after["followup_action"][1:]) in DESCENDANTS):
                raise ValueError("A certified bound did not affect the actual follow-up queue")
    return {
        "status": "passed_artificial_native_wedge_integration",
        "method": METHOD,
        "schema": SCHEMA,
        "fixture_sha256": evidence["fixture_sha256"],
        "formal_reference_admitted": False,
        "project_observations_read": False,
        "truth_read": False,
        "calibration_or_test_algorithm_runs": 0,
        "new_dev_parents": 0,
        "cases": results,
    }
