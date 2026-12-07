"""Paired artificial replay with matched internal rotation-box budgets."""

import argparse
from dataclasses import replace
from fractions import Fraction as F
import json
from pathlib import Path
import sys

from dualstar.evaluation.f16_cell_replay import _PI
from dualstar.evaluation.f16_local_replay import verify_witness
from dualstar.evaluation.f16_native_epoch_replay import NativeEpochReplay
from dualstar.f16_native_contract import NativeEpochCase, NativeEpochPolicy
from dualstar.utils import local_time, prepare_output, read_json, sha256_file, write_json
from f16_wide_rotation_support_20261122 import ARMS, MAX_DEPTH, center_box, evaluate_separator, widened_b_angle


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "20261122_f16_wide_rotation_support_v1"
METHOD = "f16-artificial-wide-rotation-support-v1"
FIXTURE = Path("configs/f16_wide_rotation_support_20261122.json")
REGISTRATION = Path("reports") / f"{RUN_ID}_registration.json"
ANALYSIS = Path("runs") / RUN_ID / "analysis.json"
ROUTE, SPHERE = "R1111", "T1"
CAPS = (0, 24, 64)
BOUNDARY_EDGE = (1, 1)
SOURCES = (
    FIXTURE.as_posix(),
    "reports/f16_wide_rotation_audit_20261122.py",
    "reports/f16_wide_rotation_support_20261122.py",
    "reports/test_f16_wide_rotation_support_20261122.py",
    "reports/run_f16_wide_rotation_support_20261122_screen.sh",
    *[f"dualstar_assoc/dualstar/{path}" for path in (
        "evaluation/assignment_verifier.py", "evaluation/exact_bound_replay.py",
        "evaluation/f16_cell_replay.py", "evaluation/f16_local_replay.py",
        "evaluation/f16_native_epoch_replay.py", "evaluation/f16_search_replay.py",
        "f16_coverage_contract.py", "f16_native_contract.py", "f16_search_contract.py",
        "utils.py",
    )],
)


def load_fixture(path):
    value = read_json(path)
    if (type(value) is not dict or set(value) != {"schema", "epsilon_rad", "bearing_a", "bearing_b", "normal_a"}
            or value["schema"] != METHOD or type(value["epsilon_rad"]) is not float
            or not 0 < value["epsilon_rad"] < 1):
        raise ValueError("Invalid artificial support fixture")
    for rays in (value["bearing_a"], value["bearing_b"], [value["normal_a"]]):
        if (type(rays) is not list or any(type(ray) is not list or len(ray) != 3 or not any(ray)
                                         or any(type(x) is not int or abs(x) > 64 for x in ray) for ray in rays)):
            raise ValueError("Expected bounded, nonzero artificial integer vectors")
    if len(value["bearing_a"]) != 2 or len(value["bearing_b"]) != 2:
        raise ValueError("Expected two rays on each side")
    case = NativeEpochCase("artificial_wide_rotation", sha256_file(path),
                           (tuple(map(tuple, value["bearing_a"])),), (tuple(map(tuple, value["bearing_b"])),),
                           (10, 11), (20, 21), (0,), value["epsilon_rad"], 0, NativeEpochPolicy(1, 24, 0, 0, 60, 12))
    return case, tuple(value["normal_a"])


def make_state(case):
    state = NativeEpochReplay(case)
    for depth in range(1, len(ROUTE)):
        state._rotate(ROUTE[:depth])
        state.counts["rotate"] += 1
    return state


def _pair(state, normal, rid, arm, cap):
    node = state.node(rid, SPHERE)
    cases, excluded = {}, set()
    for i, j in sorted(state.complete):
        result = evaluate_separator(node, state.midpoints, state.case.bearing_a[0][i], state.case.bearing_b[0][j],
                                    normal, state.case.epsilon_rad, arm=arm, split_cap=cap)
        cases[f"{i},{j}"] = result
        if result["status"] == "excluded":
            excluded.add((i, j))
    return {"edges": cases, "excluded_edges": sorted(map(list, excluded)),
            "local_upper": len(state.matching(state.complete - excluded)),
            "internal_split_cap_per_edge": cap}


def _boundary_witness(state, normal):
    node = state.node(ROUTE, SPHERE)
    i, j = BOUNDARY_EDGE
    u, v = state.case.bearing_a[0][i], state.case.bearing_b[0][j]
    q, baseline, rotation = (1, 1, 0, 0), (-1, -1, 1), (F(1, 2), F(0), F(0))
    box = state.active[ROUTE].box
    if (not all(lo <= x <= hi for x, (lo, hi) in zip(rotation, box, strict=True))
            or not any(x in limits for x, limits in zip(rotation, box, strict=True))
            or node["translation_vertices"] != ["x-", "y-", "z+"]
            or not verify_witness(u, v, q, baseline, state.case.epsilon_rad, u)):
        raise ValueError("The registered finite point must witness the shared rotation boundary")
    center_only = evaluate_separator(center_box(node), state.midpoints, u, v, normal,
                                     state.case.epsilon_rad, arm="projection", split_cap=0)
    if center_only["status"] != "excluded":
        raise ValueError("The center-only counterexample no longer differentiates the whole box")
    state.graphs["boundary-witness"] = frozenset({BOUNDARY_EDGE})
    state.best, state.best_pose = state.matching(state.graphs["boundary-witness"]), "boundary-witness"
    return {"edge": list(BOUNDARY_EDGE), "quaternion_wxyz": list(q), "baseline_a": list(baseline),
            "point_a": list(u), "center_only_status": center_only["status"], "replayed_finite_point": True}


def _accept_checked_pair(state, row):
    deleted = frozenset(map(tuple, row["excluded_edges"]))
    if deleted & state.graphs["boundary-witness"]:
        raise ValueError("A whole-box exclusion contradicts the boundary witness")
    leaf = state.active[ROUTE].cover[SPHERE]
    state.active[ROUTE].cover[SPHERE] = replace(leaf, deleted=leaf.deleted | deleted, checked=True)
    state.local_exclusions += len(deleted)
    return sorted(map(list, deleted))


def analyze(case, normal):
    state = make_state(case)
    angle = widened_b_angle(state.node(ROUTE, SPHERE), case.epsilon_rad)
    if angle < _PI.upper / 2:
        raise ValueError("The traditional bound must be outside its width gate")
    witness = _boundary_witness(state, normal)
    before = state.summary()
    parent = {str(cap): {arm: _pair(state, normal, ROUTE, arm, cap) for arm in ARMS} for cap in CAPS}
    for cap, upper in zip(CAPS, (2, 2, 1), strict=True):
        for arm in ARMS:
            row = parent[str(cap)][arm]
            if row["local_upper"] != upper or list(BOUNDARY_EDGE) in row["excluded_edges"]:
                raise ValueError("Paired wide-box result or boundary retention changed")

    excluded = _accept_checked_pair(state, parent[str(CAPS[-1])]["projection"])
    state._sphere(ROUTE, SPHERE)
    state.counts["sphere"] += 1
    state._rotate(ROUTE)
    state.counts["rotate"] += 1
    final = state.summary()
    inherited = {f"{rid}:{tid}": row["deleted_edges"]
                 for rid, box in final["frontier"].items()
                 for tid, row in box["sphere_frontier"].items() if row["deleted_edges"]}
    if (set(inherited) != {f"{ROUTE}{d}:{SPHERE}/{k}" for d in (0, 1) for k in range(4)}
            or any(edges != excluded for edges in inherited.values()) or final["product_frontier_count"] != 54
            or before["interval"] != [1, 2] or final["interval"] != [1, 2]
            or final["identity"] != "not_applicable" or final["confirmed_match"]):
        raise ValueError("Artificial wide-box coverage, inheritance or global interval changed")

    # Unaugmented children form an additional same-cap control; no parent exclusion is available to them.
    children = make_state(case)
    children._rotate(ROUTE)
    child_pairs = {rid: {arm: _pair(children, normal, rid, arm, 24) for arm in ARMS}
                   for rid in (ROUTE + "0", ROUTE + "1")}
    if [[arms[arm]["local_upper"] for arm in ARMS] for arms in child_pairs.values()] != [[1, 2], [1, 1]]:
        raise ValueError("Matched-budget child results changed")
    return {
        "status": "passed_artificial_comparison_no_projection_gain", "method": METHOD, "run_id": RUN_ID,
        "fixture_sha256": case.input_sha256, "rotation_cell": ROUTE, "sphere_cell": SPHERE,
        "parent_relaxed_angle_rad_display": float(angle), "original_single_box_angular_gate_fails": True,
        "parent_pairs": parent, "child_pairs_at_24": child_pairs, "boundary_witness": witness,
        "inherited": inherited, "global_interval_before": before["interval"],
        "global_interval_after": final["interval"], "product_frontier_count": final["product_frontier_count"],
        "outer_search_split_count": final["counts"]["rotate"] + final["counts"]["sphere"],
        "project_observations_read": False, "truth_read": False, "formal_reference_admitted": False,
    }


def registration(root):
    return {
        "run_id": RUN_ID, "method": METHOD, "fixture": FIXTURE.as_posix(),
        "sources": {path: sha256_file(root / path) for path in SOURCES},
        "comparison": {"arms": list(ARMS), "same_normal": True, "parent_caps_per_edge": list(CAPS),
                       "child_cap_per_edge": 24, "max_internal_depth": MAX_DEPTH,
                       "rotation": ROUTE, "sphere": SPHERE, "outer_search_split_cap": 24},
        "charge_policy": "Internal splits are extra per-edge verification work, not a budget-neutral search change.",
        "scope": "Artificial integer bearings and an independently verified finite point; no project datasets or labels.",
        "formal_reference_admitted": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register", "run", "verify"))
    mode = parser.parse_args().mode
    path = ROOT / REGISTRATION
    binding = registration(ROOT)
    if mode == "register":
        if path.exists() or (ROOT / ANALYSIS.parent).exists():
            raise ValueError("Use a new run ID instead of replacing frozen evidence")
        write_json(path, {**binding, "recorded_at": local_time()})
        print(json.dumps({"run_id": RUN_ID, "status": "registered"}))
        return
    old = read_json(path)
    if {k: v for k, v in old.items() if k != "recorded_at"} != binding:
        raise ValueError("The registered artificial input or source hash changed")
    result = {**analyze(*load_fixture(ROOT / FIXTURE)), "registration_sha256": sha256_file(path)}
    if any(name.startswith("dualstar.baselines") for name in sys.modules):
        raise RuntimeError("The exact replay imported a numerical proposer")
    if mode == "run":
        prepare_output(ROOT / ANALYSIS.parent)
        write_json(ROOT / ANALYSIS, result)
    elif result != read_json(ROOT / ANALYSIS):
        raise ValueError("Independent comparison did not reproduce saved evidence")
    print(json.dumps({"run_id": RUN_ID, "status": result["status"], "mode": mode,
                      "global_interval": result["global_interval_after"]}))


if __name__ == "__main__":
    main()
