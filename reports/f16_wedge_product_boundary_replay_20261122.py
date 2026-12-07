"""Replay a fixed artificial F16 wedge prefix without a numerical proposer."""

from dataclasses import replace
from fractions import Fraction as F
import json
from pathlib import Path
import sys

from dualstar.evaluation.f16_cell_replay import rotation_margin, vertex_enclosures
from dualstar.evaluation.f16_local_replay import _ray_in_a
from dualstar.evaluation.f16_native_epoch_replay import NativeEpochReplay
from dualstar.evaluation.f16_search_replay import _checked_quaternion, _records
from dualstar.f16_native_contract import NativeEpochCase, NativeEpochPolicy
from dualstar.utils import canonical_hash, sha256_file
from f16_wedge_bracket_20261121 import bracket_wedge


METHOD = "f16-artificial-wedge-product-boundary-v1"
ROUTE = "1110000000"
RID, TID = "R" + ROUTE, "T3"
SCHEDULE = tuple(["rotate", "R" + ROUTE[:i], None] for i in range(len(ROUTE))) + (
    ["probe", RID, TID], ["sphere", RID, TID], ["rotate", RID, None],
)
EXPECTED = {
    "strict_boundary": ("disjoint", [[1, 0]], [[0, 0]], [2, 1]),
    "retain_after_widening": ("intersect", [[1, 0]], [], [2, 2]),
    "existing_separator_control": ("disjoint", [[0, 0], [1, 0]], [], [1, 1]),
}


def load_cases(path):
    value = json.loads(path.read_text(encoding="utf-8"))
    _records(value, ("schema", "epsilon_rad", "bearing_a", "second_bearing_b", "cases"))
    if value["schema"] != METHOD or set(value["cases"]) != set(EXPECTED):
        raise ValueError("Unexpected artificial wedge fixture contract")
    a = (tuple(tuple(ray) for ray in value["bearing_a"]),)
    policy = NativeEpochPolicy(1, 12, 1, 1, 60, 12)
    return {
        name: NativeEpochCase(name, sha256_file(path), a,
                              ((tuple(first), tuple(value["second_bearing_b"])),),
                              (10, 21), (101, 119), (0,), value["epsilon_rad"], 0, policy)
        for name, first in value["cases"].items()
    }


def wedge_brackets(case, node, midpoints, bound, *, widened=True):
    q = _checked_quaternion(node, bound)
    epsilon = F(case.epsilon_rad)
    margin = rotation_margin(node, q)
    relaxed = epsilon + margin.halfwidth_upper_rad + margin.center_error_upper_rad
    vertices = vertex_enclosures(node["translation_vertices"], midpoints)
    b = tuple(_ray_in_a(q, ray) for ray in case.bearing_b[0])
    return {
        (i, j): bracket_wedge(a, ray, vertices, epsilon, relaxed if widened else epsilon)
        for i, a in enumerate(case.bearing_a[0]) for j, ray in enumerate(b)
    }, relaxed


def checked_wedge_edges(brackets, rows):
    """Trust neither the serialized weight nor a producer's classification."""
    if type(rows) is not list:
        raise ValueError("Expected wedge certificate list")
    edges, previous = set(), (-1, -1)
    for row in rows:
        _records(row, ("edge", "weight"))
        key, pair = row["edge"], row["weight"]
        if (type(key) is not list or len(key) != 2 or any(type(x) is not int for x in key)
                or type(pair) is not list or len(pair) != 2
                or any(type(x) is not int for x in pair) or pair[1] <= 0):
            raise ValueError("Invalid wedge certificate edge or rational weight")
        key, w = tuple(key), F(*pair)
        if (key <= previous or key not in brackets or not 0 <= w <= 1
                or [w.numerator, w.denominator] != pair):
            raise ValueError("Unordered or out-of-contract wedge certificate")
        bracket = brackets[key]
        grid = bracket["dot_grid_intervals"]
        if (bracket["status"] != "disjoint" or grid is None
                or not all(w * x[1] + (1 - w) * y[1] < 0 for x, y in zip(*grid, strict=True))):
            raise ValueError("Wedge certificate cannot strictly separate the widened product cell")
        edges.add(key)
        previous = key
    return frozenset(edges)


class FixedBoundaryReplay(NativeEpochReplay):
    """Use the native partition and matching state with an explicitly fixed route."""

    def next_action(self):
        index = sum(self.counts.values())
        return (SCHEDULE[index], None) if index < len(SCHEDULE) else (None, "fixed_route_complete")


def replay_prefix(case, events, *, wedge):
    if type(events) is not list or len(events) > len(SCHEDULE):
        raise ValueError("Invalid artificial wedge event prefix length")
    state = FixedBoundaryReplay(case)
    probe = None
    for event in events:
        if type(event) is not dict or event.get("action") != state.next_action()[0]:
            raise ValueError("Event does not continue the registered artificial route")
        op, rid, tid = event["action"]
        if op != "probe":
            state.step(event)
            continue
        _records(event, ("action", "pose", "bound", "wedge"))
        state.step({key: event[key] for key in ("action", "pose", "bound")})
        leaf = state.active[rid].cover[tid]
        node = state.node(rid, tid)
        brackets, relaxed = wedge_brackets(case, node, state.midpoints, event["bound"])
        center, _ = wedge_brackets(case, node, state.midpoints, event["bound"], widened=False)
        certified = checked_wedge_edges(brackets, event["wedge"])
        witnessed = state.graphs[f"{rid}:{tid}"]
        if certified & witnessed:
            raise ValueError("Wedge bound contradicts a finite center witness")
        additional = (certified - leaf.deleted) if wedge else frozenset()
        state.active[rid].cover[tid] = replace(leaf, deleted=leaf.deleted | additional)
        state.local_exclusions += len(additional)
        probe = {
            "existing_edges": sorted(map(list, leaf.deleted)),
            "new_edges": sorted(map(list, additional)),
            "center_witnesses": sorted(map(list, witnessed)),
            "center_status_00": center[(0, 0)]["status"],
            "widened_status_00": brackets[(0, 0)]["status"],
            "relaxed_b_rad_display": float(relaxed),
            "upper": len(state.matching(state.complete - leaf.deleted - additional)),
        }

    summary = state.summary()
    if len(events) == len(SCHEDULE):
        expected = {f"{RID}{digit}:T3/{k}" for digit in (0, 1) for k in range(4)}
        inherited = {
            f"{rid}:{tid}": row["deleted_edges"]
            for rid, box in summary["frontier"].items()
            for tid, row in box["sphere_frontier"].items() if row["deleted_edges"]
        }
        deleted = sorted(probe["existing_edges"] + probe["new_edges"])
        if set(inherited) != expected or any(edges != deleted for edges in inherited.values()):
            raise ValueError("Deletion inheritance changed or leaked to an unrelated sibling")
    else:
        inherited = None
    return {"probe": probe, "summary": summary, "final_inherited_edges": inherited}


def evaluate(cases, evidence):
    _records(evidence, ("method", "fixture_sha256", "events"))
    if (evidence["method"] != METHOD or set(evidence["events"]) != set(cases)
            or {case.input_sha256 for case in cases.values()} != {evidence["fixture_sha256"]}):
        raise ValueError("Artificial wedge evidence does not match the fixture")
    results = {}
    for name, case in cases.items():
        events = evidence["events"][name]
        baseline, augmented = (replay_prefix(case, events, wedge=arm) for arm in (False, True))
        cutoff = replay_prefix(case, events[:len(ROUTE)], wedge=True)["summary"]
        before, after = baseline["probe"], augmented["probe"]
        actual = (after["widened_status_00"], before["existing_edges"], after["new_edges"],
                  [before["upper"], after["upper"]])
        if actual != EXPECTED[name] or after["center_status_00"] != "disjoint":
            raise ValueError(f"Unexpected paired wedge result for {name}: {actual}")
        for arm in (baseline, augmented):
            summary = arm["summary"]
            if (summary["interval"] != [1, 2] or summary["identity"] != "not_applicable"
                    or summary["product_frontier_count"] != 102 or summary["unchecked_cells"] != 102
                    or summary["counts"] != {"rotate": 11, "sphere": 1, "probe": 1}
                    or summary["logical_stop"] != "fixed_route_complete"):
                raise ValueError("Artificial prefix lost coverage or overstated the result")
        if (cutoff["interval"] != [0, 2] or cutoff["product_frontier_count"] != 88
                or cutoff["unchecked_cells"] != 88 or cutoff["counts"]["probe"] != 0):
            raise ValueError("Pre-probe stop consumed pending evidence or lost global coverage")
        results[name] = {
            "paired_probe": {**after, "existing_upper": before["upper"]},
            "global_interval": augmented["summary"]["interval"],
            "frontier_count": augmented["summary"]["product_frontier_count"],
            "final_inherited_edges": augmented["final_inherited_edges"],
            "pre_probe_cutoff": {key: cutoff[key] for key in ("interval", "unchecked_cells")},
        }
    return {"status": "passed_artificial_wedge_product_boundary", "method": METHOD,
            "evidence_sha256": canonical_hash(evidence), "formal_reference_admitted": False,
            "project_observations_read": False, "cases": results}


if __name__ == "__main__":
    fixture, evidence = map(Path, sys.argv[1:])
    result = evaluate(load_cases(fixture), json.loads(evidence.read_text(encoding="utf-8")))
    if any(name.startswith("dualstar.baselines") for name in sys.modules):
        raise RuntimeError("Independent replay imported the numerical proposer")
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
