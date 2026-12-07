"""Read-only wedge replay on the three already-used public F16 development artifacts."""

import argparse
import json
from dataclasses import replace
from fractions import Fraction
from itertools import combinations
from pathlib import Path
import sys

from dualstar.evaluation.f16_native_epoch_replay_v2 import NativeEpochReplayV2, replay_native_epoch_artifact_v2
from dualstar.f16_native_contract import NativeEpochPolicy, load_native_epoch_case
from dualstar.utils import local_time, read_json, read_tasks, sha256_file, write_json
from f16_wedge_product_boundary_replay_20261122 import checked_wedge_edges, wedge_brackets


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "20261127_f16_native_wedge_public_replay_v1"
PARENT_RUN_ID = "20261122_f16_native_epoch_isolated_v3"
CONFIG = ROOT / "configs/f16_public_pilot_v1.json"
ROSTER = ROOT / "tasks/tca_foundations_dev.csv"
PUBLIC_ROOT = ROOT / "data/v3_public/solver_input"
PARENT_ROOT = ROOT / "runs" / PARENT_RUN_ID
RUN = ROOT / "runs" / RUN_ID
ANALYSIS = RUN / "analysis.json"
POSTHOC_RECORD = ROOT / "reports" / f"{RUN_ID}_posthoc_protocol.json"
EXPECTED = ("061f0a8a68cf59d3", "3f07a7f2ce955a86", "6a5cd909e1b1bc3f")
SOURCES = (
    "configs/f16_public_pilot_v1.json",
    "tasks/tca_foundations_dev.csv",
    "reports/audit_f16_native_wedge_public_replay_20261127.py",
    "reports/run_f16_native_wedge_public_replay_20261127_screen.sh",
    "reports/test_f16_native_wedge_integration_v2.py",
    "reports/f16_native_wedge_integration_v2_replay.py",
    "dualstar_assoc/tests/test_f16_native_search_v2.py",
    "reports/f16_wedge_product_boundary_replay_20261122.py",
    "reports/f16_wedge_bracket_20261121.py",
    "reports/f16_exact_wedge_cell_20261121.py",
    "reports/f16_native_wedge_n5_comparison_20261122.py",
    "dualstar_assoc/dualstar/evaluation/f16_cell_replay.py",
    "dualstar_assoc/dualstar/evaluation/f16_local_replay.py",
    "dualstar_assoc/dualstar/evaluation/f16_native_epoch_replay.py",
    "dualstar_assoc/dualstar/evaluation/f16_native_epoch_replay_v2.py",
    "dualstar_assoc/dualstar/evaluation/f16_search_replay.py",
    "dualstar_assoc/dualstar/f16_native_contract.py",
    "dualstar_assoc/dualstar/f16_public_contract.py",
    "dualstar_assoc/dualstar/f16_search_contract.py",
    "dualstar_assoc/dualstar/schema.py",
    "dualstar_assoc/dualstar/utils.py",
    "docs/f16_spec.md",
    "reports/20261122_f16_native_epoch_isolated_v3_audit.json",
)


def source_hashes():
    return {path: sha256_file(ROOT / path) for path in SOURCES}


def input_hashes():
    return {scene: sha256_file(PUBLIC_ROOT / f"{scene}.jsonl") for scene in EXPECTED}


def parent_artifact_hashes():
    return {scene: sha256_file(PARENT_ROOT / scene / "search" / "final.json") for scene in EXPECTED}


def policy():
    values = read_json(CONFIG)
    values.pop("schema")
    values.pop("roster")
    return NativeEpochPolicy(**values)


def _negative_mix(grid_intervals):
    a, b = (tuple(pair[1] for pair in row) for row in grid_intervals)
    slopes = tuple(x - y for x, y in zip(a, b, strict=True))
    weights = {Fraction(0), Fraction(1)}
    for i, j in combinations(range(3), 2):
        if slopes[i] != slopes[j]:
            weight = Fraction(b[j] - b[i], slopes[i] - slopes[j])
            if 0 < weight < 1:
                weights.add(weight)
    for weight in sorted(weights):
        if all(weight * x + (1 - weight) * y < 0 for x, y in zip(a, b, strict=True)):
            return weight
    return None


def _case(scene):
    return load_native_epoch_case(PUBLIC_ROOT / f"{scene}.jsonl", scene, policy())[0]


def _artifact(scene):
    return read_json(PARENT_ROOT / scene / "search" / "final.json")


def _build_wedge_rows(case, state, node, bound):
    brackets, relaxed = wedge_brackets(case, node, state.midpoints, bound)
    rows = []
    unsupported = 0
    for edge, bracket in sorted(brackets.items()):
        if bracket["status"] == "unsupported":
            unsupported += 1
            continue
        if bracket["status"] != "disjoint":
            continue
        weight = _negative_mix(bracket["dot_grid_intervals"])
        if weight is None:
            raise ValueError(f"No strict rational wedge certificate for {case.scene_id}:{edge}")
        rows.append({"edge": list(edge), "weight": [weight.numerator, weight.denominator]})
    return rows, relaxed, unsupported


def replay_public_case(scene):
    case = _case(scene)
    artifact = _artifact(scene)
    baseline = replay_native_epoch_artifact_v2(case, artifact)
    state = NativeEpochReplayV2(case)
    events = artifact["evidence"]["events"]
    if artifact["evidence"]["contract"] != state.contract:
        raise ValueError(f"Saved v2 contract differs before wedge replay: {scene}")

    probe_count = 0
    replayed_event_count = 0
    supported_probe_count = 0
    unsupported_edge_count = 0
    candidate_edge_count = 0
    certified_edge_count = 0
    new_edge_count = 0
    max_relaxed = Fraction(0)
    trace_divergence = None
    rows = []

    for index, event in enumerate(events):
        action = event["action"]
        if action[0] != "probe":
            state.step(event)
            replayed_event_count += 1
            continue
        probe_count += 1
        _, rid, tid = action
        key = f"{rid}:{tid}"
        node = state.node(rid, tid)
        wedge_rows, relaxed, unsupported = _build_wedge_rows(case, state, node, event["bound"])
        unsupported_edge_count += unsupported
        candidate_edge_count += len(wedge_rows)
        max_relaxed = max(max_relaxed, Fraction(relaxed))
        if unsupported < case.shape[0] * case.shape[1]:
            supported_probe_count += 1
        state.step(event)
        replayed_event_count += 1
        brackets, _ = wedge_brackets(case, node, state.midpoints, event["bound"])
        certified = checked_wedge_edges(brackets, wedge_rows)
        leaf = state.active[rid].cover[tid]
        if certified & state.graphs[key]:
            raise ValueError(f"Wedge certificate contradicts a center witness: {scene}:{key}")
        existing = set(leaf.deleted)
        additional = certified - existing
        state.active[rid].cover[tid] = replace(leaf, deleted=leaf.deleted | additional)
        certified_edge_count += len(certified)
        new_edge_count += len(additional)
        rows.append({
            "cell_id": key,
            "relaxed_b_rad": float(relaxed),
            "unsupported_edge_count": unsupported,
            "candidate_edge_count": len(wedge_rows),
            "certified_edge_count": len(certified),
            "new_edge_count": len(additional),
        })
        if additional and index + 1 < len(events):
            expected = state.next_action()[0]
            actual = events[index + 1]["action"]
            if expected != actual:
                trace_divergence = {
                    "after_event_index": index,
                    "after_cell_id": key,
                    "expected_next_action": expected,
                    "saved_next_action": actual,
                }
                break

    augmented = state.summary()
    replay_complete = replayed_event_count == len(events)
    if new_edge_count == 0 and (not replay_complete or augmented != baseline):
        raise ValueError(f"No-op wedge replay failed exact saved-trace replay: {scene}")
    return {
        "input_sha256": case.input_sha256,
        "artifact_sha256": sha256_file(PARENT_ROOT / scene / "search" / "final.json"),
        "probe_count": probe_count,
        "saved_event_count": len(events),
        "replayed_event_count": replayed_event_count,
        "replay_complete": replay_complete,
        "supported_probe_count": supported_probe_count,
        "unsupported_edge_count": unsupported_edge_count,
        "candidate_edge_count": candidate_edge_count,
        "certified_edge_count": certified_edge_count,
        "new_edge_count": new_edge_count,
        "max_relaxed_b_rad": float(max_relaxed),
        "trace_divergence": trace_divergence,
        "baseline": {
            "interval": baseline["interval"],
            "counts": baseline["counts"],
            "product_frontier_count": baseline["product_frontier_count"],
            "unchecked_cells": baseline["unchecked_cells"],
            "local_verified_exclusions": baseline["local_verified_exclusions"],
            "logical_stop": baseline["logical_stop"],
        },
        "augmented": {
            "interval": augmented["interval"],
            "counts": augmented["counts"],
            "product_frontier_count": augmented["product_frontier_count"],
            "unchecked_cells": augmented["unchecked_cells"],
            "local_verified_exclusions": augmented["local_verified_exclusions"],
            "logical_stop": augmented["logical_stop"],
        },
        "summary_identical": augmented == baseline,
        "probes": rows,
    }


def posthoc_record_payload():
    roster_ids = tuple(read_tasks(ROSTER))
    if roster_ids != EXPECTED:
        raise ValueError(f"The fixed Dev roster differs from the audited scene set: {roster_ids}")
    return {
        "run_id": RUN_ID,
        "method": "f16-native-epoch-wedge-public-replay-v1",
        "phase": "post_execution_exploratory_protocol_record",
        "recorded_at": local_time(),
        "parent_run_id": PARENT_RUN_ID,
        "preregistration": False,
        "preflight_outcome_was_observed": True,
        "scope": "Post-hoc exploratory read-only replay of three already-used public v2 F16 artifacts. A pre-record exploratory invocation read these same observations and exposed the outcome before this protocol record. No new solver run, calibration, test scoring, or truth access.",
        "roster": str(ROSTER.relative_to(ROOT)),
        "scene_ids": list(EXPECTED),
        "config": str(CONFIG.relative_to(ROOT)),
        "config_sha256": sha256_file(CONFIG),
        "inputs": input_hashes(),
        "parent_artifacts": parent_artifact_hashes(),
        "sources": source_hashes(),
        "policy": {
            "observations_read": True,
            "truth_read": False,
            "new_solver_runs": 0,
            "calibration_or_test_algorithm_runs": 0,
            "new_dev_parents": 0,
            "formal_reference_admitted": False,
        },
        "acceptance": {
            "certificate": "recomputed rational wedge certificate only",
            "queue": "replay saved events until completion or record the first divergence caused by an accepted edge; make no downstream counterfactual claim",
            "no_op": "if no new wedge edge is accepted, the complete saved v2 trace and summary must reproduce exactly",
            "resource_boundary": "no claim of new timed solver performance",
            "evidence_status": "exploratory_posthoc_not_preregistered; no confirmatory or performance claim",
        },
    }


def document_posthoc_protocol():
    if POSTHOC_RECORD.exists() or (RUN.exists() and any(RUN.iterdir())):
        raise ValueError("Public wedge replay post-hoc record or output already exists")
    write_json(POSTHOC_RECORD, posthoc_record_payload())
    print(json.dumps({"status": "documented_exploratory_f16_native_wedge_public_replay",
                      "preregistered": False, "run_id": RUN_ID,
                      "scene_count": len(EXPECTED)}, ensure_ascii=False))


def verify_posthoc_record():
    if tuple(read_tasks(ROSTER)) != EXPECTED:
        raise ValueError("The fixed Dev roster changed")
    record = read_json(POSTHOC_RECORD)
    if (record["run_id"] != RUN_ID or record["phase"] != "post_execution_exploratory_protocol_record"
            or record["preregistration"] is not False or record["preflight_outcome_was_observed"] is not True
            or record["config_sha256"] != sha256_file(CONFIG)
            or record["inputs"] != input_hashes()
            or record["parent_artifacts"] != parent_artifact_hashes()
            or record["sources"] != source_hashes()
            or tuple(record["scene_ids"]) != EXPECTED):
        raise ValueError("Post-hoc replay record no longer matches sources or inputs")
    return record


def run():
    record = verify_posthoc_record()
    if RUN.exists() and any(RUN.iterdir()):
        raise ValueError("Public wedge replay output already exists")
    cases = {scene: replay_public_case(scene) for scene in EXPECTED}
    total_new_edges = sum(case["new_edge_count"] for case in cases.values())
    interval_changes = {
        scene: {
            "baseline": case["baseline"]["interval"],
            "wedge_prefix": case["augmented"]["interval"],
        }
        for scene, case in cases.items()
        if case["baseline"]["interval"] != case["augmented"]["interval"]
    }
    result = {
        "run_id": RUN_ID,
        "status": "completed_f16_native_wedge_public_replay",
        "method": "f16-native-epoch-wedge-public-replay-v1",
        "parent_run_id": PARENT_RUN_ID,
        "protocol_recorded_at": record["recorded_at"],
        "recorded_at": local_time(),
        "protocol_record_sha256": sha256_file(POSTHOC_RECORD),
        "evidence_status": "exploratory_posthoc_not_preregistered",
        "preflight_outcome_was_observed": True,
        "source_hashes": record["sources"],
        "input_hashes": record["inputs"],
        "parent_artifact_hashes": record["parent_artifacts"],
        "observations_read": True,
        "truth_read": False,
        "new_solver_runs": 0,
        "calibration_or_test_algorithm_runs": 0,
        "new_dev_parents": 0,
        "formal_reference_admitted": False,
        "cases": cases,
        "interpretation": {
            "accepted_new_wedge_edges": total_new_edges,
            "cases_with_first_queue_divergence": [
                scene for scene, case in cases.items() if case["trace_divergence"] is not None
            ],
            "cases_with_interval_change_on_replayed_prefix": interval_changes,
            "counterfactual_boundary": "A divergent saved trace is truncated at its first queue mismatch; no downstream search outcome or timed solver gain is inferred.",
            "formal_reference_admitted": False,
            "next_gate": "keep F16 formal reference unavailable until full native resource and identity admission is separately completed",
        },
    }
    write_json(ANALYSIS, result)
    print(json.dumps({"status": result["status"], "run_id": RUN_ID,
                      "analysis": str(ANALYSIS.relative_to(ROOT))}, ensure_ascii=False))


def verify():
    record = verify_posthoc_record()
    result = read_json(ANALYSIS)
    if (result["status"] != "completed_f16_native_wedge_public_replay"
            or result["evidence_status"] != "exploratory_posthoc_not_preregistered"
            or result["protocol_record_sha256"] != sha256_file(POSTHOC_RECORD)
            or result["source_hashes"] != record["sources"]
            or result["input_hashes"] != record["inputs"]
            or result["parent_artifact_hashes"] != record["parent_artifacts"]
            or result["new_solver_runs"] != 0
            or result["new_dev_parents"] != 0
            or result["truth_read"] is not False):
        raise ValueError("Public wedge replay receipt changed")
    if any(name.startswith("dualstar.baselines") for name in sys.modules):
        raise RuntimeError("Public wedge replay imported a numerical proposer")
    replayed = {scene: replay_public_case(scene) for scene in EXPECTED}
    if replayed != result["cases"]:
        raise ValueError("Public wedge replay is not deterministic")
    for case in replayed.values():
        if case["new_edge_count"] == 0 and (not case["replay_complete"] or not case["summary_identical"]):
            raise ValueError("Zero-edge replay must finish and exactly match the v2 summary")
        if case["trace_divergence"] is not None and case["replay_complete"]:
            raise ValueError("A queue-divergent trace cannot be reported as fully replayed")
    print(json.dumps({"status": "passed_f16_native_wedge_public_replay_replay",
                      "run_id": RUN_ID, "cases": len(replayed),
                      "new_edge_counts": {scene: row["new_edge_count"] for scene, row in replayed.items()},
                      "queue_divergences": {scene: row["trace_divergence"] for scene, row in replayed.items()},
                      "numerical_proposer_imported": False}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("document", "run", "verify"))
    args = parser.parse_args()
    {"document": document_posthoc_protocol, "run": run, "verify": verify}[args.phase]()
