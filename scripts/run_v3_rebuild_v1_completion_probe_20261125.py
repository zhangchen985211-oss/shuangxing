#!/usr/bin/env python3
"""Anonymous proposal replay on 10 already-used N=5 development cases.

No new image/geometry data, G0 solves, or private truth reads. After all new
proposals are locked, score using previously locked development fit records.
"""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
from statistics import median
import sys

import run_v3_rebuild_v1_geometry_dev_20261125 as geom
from v3_rebuild_v1_completion import METHOD, PROPOSAL_SECONDS
from v3_rebuild_v1_completion_protocol import load, lock_worker, returned, source_receipt, validate_proposal

ROOT = geom.ROOT
SOURCE = ROOT / "runs/20261125_v3_rebuild_v1_geometry_dev_v2"
RUN = ROOT / "runs/20261125_v3_rebuild_v1_completion_probe_v1"
WALL_S = 18.
REPLAY_CASE = ("p03_clustered", 2)
SOURCE_FILES = ("registration.json", "generation_lock.json", "prediction_lock.json", "summary.json", "dataset/manifest.json")


def registration() -> dict:
    manifest = load(SOURCE / "dataset/manifest.json")
    cases = [{k: v for k, v in row.items() if k != "truth_sha256"} for row in manifest["cases"]]
    if len(cases) != 10 or len({c["opaque_id"] for c in cases}) != 10:
        raise RuntimeError("probe requires all 10 original anonymous cases")
    return {"schema_version": "v3-completion-probe-registration-v1", "run_id": RUN.name,
            "role": "known_dev_falsification_only", "method": METHOD, "date": "2026-11-25",
            "source": {name: geom.sha_file(SOURCE / name) for name in SOURCE_FILES},
            "sources": source_receipt(Path(__file__).resolve(), ROOT / "scripts/test_v3_completion_dev.py"),
            "cases": cases, "worker_wall_s": WALL_S, "proposal_seconds": PROPOSAL_SECONDS,
            "deterministic_replay_case": list(REPLAY_CASE), "reads_private_truth": False,
            "selection": "base fits + four novel proposals scored using original same-fit rows; no new solve",
            "screening_rule": "all execution complete, zero regressions, at least one K=2 rescue"}


def original_rows(index: dict, case: dict, role: str) -> tuple[dict, dict]:
    name = f"{case['opaque_id']}/{role}"
    path = SOURCE / "anonymous" / f"{name}.json"
    if geom.sha_file(path) != index[name]:
        raise RuntimeError("original prediction lock changed")
    solver = load(path)["payload"]["solver"]
    return geom.fit_rows(solver), solver


def execute(mode: str) -> dict:
    reg = registration()
    if mode == "initial":
        RUN.mkdir(mode=0o700)
        geom.store(RUN / "registration.json", reg)
    elif load(RUN / "registration.json") != reg:
        raise RuntimeError("probe registration changed")
    verify = mode == "verify"
    reg_hash = geom.sha_file(RUN / "registration.json")
    index = load(SOURCE / "prediction_lock.json")["locks"]
    original_summary = load(SOURCE / "summary.json")
    index_new, predictions, cases = {}, {}, reg["cases"]
    for case in cases:
        parent, k, opaque = case["parent_id"], case["K"], case["opaque_id"]
        base, base_solver = original_rows(index, case, "production")
        if base_solver["diagnostics"]["completion_state"] != "beam_complete" or len(base) != 4:
            raise RuntimeError("incomplete original G0 pool")
        request = {"mode": "probe", "seed": geom.PRODUCTION["seed"], "v_floor": geom.PRODUCTION["v_floor"],
                   "seconds": PROPOSAL_SECONDS, "excluded": [list(m) for m in sorted(base)]}
        location = geom.case_path(SOURCE / "dataset", case)
        repeats = ("proposal", "repeat") if (parent, k) == REPLAY_CASE else ("proposal",)
        for role in repeats:
            path = RUN / "anonymous" / opaque / f"{role}.json"
            record = lock_worker(path, location, case, role, request, reg_hash, wall_s=WALL_S, verify_only=verify)
            index_new[f"{opaque}/{role}"] = geom.sha_file(path)
            predictions[(opaque, role)] = record
    if registration() != reg:
        raise RuntimeError("source or code changed during proposal replay")

    def publish(name, data):
        path = RUN / name
        if verify and not path.is_file():
            raise RuntimeError(f"missing read-only receipt: {path}")
        geom.store(path, data)

    publish("prediction_lock.json", {"registration_sha256": reg_hash, "locks": index_new})
    # Read only the previously locked scoring receipt, never the private file.
    details = []
    deterministic = False
    for case in cases:
        parent, k, opaque = case["parent_id"], case["K"], case["opaque_id"]
        key = f"{parent}/k{k}"
        base, base_solver = original_rows(index, case, "production")
        full, full_solver = original_rows(index, case, "full_discrete_same_fit")
        if (not full_solver["discrete_exhaustive"] or set(full) != geom.ALL_MAPPINGS
                or not all(row["completed"] for row in full.values())):
            raise RuntimeError("original same-fit rows incomplete")
        row = predictions[(opaque, "proposal")]
        is_returned = returned(row, case)
        proposal = row["payload"]["solver"] if is_returned else None
        batch = geom.read_batch(geom.scene_path(SOURCE / "dataset", case), opaque)
        novel = validate_proposal(proposal, batch, set(base)) if is_returned else []
        complete = is_returned and proposal["status"] == "complete" and row["result_fsync_wall_s"] <= WALL_S
        if (parent, k) == REPLAY_CASE:
            again = predictions[(opaque, "repeat")]
            deterministic = (complete and returned(again, case) and again["result_fsync_wall_s"] <= WALL_S
                             and again["payload"]["solver"] == proposal)
        receipt = SOURCE / "receipts" / f"{key}.json"
        if geom.sha_file(receipt) != original_summary["receipt_sha256"][key]:
            raise RuntimeError("original scoring receipt changed")
        score = load(receipt)["summary"]
        truth = tuple(score["truth_columns"])
        baseline = tuple(score["roles"]["production"]["selected"])
        if baseline != tuple(base_solver["diagnostics"]["best_candidate"]["mapping_columns"]):
            raise RuntimeError("source baseline selection drift")
        feasible = sorted((j, m) for m in set(base) | set(novel) if (j := geom.feasible_j(full[m])) is not None)
        chosen = feasible[0][1] if feasible else ()
        details.append({"case": key, "K": k, "physical_block": case["parent_signature"],
                        "complete": complete, "proposed": [list(m) for m in novel],
                        "base_in_pool": truth in base, "new_in_pool": truth in base or truth in novel,
                        "base_correct": baseline == truth, "replay_correct": chosen == truth,
                        "replay_mapping": list(chosen), "probe_wall_s": row["result_fsync_wall_s"]})
    complete_n = sum(row["complete"] for row in details)
    regressions = sum(row["base_correct"] and not row["replay_correct"] for row in details)
    rescues_k2 = sum(row["K"] == 2 and not row["base_correct"] and row["replay_correct"] for row in details)
    passes = complete_n == len(cases) and deterministic and not regressions and rescues_k2 > 0
    summary = {"status": "PASS_COMPLETION_PROBE" if passes else "STOP_COMPLETION_PROBE",
               "registration_sha256": reg_hash, "prediction_lock_sha256": geom.sha_file(RUN / "prediction_lock.json"),
               "case_count": len(cases), "physical_blocks": len({c["parent_signature"] for c in cases}),
               "locked_proposal_count": len(index_new), "complete": complete_n, "deterministic_repeat": deterministic,
               "original_in_pool": sum(row["base_in_pool"] for row in details),
               "replay_in_pool": sum(row["new_in_pool"] for row in details),
               "original_correct": sum(row["base_correct"] for row in details),
               "replay_correct": sum(row["replay_correct"] for row in details), "K2_rescues": rescues_k2,
               "regressions": regressions, "probe_median_wall_s": median(row["probe_wall_s"] for row in details),
               "cases": details, "evidence_scope": "already-used mechanism; probe time only + reused locked fits"}
    publish("summary.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume", action="store_true")
    group.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if Path(sys.executable).resolve() != geom.PYTHON.resolve():
        raise RuntimeError("use the registered shuangxing environment")
    lock = ROOT / "runs" / f".{RUN.name}.supervisor.lock"
    with lock.open("r" if args.verify_only else "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        summary = execute("verify" if args.verify_only else "resume" if args.resume else "initial")
    print(json.dumps({key: value for key, value in summary.items() if key != "cases"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
