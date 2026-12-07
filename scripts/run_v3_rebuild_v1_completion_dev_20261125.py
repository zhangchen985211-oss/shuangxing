#!/usr/bin/env python3
"""Preregister, run and replay the fresh N=5 comparison with public-only workers."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
import math
from pathlib import Path
from statistics import median
import sys
import tempfile

import numpy as np

import run_v3_rebuild_v1_geometry_dev_20261125 as geom
from v3_rebuild_v1_completion import EXTRA_SLOTS, METHOD, PROPOSAL_SECONDS
from v3_rebuild_v1_completion_protocol import (
    AS_BYTES, PUBLISH_RESERVE_S, load, lock_worker, replay, returned, source_receipt, validate_proposal,
)

ROOT = geom.ROOT
RUN = ROOT / "runs/20261125_v3_rebuild_v1_completion_dev_v1"
OLD = geom.RUN_ROOT
PROBE = ROOT / "runs/20261125_v3_rebuild_v1_completion_probe_v1/summary.json"
PLAN = ROOT / "docs/archive/技术实施方案_从零实现_完整版_20261117_v1.59.md"
SPEC = ROOT / "docs/审查附件/v3_rebuild_v1两阶段补全开发预登记_v1.0.md"
STAGES = ("nominal", "low_parallax", "high_noise", "clustered", "motion_rotation")
PARENTS_PER_STAGE = 4
FIRST_SEED = 202611252201
WALL_S = 30.
PARALLEL_CASES = 3
WIDTHS = {"g0": 4, "wide64": 64, "completion": 4}
ROLES = tuple(WIDTHS)


def specs() -> list[dict]:
    """Deterministic physical draws independent of IDs, noise and input order."""
    result = []
    for stage_index, stage in enumerate(STAGES):
        for index in range(PARENTS_PER_STAGE):
            seed = FIRST_SEED + PARENTS_PER_STAGE * stage_index + index
            rng = geom.rng(seed, "completion-dev-v1-physics")
            speed = .22 if stage == "motion_rotation" else .14
            xy = rng.uniform(-.73, .73, size=(5, 2))
            z = rng.uniform(5.7, 9., size=5)
            velocities = rng.uniform(-speed, speed, size=(5, 3))
            if stage == "clustered":
                xy[:3] = rng.uniform(-.30, .30, size=2) + rng.uniform(-.12, .12, size=(3, 2))
                z[:3] = rng.uniform(6., 7.4) + rng.uniform(-.25, .25, size=3)
                velocities[:3] *= .55
            separation = (.075, .15) if stage == "low_parallax" else (.27, .45)
            yaw = (.115, .16) if stage == "motion_rotation" else (.025, .09)
            direction = int(rng.choice((-1, 1)))
            result.append({"parent_id": f"cdev_{stage}_{index:02d}", "stage": stage, "seed": seed,
                           "sigma_rad": 4e-4 if stage == "high_noise" else 2e-4,
                           "C_B": [direction * float(rng.uniform(*separation)), float(rng.uniform(-.065, .065)),
                                   float(rng.uniform(-.035, .035))],
                           "yaw_rad": direction * float(rng.uniform(*yaw)),
                           "X0": [list(v) for v in zip(xy[:, 0], xy[:, 1], z, strict=True)],
                           "V": velocities.tolist()})
    return result


def registration() -> dict:
    if load(PROBE)["status"] != "PASS_COMPLETION_PROBE":
        raise RuntimeError("the N=5 mechanism probe did not pass")
    parents = specs()
    signatures = [geom.parent_signature(spec) for spec in parents]
    original_manifest = OLD / "dataset/manifest.json"
    known_signatures = {case["parent_signature"] for case in load(original_manifest)["cases"]}
    if len(set(signatures)) != len(parents) or known_signatures & set(signatures):
        raise RuntimeError("physical geometry duplicates a parent within the batch or the original geometry dev")
    return {"schema_version": "v3-completion-fresh-dev-registration-v1", "run_id": RUN.name,
            "role": "fresh_geometry_dev", "method": METHOD, "date": "2026-11-25", "N": 5, "K": [2, 3],
            "parents": [{**spec, "signature": sig} for spec, sig in zip(parents, signatures, strict=True)],
            "old_manifest_sha256": geom.sha_file(original_manifest),
            "old_physical_signatures": sorted(known_signatures), "probe_sha256": geom.sha_file(PROBE),
            "sources": source_receipt(Path(__file__).resolve(), PLAN, SPEC),
            "arm_requests": {name: request(name) for name in ROLES},
            "resources": {"wall_limit_s": WALL_S, "return_reserve_s": PUBLISH_RESERVE_S, "threads": 1,
                          "address_space_bytes": AS_BYTES, "parallel_cases": PARALLEL_CASES,
                          "probe_cap_s": PROPOSAL_SECONDS, "extra_mapping_slots": EXTRA_SLOTS,
                          "timing": "process launch through worker result fsync", "max_retries": 0},
            "scoring": {"unit": "physical parent", "candidate_only": True, "all_predictions_before_truth": True,
                        "stage_for_all_parents": list(STAGES), "denominator": "all registered cases including failures",
                        "gate": "see frozen preregistration v1.0"}}


def request(role: str) -> dict:
    return {"mode": "completion" if role == "completion" else "g0",
            "params": {**geom.PRODUCTION, "beam_width": WIDTHS[role]}}


def read_cases(reg: dict, *, verify: bool) -> tuple[Path, list[dict]]:
    dataset = RUN / "dataset"
    reg_hash = geom.sha_file(RUN / "registration.json")
    if not dataset.exists():
        if verify:
            raise RuntimeError("missing sealed dataset")
        with tempfile.TemporaryDirectory(prefix=".generation-", dir=RUN) as work:
            stage = Path(work) / "dataset"
            stage.mkdir(mode=0o700)
            cases = [geom.make_case(stage, spec, k) for spec in reg["parents"] for k in (2, 3)]
            geom.store(stage / "manifest.json", {"registration_sha256": reg_hash, "cases": cases})
            stage.rename(dataset)
    manifest = load(dataset / "manifest.json")
    cases = manifest["cases"]
    expected = [(spec["parent_id"], k, geom.opaque_id(spec["parent_id"], k), spec["signature"])
                for spec in reg["parents"] for k in (2, 3)]
    if (manifest["registration_sha256"] != reg_hash or len({c["opaque_id"] for c in cases}) != len(expected)
            or [(c["parent_id"], c["K"], c["opaque_id"], c["parent_signature"]) for c in cases] != expected):
        raise RuntimeError("generated case roster or geometry signature drift")
    publish("generation_lock.json", {"registration_sha256": reg_hash,
                                     "manifest_sha256": geom.sha_file(dataset / "manifest.json")}, verify)
    return dataset, cases


def read_public(dataset: Path, cases: list[dict]) -> dict:
    batches, endpoints = {}, {}
    for case in cases:
        opaque, k, parent = case["opaque_id"], case["K"], case["parent_id"]
        path = geom.scene_path(dataset, case)
        if geom.public_hashes(path.parents[1]) != case["public_sha256"]:
            raise RuntimeError("generated public files changed")
        batch = geom.read_batch(path, opaque)
        batch.require_core(n_supported=(5,), k_supported=(2, 3))
        if batch.input_hash != case["input_sha256"] or batch.k != k:
            raise RuntimeError("generated input binding drift")
        rows = [json.loads(raw) for raw in path.read_bytes().splitlines()]
        ends = sorted(geom.canonical({key: val for key, val in row.items() if key != "epoch"})
                      for row in rows if row["frame_time_s"] in (0., 1.))
        times = {0., 1.} if k == 2 else set(geom.TIMES)
        if (len(ends) != 20 or {row["frame_time_s"] for row in rows} != times
                or (parent in endpoints and endpoints[parent] != ends)):
            raise RuntimeError("K roles do not share exactly the registered endpoint observations")
        endpoints[parent] = ends
        batches[opaque] = batch
    return batches


def publish(relative: str, value: dict, verify: bool) -> None:
    path = RUN / relative
    if verify and not path.is_file():
        raise RuntimeError(f"missing receipt in read-only verification: {path}")
    geom.store(path, value)


def check_decision(solver: dict, batch, top: list[dict]) -> tuple[int, ...]:
    if (solver["scene_id"] != batch.scene_id or solver["objective_version"] != "objective_v1"
            or solver["confirmation_policy"] != "candidate_only" or solver["discrete_exhaustive"]):
        raise RuntimeError("candidate output policy drift")
    if not top:
        if (solver["state"] != "undetermined" or solver["predicted_mapping"]
                or any(solver[key] is not None for key in ("J", "q", "pose", "top2_gap"))):
            raise RuntimeError("undetermined result included a candidate")
        return ()
    for row in top:
        replay(batch, row)
    best = top[0]
    mapping = tuple(best["mapping_columns"])
    pairs = [[int(a), int(batch.tracklet_ids_b[b])] for a, b in zip(batch.tracklet_ids_a, mapping, strict=True)]
    gap = max(0., top[1]["J"] - best["J"]) if len(top) == 2 else None
    if (solver["state"], solver["predicted_mapping"], solver["J"], solver["q"], solver["pose"], solver["top2_gap"]) != (
            "candidate_match", pairs, best["J"], best["q"], best["pose"], gap):
        raise RuntimeError("exported decision disagrees with replayable top candidate")
    return mapping


def best_from_ledger(rows: dict) -> list[tuple[float, tuple[int, ...]]]:
    return sorted((j, mapping) for mapping, row in rows.items() if (j := geom.feasible_j(row)) is not None)


def check_g0(solver: dict, role: str, batch) -> dict:
    diag = solver["diagnostics"]
    params = request(role)["params"]
    if (solver["method"] != "g0-beam" or any(diag.get("five_point_subsets_requested" if key == "five_point_subsets" else key) != val
                                             for key, val in params.items())):
        raise RuntimeError("G0 per-mapping settings changed")
    rows = geom.fit_rows(solver)
    if (len(rows) != diag["mappings_started"] or len(rows) > WIDTHS[role]
            or sum(fit["completed"] for fit in rows.values()) != diag["mappings_completed"]
            or any(row["seed"]["extra_seeds_supplied"] != 0 for row in rows.values())):
        raise RuntimeError("G0 mapping fit ledger drift")
    complete = diag["completion_state"] == "beam_complete"
    if complete and (diag["timed_out"] or len(rows) != WIDTHS[role]
                     or not all(row["completed"] for row in rows.values()) or not diag["ranking_complete"]):
        raise RuntimeError("G0 completion status disagrees with fit and rank ledgers")
    top = diag.get("top_candidates", [])
    if [(row["J"], tuple(row["mapping_columns"])) for row in top] != best_from_ledger(rows)[:2]:
        raise RuntimeError("G0 final selection drift")
    return {"top": top, "chosen": check_decision(solver, batch, top), "fit": rows, "pool": set(rows),
            "complete": complete, "timed_out": diag["timed_out"]}


def check_completion(solver: dict, batch) -> dict:
    base = check_g0(solver["baseline"], "completion", batch)
    if solver["method"] != METHOD:
        raise RuntimeError("unexpected completion method")
    status, proposal = solver["status"], solver["proposal"]
    if not base["complete"]:
        if status != "baseline_incomplete" or proposal is not None:
            raise RuntimeError("completion ran after an incomplete baseline")
        novel = []
    else:
        if status not in {"complete", "timeout", "fit_incomplete"}:
            raise RuntimeError("unexpected optional branch state")
        novel = validate_proposal(proposal, batch, base["pool"])
        if proposal["status"] == "timeout" and status != "timeout":
            raise RuntimeError("unreported proposal timeout")
    added, added_top = {}, []
    for item in solver["added_fits"]:
        row, diag = item["row"], item["fit"]
        mapping = tuple(row["mapping_columns"])
        if (len(added) >= len(novel) or mapping != novel[len(added)]
                or diag["seed"]["extra_seeds_supplied"] != 0):
            raise RuntimeError("additional fit did not use the frozen per-mapping contract")
        j = geom.feasible_j(diag)
        if (j is not None) != row["feasible"] or (j is not None and j != row["J"]):
            raise RuntimeError("additional fit ledger and row disagree")
        if row["feasible"]:
            replay(batch, row)
            added_top.append(row)
        added[mapping] = {"mapping_columns": list(mapping), **diag}
    if status == "complete" and (len(added) != len(novel) or any(not row["completed"] for row in added.values())):
        raise RuntimeError("incomplete novel fits published as a complete decision")
    top = sorted(base["top"] + (added_top if status == "complete" else []),
                 key=lambda row: (row["J"], tuple(row["mapping_columns"])))[:2]
    if solver["top_candidates"] != top:
        raise RuntimeError("completion fallback or final decision does not replay")
    return {"chosen": check_decision(solver, batch, top), "fit": {**base["fit"], **added},
            "base_fit": base["fit"], "pool": base["pool"] | set(novel), "complete": status == "complete",
            "base_pool": base["pool"], "timed_out": status == "timeout" or base["timed_out"]}


def score_case(case: dict, dataset: Path, batch, locks: dict, stage: str) -> dict:
    evaluations = {}
    for role in ROLES:
        receipt = locks[role]
        if returned(receipt, case):
            solver = receipt["payload"]["solver"]
            evaluations[role] = check_completion(solver, batch) if role == "completion" else check_g0(solver, role, batch)
        else:
            evaluations[role] = {"chosen": (), "fit": {}, "pool": set(), "complete": False,
                                 "timed_out": receipt["payload"]["worker_state"] == "wall_timeout"}
    overlap_comparisons = 0
    for i, a in enumerate(ROLES):
        for b in ROLES[i + 1:]:
            first = evaluations[a]["fit"]
            second = evaluations[b]["fit"]
            for mapping in first.keys() & second.keys():
                if first[mapping]["completed"] and second[mapping]["completed"]:
                    if first[mapping] != second[mapping]:
                        raise RuntimeError("shared mapping fit changed between arms")
                    overlap_comparisons += 1
    if evaluations["completion"]["complete"] and evaluations["g0"]["complete"]:
        if evaluations["completion"]["base_fit"] != evaluations["g0"]["fit"]:
            raise RuntimeError("completion did not preserve the original G0 prefix")

    path = geom.case_path(dataset, case) / "private/truth.json"
    raw = path.read_bytes()
    data = json.loads(raw)
    truth = tuple(data["true_mapping_columns"])
    if (geom.sha_bytes(raw) != case["truth_sha256"] or truth not in geom.ALL_MAPPINGS
            or (data["opaque_id"], data["parent_id"], data["K"]) != (case["opaque_id"], case["parent_id"], case["K"])
            or data["a_ids_sorted"] != batch.tracklet_ids_a.tolist() or data["b_ids_sorted"] != batch.tracklet_ids_b.tolist()):
        raise RuntimeError("private scoring identity drift")
    geometry = data["geometry"]
    rotation = np.asarray(geometry["R_AB"])
    translation = -rotation @ np.asarray(geometry["C_B"])
    true_pose = geom.replay_pose(batch, truth, {"R": rotation, "t": translation}, geom.PRODUCTION["v_floor"])
    if not true_pose["positive_depth"]:
        raise RuntimeError("new geometry failed generator positive-depth replay")
    scores = {}
    for role, evaluation in evaluations.items():
        receipt = locks[role]
        payload = receipt["payload"]
        chosen = evaluation["chosen"]
        tp = sum(a == b for a, b in zip(chosen, truth))
        within_wall = receipt["result_fsync_wall_s"] <= WALL_S
        scores[role] = {"chosen": list(chosen), "returned": bool(chosen), "in_pool": truth in evaluation["pool"],
                        "fit_complete": evaluation["fit"].get(truth, {}).get("completed", False),
                        "full_correct": chosen == truth, "tp": tp, "fp": len(chosen) - tp, "fn": len(truth) - tp,
                        "complete": evaluation["complete"] and within_wall,
                        "timed_out": evaluation["timed_out"] or not within_wall,
                        "worker_state": payload["worker_state"], "result_fsync_wall_s": receipt["result_fsync_wall_s"],
                        "algorithm_elapsed_s": payload.get("algorithm_elapsed_s"),
                        "peak_rss_kib": payload.get("resources", {}).get("peak_rss_kib")}
    return {"parent_id": case["parent_id"], "stage": stage, "K": case["K"], "opaque_id": case["opaque_id"],
            "physical_signature": case["parent_signature"], "truth": list(truth), "scores": scores,
            "shared_fit_rows_verified": overlap_comparisons}


def summarize(rows: list[dict]) -> dict:
    base = [row["scores"]["g0"] for row in rows]
    out = {}
    for role in ROLES:
        arm = [row["scores"][role] for row in rows]
        wall = sorted(score["result_fsync_wall_s"] for score in arm)
        rss = [score["peak_rss_kib"] for score in arm if score["peak_rss_kib"] is not None]
        out[role] = {key: sum(score[key] for score in arm) for key in
                     ("returned", "in_pool", "fit_complete", "full_correct", "tp", "fp", "fn", "complete", "timed_out")}
        out[role].update(rescues=sum(not b["full_correct"] and a["full_correct"] for a, b in zip(arm, base, strict=True)),
                         regressions=sum(b["full_correct"] and not a["full_correct"] for a, b in zip(arm, base, strict=True)),
                         failures=len(arm) - out[role]["complete"], wall_median_s=median(wall),
                         wall_p95_s=wall[math.ceil(.95 * len(wall)) - 1], wall_max_s=wall[-1],
                         max_rss_kib=max(rss, default=None))
    return {"scenes": len(rows), "physical_parents": len({row["physical_signature"] for row in rows}), "arms": out}


def gate(overall: dict, by_k: dict) -> dict:
    base, wide, completion = [overall["arms"][role] for role in ROLES]
    k2 = by_k["2"]["arms"]
    checks = {"coverage_gain": completion["in_pool"] > base["in_pool"],
              "full_scene_gain": completion["full_correct"] > base["full_correct"],
              "K2_gain": k2["completion"]["full_correct"] > k2["g0"]["full_correct"],
              "no_regressions": completion["regressions"] == 0,
              "fp_fn_no_increase": completion["fp"] <= base["fp"] and completion["fn"] <= base["fn"],
              "complete_comparison": all(arm["complete"] == overall["scenes"] for arm in overall["arms"].values())}
    wide_dominates = (wide["complete"] == overall["scenes"] and wide["full_correct"] >= completion["full_correct"]
                      and k2["wide64"]["full_correct"] >= k2["completion"]["full_correct"]
                      and all(wide[key] <= completion[key] for key in ("fp", "fn", "wall_median_s", "wall_p95_s")))
    decision = ("STOP_COMPLETION_DEV" if not all(checks.values()) else
                "PREFER_FIXED_WIDTH_CONTROL" if wide_dominates else "PASS_FOR_SCALE_PREFLIGHT")
    return {"decision": decision, "checks": checks, "wide_dominates": wide_dominates}


def execute(mode: str) -> dict:
    verify = mode == "verify"
    reg = registration()
    lock_file = RUN / "registration.json"
    if mode in {"register", "initial"}:
        RUN.mkdir(mode=0o700)
        geom.store(lock_file, reg)
    elif load(lock_file) != reg:
        raise RuntimeError("registered source, runtime or design changed")
    reg_hash = geom.sha_file(lock_file)
    if mode == "register":
        return {"status": "COMPLETION_DEV_REGISTERED", "registration_sha256": reg_hash,
                "physical_parents": len(reg["parents"]), "scenes": len(reg["parents"]) * 2}
    dataset, cases = read_cases(reg, verify=verify)
    batches = read_public(dataset, cases)

    def run_case(index: int, case: dict) -> tuple[str, dict]:
        opaque = case["opaque_id"]
        offset = index % len(ROLES)
        records = {}
        for role in ROLES[offset:] + ROLES[:offset]:
            records[role] = lock_worker(RUN / "anonymous" / opaque / f"{role}.json",
                                        geom.case_path(dataset, case), case, role, request(role), reg_hash,
                                        wall_s=WALL_S, verify_only=verify)
        return opaque, records

    records = {}
    with ThreadPoolExecutor(max_workers=PARALLEL_CASES) as pool:
        for job in as_completed(pool.submit(run_case, i, case) for i, case in enumerate(cases)):
            opaque, records[opaque] = job.result()
    # Recheck code and public files before publishing the batch-level lock.
    if registration() != reg or len(records) != len(cases):
        raise RuntimeError("source files or roster drift during execution")
    read_public(dataset, cases)
    file_hashes = {}
    for opaque, arms in sorted(records.items()):
        for role, receipt in arms.items():
            raw = geom.canonical(receipt)
            if (RUN / "anonymous" / opaque / f"{role}.json").read_bytes() != raw:
                raise RuntimeError("anonymous receipt drift before seal")
            file_hashes[f"{opaque}/{role}"] = geom.sha_bytes(raw)
    publish("prediction_lock.json", {"registration_sha256": reg_hash, "locks": file_hashes,
                                     "generation_lock_sha256": geom.sha_file(RUN / "generation_lock.json")}, verify)
    stage_by_parent = {spec["parent_id"]: spec["stage"] for spec in reg["parents"]}
    rows = []
    for case in cases:
        opaque, parent = case["opaque_id"], case["parent_id"]
        detail = score_case(case, dataset, batches[opaque], records[opaque], stage_by_parent[parent])
        detail["anonymous_lock_sha256"] = {role: file_hashes[f"{opaque}/{role}"] for role in ROLES}
        publish(f"scores/{parent}/k{case['K']}.json", detail, verify)
        rows.append(detail)
    overall = summarize(rows)
    by_k = {str(k): summarize([row for row in rows if row["K"] == k]) for k in (2, 3)}
    summary = {"status": "COMPLETION_DEV_SCORED", "registration_sha256": reg_hash,
               "prediction_lock_sha256": geom.sha_file(RUN / "prediction_lock.json"),
               "anonymous_locks": len(file_hashes), "scoring_receipts": len(rows),
               "shared_fit_rows_verified": sum(row["shared_fit_rows_verified"] for row in rows),
               "overall": overall, "by_K": by_k,
               "by_stage_and_K": {stage: {str(k): summarize([row for row in rows if row["stage"] == stage and row["K"] == k])
                                           for k in (2, 3)} for stage in STAGES}, "gate": gate(overall, by_k),
               "score_sha256": {f"{row['parent_id']}/k{row['K']}": geom.sha_bytes(geom.canonical(row)) for row in rows}}
    publish("summary.json", summary, verify)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--resume", action="store_true")
    options.add_argument("--verify-only", action="store_true")
    options.add_argument("--register-only", action="store_true")
    args = parser.parse_args()
    if Path(sys.executable).resolve() != geom.PYTHON.resolve():
        raise RuntimeError("use the shuangxing environment")
    mode = "verify" if args.verify_only else "resume" if args.resume else "register" if args.register_only else "initial"
    mutex = RUN.parent / f".{RUN.name}.supervisor.lock"
    with mutex.open("r" if args.verify_only else "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        summary = execute(mode)
    print(json.dumps({key: value for key, value in summary.items() if key not in {"by_stage_and_K", "score_sha256"}},
                     ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
