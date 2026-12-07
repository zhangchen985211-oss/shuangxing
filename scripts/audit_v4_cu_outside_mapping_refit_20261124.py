"""Fit known pool-excluded mappings against the frozen U winner, for diagnosis."""

import argparse
import fcntl
import math
import os
from pathlib import Path
import resource
import sys
import time

import cv2
import numpy as np
from threadpoolctl import threadpool_info

import audit_v4_cu_shortlist_rank_coverage_20261124 as ranking
import audit_v4_cu_tracker_admission_20261124 as tracking
import audit_v4_cu_tracker_handoff_u_20261124 as handoff
from dualstar.baselines import g0_v4 as g0, g0_v4_rank as rank, g0_v4_uniform_refit as uniform
from run_v4_cl_uniform_refit_20261124 import _save_atomic, _same_ordered_costs
from run_v4_fresh_dev_arms_20261123 import _replay_candidate
from v4_candidate_artifacts import digest, load, require

OUT = ranking.ROOT / "runs/20261124_v4_cu_outside_mapping_refit_v1"
SCREEN = "shuangxing_v4_cu_outside_refit_20261124"
CASE_LIMIT = 58.0
RANK_VERIFY_SHA = "30512d9ed4b67489b09f7d4633f5ec404c10307fc95f384f35e0b8ebecbfc073"
HANDOFF_VERIFY_SHA = "c8474b006db6548055a0c72dd878bc7a87a592b596d5da4934191b2193e274a4"
SCOPE = "post_lock_truth_selected_mapping_diagnostic_only"


def _ranked_cases(opened):
    verified = ranking._locked_json(ranking.OUT / "verification.json", RANK_VERIFY_SHA)
    study = ranking._locked_json(ranking.OUT / "analysis.json", verified["analysis_sha256"])
    require(verified["all_frozen_top32_replayed"] is True and verified["replayed_rankings"] == 52,
            "Missing verified rank-32 replay")
    cases = {}
    for row in study["cases"]:
        record = row.get("rank", {})
        if record.get("true_mapping_rank", 0) <= g0.BEAM_WIDTH:
            continue
        key, sid = row["batch"], row["opaque_id"]
        case_id = f"{key}/{sid}"
        path = ranking.OUT / "cases" / key / f"{sid}.json"
        require(ranking._locked_json(path, verified["case_sha256"][case_id]) == row,
                f"Rank row disagrees with verified checkpoint: {case_id}")
        source, binding = opened[key]
        public, inputs = ranking._scene_input(key, binding["roster"].index(sid), source)
        require(inputs is not None and all(row[field] == value for field, value in public.items()),
                f"Frozen case inputs differ: {case_id}")
        batch, reference, _, _ = inputs
        require(list(reference) == record["true_mapping_columns"], f"Reference mapping differs: {case_id}")
        run, _, _, _, pred_lock, _ = source
        pred_sha = pred_lock["scene_artifacts"]["U"][sid]["payload/result.json"]
        prediction = ranking._locked_json(run / "U" / sid / "payload/result.json", pred_sha)["prediction"]
        cases[case_id] = (batch, prediction, {
            "input_hash": batch.input_hash, "reference_columns": list(reference),
            "reference_proxy_rank": record["true_mapping_rank"], "reference_proxy_J": record["true_mapping_proxy_J"],
            "permutations": record["permutations_ranked"], "solver_receipt_sha256": pred_sha,
        })
    require([sum(name.startswith(f"{key}/") for name in cases) for key in ("pilot", "fresh")] == [3, 6],
            "Expected all three pilot and six fresh pool exclusions")
    return cases


def _new_handoff(source, binding):
    sid = "S3136"
    index = binding["roster"].index(sid)
    verify = ranking._locked_json(handoff.OUT / "verification.json", HANDOFF_VERIFY_SHA)
    lock = ranking._locked_json(handoff.OUT / "predictions_frozen.json", verify["prediction_lock_sha256"])
    tracker_verify = ranking._locked_json(tracking.OUT / "verification.json", handoff.TRACKER_VERIFY_SHA)
    report = ranking._locked_json(tracking.OUT / "analysis.json", tracker_verify["analysis_sha256"])
    require(report["summaries"]["fresh"]["adapter_admitted"]["gained"] == [sid],
            "Unexpected newly admitted fresh cases")
    row = report["cases"]["fresh"][index]
    track, batch, decision, _, _, solver = handoff._case_input(source, index, row)
    folder = handoff.OUT / "cases" / "fresh" / sid
    pred_sha = lock["prediction_sha256"][f"fresh/{sid}"]
    receipt = ranking._locked_json(folder / "prediction.json", pred_sha)
    require(handoff._verified_candidate(receipt["output"], digest(folder / "job.json"), batch, decision, solver)
            == receipt["terminal"] == "candidate", "Missing locked S3136 handoff prediction")
    pred = receipt["output"]["prediction"]

    frozen_score = source[3]["rows"]["U"][index]["score"]
    labels = tracking._labels(frozen_score)
    observed = tracking._coverage(track, labels, set(frozen_score["common_ids"]))
    ids = {}
    for side in ("A", "B"):
        require(observed[side]["complete"], f"Incomplete frozen handoff: {sid}/{side}")
        refs = observed[side]["selected_endpoint_refs"]
        ids[side] = [labels[side][tuple(pair[0])] for pair in refs]
    reference = tuple(ids["B"].index(target) for target in ids["A"])
    ranked = sorted(rank._rankings(batch, "norm_r2", time.monotonic() + 30.0))
    beam = [{"mapping_columns": list(p), "rank_J": c} for c, p in ranked[:g0.BEAM_WIDTH]]
    cost, position = next((c, i) for i, (c, p) in enumerate(ranked, 1) if p == reference)
    require(position > g0.BEAM_WIDTH and len(ranked) == math.factorial(len(batch.ids_a))
            and _same_ordered_costs(pred["diagnostics"]["ranked_beam"], beam, "rank_J"),
            "Handoff ranking does not replay")
    return batch, pred, {"input_hash": batch.input_hash, "reference_columns": list(reference),
                         "reference_proxy_rank": position, "reference_proxy_J": cost,
                         "permutations": len(ranked), "solver_receipt_sha256": pred_sha}


def _prepare():
    opened = {key: ranking._open_batch(key) for key in ranking.BATCHES}
    cases = {**_ranked_cases(opened), "fresh_tracker/S3136": _new_handoff(*opened["fresh"])}
    registration = {
        "kind": OUT.name, "scope": SCOPE,
        "inputs": {key: binding for key, (_, binding) in opened.items()},
        "rank_verification_sha256": RANK_VERIFY_SHA, "handoff_verification_sha256": HANDOFF_VERIFY_SHA,
        "source_sha256": {str(path.relative_to(ranking.ROOT)): digest(path) for path in (
            Path(__file__).resolve(), Path(ranking.__file__).resolve(), Path(tracking.__file__).resolve(),
            Path(handoff.__file__).resolve(), Path(g0.__file__).resolve(), Path(rank.__file__).resolve(),
            Path(uniform.__file__).resolve())},
        "cases": {name: info for name, (_, _, info) in cases.items()},
        "solver": uniform.configuration(), "deadline_s": CASE_LIMIT,
        "refit": "one fixed mapping; own baseline fit and the original frozen C incumbent as start centers",
        "winner": "original U winner, held fixed; other mappings not refitted",
        "resources": {"memory_bytes": ranking.MEMORY, "library_threads": 1}, "screen": SCREEN,
    }
    return registration, cases


def _witness_cost(batch, row):
    pose = row["pose"]
    value, positive, _ = g0._evaluate(np.asarray(pose["R"]), np.asarray(pose["t"]),
                                       batch.observations(tuple(row["mapping_columns"])))
    require(positive and math.isclose(value.J, row["J"], rel_tol=1e-10, abs_tol=1e-8),
            f"Invalid saved positive-depth witness: {batch.scene_id}")
    return float(value.J)


def _refit(case, stop):
    batch, prediction, info = case
    _replay_candidate(prediction, batch, batch, uniform.METHOD)
    diagnostics = prediction["diagnostics"]
    require(not diagnostics["timed_out"] and diagnostics["uniform_refit"]["state"] == "complete",
            "The comparison requires a completed U prediction")
    winner = diagnostics["candidates"][0]
    incumbent = diagnostics["uniform_refit"]["baseline_candidates"][0]
    _witness_cost(batch, winner)
    _witness_cost(batch, incumbent)
    reference = info["reference_columns"]
    require(tuple(reference) not in {tuple(row["mapping_columns"]) for row in diagnostics["ranked_beam"]},
            "Diagnostic mapping unexpectedly belongs to the shortlist")
    diag = {"mapping_seeds": [], "refinement_attempts": 0, "refinement_errors": 0}
    baseline = rank._fit_mapping(batch, tuple(reference), info["reference_proxy_J"], stop, 1, diag)
    centers = [incumbent] + ([{**baseline, "mapping_columns": reference}] if baseline is not None else [])
    summary = {"per_mapping": []}
    fitted = uniform._expand(batch, [{"mapping_columns": reference}], centers, stop, summary)
    [counts] = summary["per_mapping"]
    require(counts["starts"] == uniform.STARTS_PER_MAPPING, "Unexpected refinement allocation")
    fit = fitted[0] if fitted else None
    true_cost = _witness_cost(batch, fit) if fit is not None else None
    gap = true_cost - winner["J"] if true_cost is not None else None
    comparison = ("no_feasible_fit" if gap is None else
                  "tie" if math.isclose(true_cost, winner["J"], rel_tol=1e-10, abs_tol=1e-8) else
                  "lower_J" if gap < 0 else "higher_J")
    return {"comparison": comparison, "J_reference_minus_frozen_winner": gap,
            "baseline_reference_J": baseline["J"] if baseline else None, "reference_fit": fit,
            "frozen_U_winner_columns": winner["mapping_columns"], "frozen_U_winner_J": winner["J"],
            "frozen_C_incumbent_columns": incumbent["mapping_columns"], "frozen_C_incumbent_J": incumbent["J"],
            "baseline_refinement_attempts": diag["refinement_attempts"],
            "baseline_refinement_errors": diag["refinement_errors"], "refit": counts}


def _compute(case):
    start = time.monotonic()
    try:
        row = _refit(case, start + CASE_LIMIT)
        g0._check(start + CASE_LIMIT)
    except g0.DeadlineExceeded:
        row = {"comparison": "diagnostic_timeout"}
    return row, time.monotonic() - start


def audit(mode):
    require(sys.executable == ranking.PYTHON, "Use the existing shuangxing environment")
    if mode != "prepare":
        require(os.environ.get("STY", "").partition(".")[2] == SCREEN, "Use the registered screen")
        pools = threadpool_info()
        require(resource.getrlimit(resource.RLIMIT_AS) == (ranking.MEMORY,) * 2
                and pools and all(p["num_threads"] == 1 for p in pools),
                "Use the 2-GiB single-thread diagnostic envelope")
    cv2.setNumThreads(1)
    OUT.mkdir(mode=0o700, exist_ok=True)
    with (OUT / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        registration, cases = _prepare()
        reg_path = OUT / "registration.json"
        if mode == "prepare":
            _save_atomic(reg_path, registration)
            print(f"CU_OUTSIDE_REFIT_PREPARED cases={len(cases)} sha256={digest(reg_path)}", flush=True)
            return
        require(load(reg_path) == registration, "Outside-refit registration differs")
        reg_sha = digest(reg_path)
        rows, hashes = {}, {}
        for name, case in cases.items():
            path = OUT / "cases" / f"{name}.json"
            guard = {"case": name, "registration_sha256": reg_sha, **case[2]}
            if mode == "verify" or path.is_file():
                receipt = load(path)
                require(all(receipt[key] == value for key, value in guard.items()), f"Checkpoint differs: {name}")
                if mode == "verify":
                    expected, _ = _compute(case)
                    require(expected == receipt["result"], f"Numerical replay differs: {name}")
            else:
                result, elapsed = _compute(case)
                receipt = {**guard, "result": result, "elapsed_s": elapsed}
                path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                _save_atomic(path, receipt)
            rows[name], hashes[name] = receipt, digest(path)
            print(f"CASE {name} rank={receipt['reference_proxy_rank']} {receipt['result']['comparison']} "
                  f"delta_J={receipt['result'].get('J_reference_minus_frozen_winner')}", flush=True)
        analysis = {"registration_sha256": reg_sha, "scope": SCOPE,
                    "raw_images_opened": False, "truth_archives_opened": False, "formal_assets_accessed": False,
                    "cases": rows, "lower_J_cases": [name for name, row in rows.items()
                                                      if row["result"]["comparison"] == "lower_J"]}
        path = OUT / "analysis.json"
        if mode == "verify":
            require(load(path) == analysis, "Outside-refit analysis did not replay")
            _save_atomic(OUT / "verification.json", {"analysis_sha256": digest(path), "registration_sha256": reg_sha,
                                                     "case_sha256": hashes, "numerical_replay": True})
        else:
            _save_atomic(path, analysis)
        print(f"CU_OUTSIDE_REFIT_{'VERIFIED' if mode == 'verify' else 'COMPLETE'} cases={len(rows)} "
              f"lower_J={len(analysis['lower_J_cases'])} sha256={digest(path)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "run", "verify"))
    audit(parser.parse_args().mode)
