"""Replay the frozen norm_r2 ranking on the two scored synthetic dev batches."""

import argparse
from collections import Counter
import fcntl
import math
import os
from pathlib import Path
import re
import resource
import sys
import time

from audit_v4_fresh_dev_arms_20261123 import fate, target_mapping
from dualstar.baselines import g0_v4_rank as rank
from dualstar.io.v4_reader import _camera
from run_v4_cl_uniform_refit_20261124 import _save_atomic, _same_ordered_costs
from threadpoolctl import threadpool_info, threadpool_limits
from v4_1_full_dev_worker import admitted
from v4_candidate_artifacts import digest, load, require


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/20261124_v4_cu_shortlist_rank_diagnostics_v1"
SCREEN = "shuangxing_v4_cu_shortlist_diag_20261124"
PYTHON = "/home/ps/anaconda3/envs/shuangxing/bin/python"
WIDTHS = (32, 64, 128, 256)
ARMS = ("C", "U")
MEMORY = 2**31
BATCHES = {
    "pilot": (
        "20261124_v4_cl_uniform_refit_pilot_v1", "20261124_v4_fresh_dev_cl_v1",
        "c8d291d09879a79613972f09ad92285bd93cd31e9d901d173aaa2d6542c1da57",
        "51b35acd00c34ff12e393060183c2aca205cc88e0e1bbf4783580e9ac6a5aa95",
        None,
    ),
    "fresh": (
        "20261124_v4_fresh_dev_cu_arms_v1", "20261124_v4_fresh_dev_cu_v1",
        "de88f9a642030d8e7ed77e1c969ee6b2e841b192ba11bd6de33ce69534ffe570",
        "12ae5441341baf60c43cef2dd4b460a42e007468f610e5ccf598f1cc6bd3ae30",
        "3f89f26d61e54c7dd879dff065381e54929b687c95f3f3ae2b99b1385bb8f34a",
    ),
}


def _locked_json(path, expected):
    require(digest(path) == expected, f"Locked development artifact changed: {path}")
    return load(path)


def _open_batch(key):
    run_id, data_id, reg_sha, score_sha, verify_sha = BATCHES[key]
    run = ROOT / "runs" / run_id
    reg = _locked_json(ROOT / "reports" / f"{run_id}_registration.json", reg_sha)
    score_lock = _locked_json(run / "evaluation_lock.json", score_sha)
    if verify_sha is not None:
        verified = _locked_json(run / "verification_lock.json", verify_sha)
        require(verified["evaluation_lock_sha256"] == score_sha
                and verified["evaluation_sha256"] == score_lock["evaluation_sha256"]
                and verified["prediction_lock_sha256"] == score_lock["prediction_lock_sha256"]
                and verified["formal"] is False, "Fresh dev verification binding differs")
    pred_lock = _locked_json(run / "predictions_frozen.json", score_lock["prediction_lock_sha256"])
    evaluation = _locked_json(run / "evaluation.json", score_lock["evaluation_sha256"])
    public_lock = _locked_json(run / "public_frozen.json", pred_lock["public_frozen_sha256"])
    manifest = _locked_json(run / "public_manifest.json", public_lock["manifest_sha256"])
    roster = reg["roster"]
    require(reg["batch_id"] == data_id and reg["release_authorized"] is False
            and score_lock["registration_sha256"] == pred_lock["registration_sha256"]
            == evaluation["registration_sha256"] == public_lock["registration_sha256"] == reg_sha
            and evaluation["prediction_lock_sha256"] == score_lock["prediction_lock_sha256"]
            and manifest["role"] == "fresh_dev_only" and manifest["release_authorized"] is False
            and manifest["roster"] == pred_lock["roster"] == roster
            and len(roster) == len(set(roster)) == 32 and pred_lock["terminal_rows"] == 64
            and all(re.fullmatch(r"S\d{4}", sid) for sid in roster)
            and [row["opaque_id"] for row in reg["scenes"]] == roster
            and all([row["opaque_id"] for row in evaluation["rows"][arm]] == roster
                    and set(pred_lock["scene_artifacts"][arm]) == set(roster) for arm in ARMS)
            and reg["jobs"]["C"]["solver"] == rank.configuration("norm_r2", 1),
            f"Development batch binding or roster differs: {key}")
    for name, expected in reg["source_sha256"].items():
        if name.startswith("dualstar_assoc/dualstar/") or name == "scripts/v4_1_full_dev_worker.py":
            require(digest(ROOT / name) == expected, f"Frozen geometry or admission code changed: {name}")
    binding = {"run_id": run_id, "data_id": data_id, "registration_sha256": reg_sha,
               "evaluation_lock_sha256": score_sha, "verification_lock_sha256": verify_sha,
               "prediction_lock_sha256": score_lock["prediction_lock_sha256"],
               "evaluation_sha256": score_lock["evaluation_sha256"],
               "public_manifest_sha256": public_lock["manifest_sha256"], "roster": roster}
    public = ROOT / "data/v4_fresh_dev" / data_id / "payload/anonymous_stage"
    return (run, public, reg, evaluation, pred_lock, manifest), binding


def _scene_input(key, index, source):
    run, public, reg, evaluation, pred_lock, manifest = source
    scene = reg["scenes"][index]
    sid = scene["opaque_id"]
    scores, results, statuses = {}, {}, {}
    for arm in ARMS:
        hashes = pred_lock["scene_artifacts"][arm][sid]
        folder = run / arm / sid
        term = _locked_json(folder / "terminal.json", hashes["terminal.json"])
        commit = _locked_json(folder / "verified_commit.json", hashes["verified_commit.json"])
        result = _locked_json(folder / "payload/result.json", hashes["payload/result.json"])
        row = evaluation["rows"][arm][index]
        require(term["arm"] == arm and term["opaque_id"] == result["opaque_id"] == sid
                and term["status"] == commit["disposition"] == row["terminal"]
                and commit["result_sha256"] == hashes["payload/result.json"],
                f"Invalid scored C/U receipt: {key}/{arm}/{sid}")
        scores[arm], results[arm], statuses[arm] = row["score"], result, term["status"]
    c, u = (results[arm] for arm in ARMS)
    require(c["tracking"] == u["tracking"] and c["admission"] == u["admission"]
            and all(scores["C"][field] == scores["U"][field] for field in ("tracks", "common_ids")),
            f"C/U shared tracking or evaluation identities differ: {key}/{sid}")

    relative = f"{sid}/algorithm_input/camera.json"
    camera_file = public / relative
    require(digest(camera_file) == manifest["files"][relative], f"Saved public camera differs: {key}/{sid}")
    batch, decision = admitted(c["tracking"], _camera(camera_file), reg["jobs"]["C"])
    require(decision == c["admission"], f"Frozen admission does not replay: {key}/{sid}")
    mapping, scope = target_mapping(scores["C"], batch)
    predictions = {arm: results[arm]["prediction"] for arm in ARMS}
    scored = {arm: scores[arm]["scene_exact"] for arm in ARMS}
    fates = {arm: fate(statuses[arm], predictions[arm], mapping, scope=scope, scene_exact=scored[arm])
             for arm in ARMS}
    if key == "fresh":
        require(all(evaluation["rows"][arm][index]["failure_stage"]["fate"] == fates[arm]
                    and evaluation["rows"][arm][index]["failure_stage"]["mapping_scope"] == scope for arm in ARMS),
                f"Locked fresh fate does not replay: {sid}")
    row = {"batch": key, "opaque_id": sid, "design_n": scene["n"], "baseline_km": scene["baseline_km"],
           "actual_n": len(batch.ids_a) if batch else None, "input_hash": batch.input_hash if batch else None,
           "mapping_scope": scope, "admission_reasons": decision["reasons"], "scene_exact": scored,
           "saved_fate": fates}
    if scope != "full_common_set":
        return row, None
    require(all(status == "candidate" for status in statuses.values())
            and all(prediction["input_hash"] == batch.input_hash for prediction in predictions.values()),
            f"Full-common mapping lacks completed C/U predictions: {key}/{sid}")
    c_beam, u_beam = (predictions[arm]["diagnostics"]["ranked_beam"] for arm in ARMS)
    require(len(c_beam) == WIDTHS[0] and _same_ordered_costs(c_beam, u_beam, "rank_J"),
            f"C/U original shortlist differs: {key}/{sid}")
    return row, (batch, mapping, c_beam, tuple(u["prediction"]["diagnostics"]["candidates"][0]["mapping_columns"]))


def _measure(row, ranking_input):
    batch, reference, beam, u_winner = ranking_input
    ranked = sorted(rank._rankings(batch, "norm_r2", time.monotonic() + 30.))
    require(len(ranked) == math.factorial(row["actual_n"]), "Full permutation enumeration did not finish")
    positions = {mapping: i for i, (_, mapping) in enumerate(ranked, 1)}
    require(len(positions) == len(ranked) and _same_ordered_costs(
        beam, [{"mapping_columns": list(mapping), "rank_J": cost} for cost, mapping in ranked[:WIDTHS[0]]],
        "rank_J"), f"Frozen top-32 does not replay: {row['batch']}/{row['opaque_id']}")
    position = positions[reference]
    require(all(f["shortlist_position"] == (position if position <= WIDTHS[0] else None)
                for f in row["saved_fate"].values()), "Full rank and saved shortlist fate disagree")
    cutoff = ranked[WIDTHS[0] - 1][0]
    cost = ranked[position - 1][0]
    return {"permutations_ranked": len(ranked), "true_mapping_columns": list(reference),
            "true_mapping_rank": position, "true_mapping_proxy_J": cost, "rank_32_proxy_J": cutoff,
            "true_minus_cutoff_proxy_J": cost - cutoff, "true_to_cutoff_proxy_ratio": cost / cutoff if cutoff else None,
            "u_winner_proxy_rank": positions[u_winner], "u_winner_proxy_J": ranked[positions[u_winner] - 1][0],
            "u_winner_wrong_edges_against_true": sum(a != b for a, b in zip(reference, u_winner)),
            "closest_top32_wrong_edges_against_true": min(
                sum(a != b for a, b in zip(reference, mapping)) for _, mapping in ranked[:WIDTHS[0]]),
            "frozen_top32_replayed": True}


def _summary(rows):
    measured = [row for row in rows if "rank" in row]
    outside = [row for row in measured if row["rank"]["true_mapping_rank"] > WIDTHS[0]]
    return {"families": len(rows), "full_common_ranked": len(measured),
            "permutations_ranked": sum(row["rank"]["permutations_ranked"] for row in measured),
            "scopes": dict(Counter(row["mapping_scope"] for row in rows)),
            "saved_scene_exact": {arm: sum(row["scene_exact"][arm] for row in rows) for arm in ARMS},
            "true_in_top_k": {str(k): sum(row["rank"]["true_mapping_rank"] <= k for row in measured) for k in WIDTHS},
            "outside_top32": [{"batch": row["batch"], "opaque_id": row["opaque_id"],
                               "true_rank": row["rank"]["true_mapping_rank"]} for row in outside]}


def _check_runtime():
    require(os.environ.get("STY", "").partition(".")[2] == SCREEN and sys.executable == PYTHON,
            "Use the named screen and existing shuangxing environment")
    require(resource.getrlimit(resource.RLIMIT_AS) == (MEMORY, MEMORY), "Use the 2-GiB address-space limit")
    pools = threadpool_info()
    require(pools and all(pool["num_threads"] == 1 for pool in pools), "Limit native thread pools to one thread")


def audit(verify):
    _check_runtime()
    OUT.mkdir(mode=0o700, exist_ok=True)
    with (OUT / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        opened = {key: _open_batch(key) for key in BATCHES}
        registration = {"kind": OUT.name, "scope": "post_lock_used_synthetic_development_rank_coverage_only",
                        "inputs": {key: binding for key, (_, binding) in opened.items()},
                        "diagnostic_source_sha256": digest(Path(__file__).resolve()), "widths": list(WIDTHS),
                        "rank_deadline_per_case_s": 30., "memory_bytes": MEMORY, "native_threads": 1,
                        "python": sys.version.split()[0], "screen": SCREEN}
        reg_path, analysis_path = OUT / "registration.json", OUT / "analysis.json"
        if verify:
            require(load(reg_path) == registration, "Diagnostic registration or inputs changed")
        else:
            _save_atomic(reg_path, registration)
        reg_sha = digest(reg_path)
        rows, hashes = [], {}
        for key, (source, binding) in opened.items():
            for i, sid in enumerate(binding["roster"]):
                row, ranking_input = _scene_input(key, i, source)
                path = OUT / "cases" / key / f"{sid}.json"
                saved = load(path) if path.is_file() else None
                row = {**row, "registration_sha256": reg_sha}
                if verify or saved is None:
                    if ranking_input is not None:
                        row["rank"] = _measure(row, ranking_input)
                    if verify:
                        require(row == saved, f"Independent ranking replay differs: {key}/{sid}")
                    else:
                        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                        _save_atomic(path, row)
                else:
                    require({k: v for k, v in saved.items() if k != "rank"} == row
                            and (("rank" in saved) == (ranking_input is not None)),
                            f"Existing checkpoint binding differs: {key}/{sid}")
                    row = saved
                rows.append(row)
                hashes[f"{key}/{sid}"] = digest(path)
                if not verify:
                    print(f"CASE {key}/{sid} {row['mapping_scope']} rank="
                          f"{row.get('rank', {}).get('true_mapping_rank')}", flush=True)
        grouped = {key: [row for row in rows if row["batch"] == key] for key in BATCHES}
        analysis = {"registration_sha256": reg_sha, "scope": registration["scope"],
                    "summaries": {key: _summary(group) for key, group in {**grouped, "both": rows}.items()},
                    "raw_images_opened": False, "truth_archives_opened": False, "formal_assets_accessed": False,
                    "solver_fits_recomputed": False, "predictions_recomputed": False, "cases": rows}
        if verify:
            require(load(analysis_path) == analysis, "Rank diagnostics aggregate differs on replay")
            _save_atomic(OUT / "verification.json", {
                "registration_sha256": reg_sha, "analysis_sha256": digest(analysis_path),
                "case_sha256": hashes, "replayed_rankings": analysis["summaries"]["both"]["full_common_ranked"],
                "all_frozen_top32_replayed": True})
        else:
            _save_atomic(analysis_path, analysis)
        print(f"CU_SHORTLIST_RANK_{'VERIFIED' if verify else 'COMPLETE'} "
              f"families={len(rows)} ranked={analysis['summaries']['both']['full_common_ranked']} "
              f"sha256={digest(analysis_path)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "verify"))
    with threadpool_limits(limits=1):
        audit(parser.parse_args().mode == "verify")
