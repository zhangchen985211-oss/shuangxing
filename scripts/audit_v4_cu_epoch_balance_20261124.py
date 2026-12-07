"""Freeze a 16+16 two-epoch coverage probe before scoring used synthetic dev."""

import argparse
from base64 import b64decode, b64encode
from collections import Counter
import fcntl
import math
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
from threadpoolctl import threadpool_info

import audit_v4_cu_f0_doublefit_full_u_20261124 as handoff
import audit_v4_cu_shortlist_rank_coverage_20261124 as original
from dualstar.baselines import g0_v4_epoch_balance as balance
from dualstar.io.v4_reader import _camera
from run_v4_cl_uniform_refit_20261124 import _save_atomic, _same_ordered_costs
from v4_1_full_dev_worker import admitted
from v4_candidate_artifacts import check_hashes, digest, load, require

ROOT = original.ROOT
OUT = ROOT / "runs/20261124_v4_cu_epoch_balance_v1"
SCREEN = "shuangxing_v4_cu_epoch_balance_20261124"
BUDGET_S = 30.
WIDTH = balance.WIDTH
NORM_REF = {
    "registration.json": "7b46d650f56c7f76e93999e18b399d4d4fe70f7182c404448902b3686329a080",
    "analysis.json": "9e780dffa6a2ee276fb26a9e5d9975160bc426b4a35ec2d9fa3a5591617eee6f",
    "verification.json": "30512d9ed4b67489b09f7d4633f5ec404c10307fc95f384f35e0b8ebecbfc073",
}
HANDOFF_REF = {
    "registration.json": "08cd89cbd0c3af7be8c646fa41eafb134df4d6bfe25c6ad292ad78a9f3c59f1c",
    "predictions_frozen.json": "12c921702c07ac9e2605265447f113ba4f5a424707ccf5421407189554f0ab5a",
    "analysis.json": "a798f1220300f8273927f3982bb5eb386556ba32a81af13a93f608bedd70dc7d",
    "scoring_lock.json": "bbafeaa5e5d2e84222db6644c9aa8b81fb4366c2665486c369a3b39a12111f9a",
    "verification.json": "086ccd9230a4de138986f7ef70e67a3baaee81f7b884c0b47f9a1c7788935caa",
}
FORMAL_RECEIPT = {"reports/20261120_v4_1_check_test_v1_test_receipt.json":
                  "0d6db5039abc42c391187534cc38ab91ff9c07646dfb6a07d45dcccd33b7e34f"}
LABEL_CASE = "pilot/S7063"
ORIGINAL = "original_F0"
HANDOFF = "full_window_handoff"
DTYPE = "<u2"
locked = original._locked_json


def _registration():
    baseline = locked(original.OUT / "registration.json", NORM_REF["registration.json"])
    added = locked(handoff.OUT / "registration.json", HANDOFF_REF["registration.json"])
    sources = (*handoff.APP, *(str(Path(p).resolve().relative_to(ROOT)) for p in (balance.__file__, __file__)),
               "scripts/audit_v4_cu_shortlist_rank_coverage_20261124.py",
               "scripts/audit_v4_cu_f0_doublefit_full_u_20261124.py",
               "scripts/audit_v4_cu_f0_endpoint_competition_20261124.py",
               "scripts/audit_v4_fresh_dev_arms_20261123.py",
               "scripts/run_v4_cl_uniform_refit_20261124.py",
               "scripts/run_v4_cu_epoch_balance_screen_20261124.sh",
               "dualstar_assoc/dualstar/evaluation/v4_candidate_metrics.py")
    return {
        "scope": "coverage_on_reused_synthetic_development_only",
        "original_public_bindings": baseline["inputs"], "handoff_rosters": added["cases"],
        "norm_rank_receipts": NORM_REF, "handoff_u_receipts": HANDOFF_REF,
        "full_window_public_lock_sha256": handoff.PIN["predictions_frozen.json"],
        "formal_aggregate_metadata_only": FORMAL_RECEIPT,
        "source_sha256": {p: digest(ROOT / p) for p in sorted(set(sources))},
        "rule": {"score": "max_of_two_per_epoch_means_of_squared_whitened_norm_r2_residuals",
                 "protected_norm_r2_prefix": balance.PROTECTED,
                 "remainder_ties": ["norm_r2_J", "lexicographic_B_permutation"],
                 "width": WIDTH, "enumerate_all": True, "geometry_fits_per_permutation": 1,
                 "optimized_pose_refits": 0, "fixed_exposures_seconds": [44, 76]},
        "score_gate": {"minimum_original_total_gain": 1, "minimum_original_gain_in_each_batch": 0,
                       "maximum_original_U_exact_mapping_losses": 0,
                       "maximum_handoff_U_exact_mapping_losses": 0,
                       "maximum_rank_resource_or_worker_failures": 0,
                       "include_handoff_in_original_denominators_or_net_gain": False},
        "truth_contact_only_after_freeze": LABEL_CASE,
        "screen": SCREEN, "rank_budget_per_admitted_scene_s": BUDGET_S,
        "memory_bytes": original.MEMORY, "native_threads": 1, "python": sys.version.split()[0],
        "formal_assets_accessed": False, "new_dev_parents": 0,
    }


def _public_inputs(reg):
    """No evaluation JSON, stored correct columns, private labels, or images read here."""
    full_lock = locked(handoff.full.OUT / "predictions_frozen.json", reg["full_window_public_lock_sha256"])
    u_reg_sha = HANDOFF_REF["registration.json"]
    u_lock = locked(handoff.OUT / "predictions_frozen.json", HANDOFF_REF["predictions_frozen.json"])
    require(u_lock["registration_sha256"] == u_reg_sha and u_lock["truth_read"] is False,
            "Handoff solver lock differs")
    for key, binding in reg["original_public_bindings"].items():
        run = ROOT / "runs" / binding["run_id"]
        public = ROOT / "data/v4_fresh_dev" / binding["data_id"] / "payload/anonymous_stage"
        job = locked(ROOT / "reports" / f"{run.name}_registration.json", binding["registration_sha256"])
        pred = locked(run / "predictions_frozen.json", binding["prediction_lock_sha256"])
        public_lock = locked(run / "public_frozen.json", pred["public_frozen_sha256"])
        manifest = locked(run / "public_manifest.json", binding["public_manifest_sha256"])
        require(manifest["roster"] == pred["roster"] == job["roster"] == binding["roster"]
                and manifest["role"] == "fresh_dev_only" and job["batch_id"] == binding["data_id"]
                and manifest["release_authorized"] is False and job["release_authorized"] is False
                and public_lock["manifest_sha256"] == binding["public_manifest_sha256"]
                and public_lock["registration_sha256"] == pred["registration_sha256"] == binding["registration_sha256"]
                and job["jobs"]["C"]["solver"] == original.rank.configuration("norm_r2", 1),
                f"Public binding differs: {key}")
        for sid in binding["roster"]:
            hashes = pred["scene_artifacts"]["C"][sid]
            folder = run / "C" / sid
            term = locked(folder / "terminal.json", hashes["terminal.json"])
            data = locked(folder / "payload/result.json", hashes["payload/result.json"])
            rel = f"{sid}/algorithm_input/camera.json"
            camera_path = public / rel
            check_hashes(public, {rel: manifest["files"][rel]})
            batch, decision = admitted(data["tracking"], _camera(camera_path), job["jobs"]["C"])
            require(data["opaque_id"] == term["opaque_id"] == sid and data["arm"] == term["arm"] == "C"
                    and data["admission"] == decision and term["status"] == ("candidate" if batch else "refused")
                    and (batch is not None or data["prediction"] is None), f"Original input differs: {key}/{sid}")
            yield ORIGINAL, key, sid, batch, data["prediction"]
        for sid in reg["handoff_rosters"][key]:
            case = handoff._case((run, public, job, None, pred, manifest), key, sid, full_lock)
            ref = locked(handoff.OUT / "cases" / key / sid / "prediction.json", u_lock["solver_receipt_sha256"][f"{key}/{sid}"])
            require(ref["registration_sha256"] == u_reg_sha and ref["terminal"] == "candidate"
                    and ref["frontend_checkpoint_sha256"] == case["frontend_checkpoint_sha256"]
                    and ref["output"]["admission"] == case["decision"] and ref["input_hash"] == case["batch"].input_hash,
                    f"Full-window U handoff differs: {key}/{sid}")
            yield HANDOFF, key, sid, case["batch"], ref["output"]["prediction"]


def _lex_index(mapping):
    remaining = list(range(len(mapping)))
    result = 0
    for value in mapping:
        digit = remaining.index(value)
        result = result * len(remaining) + digit
        remaining.pop(digit)
    return result


def _compute(batch, ref, stop):
    baseline, variant = balance.rank_orders(batch, deadline=stop)
    n = len(batch.ids_a)
    size = math.factorial(n)
    require(len(baseline) == len(variant) == size and batch.input_hash == ref["input_hash"], "Rank/input incomplete")
    diag = ref["diagnostics"]
    require(not diag["timed_out"] and diag["mappings_completed"] == WIDTH
            and _same_ordered_costs(diag["ranked_beam"], [{"mapping_columns": list(p), "rank_J": j}
                for j, p, _, _ in baseline[:WIDTH]], "rank_J"), "Original norm_r2 top 32 did not replay")
    original_positions = {row[1]: i for i, row in enumerate(baseline, 1)}
    variant_positions = {row[1]: i for i, row in enumerate(variant, 1)}
    require(len(original_positions) == size and variant_positions.keys() == original_positions.keys(),
            "Invalid permutation order")
    # Compact public lookup table; each 1-based rank pair is indexed by the permutation's lexicographic position.
    encoded = np.asarray([(original_positions[p], variant_positions[p]) for p in sorted(original_positions)], dtype=DTYPE)
    payload = {"permutations_ranked": size, "original_top32_replayed": True,
               "variant_shortlist": [{"columns": list(p), "original_rank": original_positions[p], "J": j,
                   "epoch_mean_J": [early, late]} for j, p, early, late in variant[:WIDTH]],
               "rank_pairs_lex_u16_b64": b64encode(encoded.tobytes()).decode("ascii")}
    balance.base._check(stop)
    return payload


def _predict(reg, mode):
    hashes, counts = {}, Counter()
    reg_sha = digest(OUT / "registration.json")
    for group, key, sid, batch, ref in _public_inputs(reg):
        name = f"{group}/{key}/{sid}"
        path = OUT / "cases" / f"{name}.json"
        header = {"registration_sha256": reg_sha, "case": name, "admitted": batch is not None,
                  "input_hash": batch.input_hash if batch else None, "actual_n": len(batch.ids_a) if batch else None}
        start = time.monotonic()
        if mode == "rank" and path.is_file():
            require({k: v for k, v in load(path).items() if k != "rank"} == header, f"Checkpoint differs: {name}")
            disposition = "checkpoint"
        else:
            ranked = _compute(batch, ref, start + BUDGET_S) if batch else None
            record = {**header, "rank": ranked}
            if mode == "verify_rank":
                require(load(path) == record, f"Rank replay differs: {name}")
            else:
                path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                _save_atomic(path, record)
            disposition = "computed" if batch else "refused"
        hashes[name] = digest(path)
        counts[(group, key, batch is not None)] += 1
        print(f"EPOCH_BALANCE_CASE phase={mode} case={name} n={header['actual_n']} state={disposition} "
              f"wall_s={time.monotonic() - start:.6f}", flush=True)
    require(len(hashes) == 68 and counts == {(ORIGINAL, "pilot", True): 26, (ORIGINAL, "pilot", False): 6,
            (ORIGINAL, "fresh", True): 27, (ORIGINAL, "fresh", False): 5,
            (HANDOFF, "pilot", True): 3, (HANDOFF, "fresh", True): 1}, "Public coverage roster differs")
    frozen = OUT / "predictions_frozen.json"
    document = {"registration_sha256": reg_sha, "case_sha256": hashes, "admitted_ranked": 57,
                "refused": 11, "worker_failures": 0, "truth_references_opened_in_rank_phase": False}
    if mode == "rank":
        _save_atomic(frozen, document)
    else:
        require(load(frozen) == document, "Frozen candidate lists differ on replay")
        _save_atomic(OUT / "rank_verification.json", {"predictions_frozen_sha256": digest(frozen),
                     "ranked_replayed": 57, "refusals_replayed": 11, "exact_replay": True})
    print(f"EPOCH_BALANCE_{mode.upper()} admitted=57 refusals=11 peak_RSS_KiB={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss} "
          f"frozen_sha256={digest(frozen)}", flush=True)


def _outside_mapping(reg, prediction, verified, gate, mode):
    """The other 55 full mappings are derivable from preexisting scored receipts."""
    key, sid = LABEL_CASE.split("/")
    sources, selected, allowed, _, full_lock = handoff._inputs()
    require(sid in selected[key], "Outside challenge is not an eligible handoff")
    case = handoff._case(sources[key], key, sid, full_lock)
    contacts_dir = OUT / "label_access" / mode
    contacts_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    truth, contacts = {}, {}
    from dualstar.evaluation import v4_candidate_metrics as metrics
    for side in ("A", "B"):
        rel = f"private_truth/{sid}/{side}_truth.npz"
        name = f"{key}_{sid}_{side}_full_u.json"
        previous = locked(handoff.OUT / "label_access/run" / name, verified["label_contact_sha256"][name])
        require(rel in allowed[key] and (previous["batch"], previous["opaque_id"], previous["camera"]) == (key, sid, side),
                "Label path is outside the used handoff policy")
        archive = ROOT / "data/v4_fresh_dev" / reg["original_public_bindings"][key]["data_id"] / "payload" / rel
        check_hashes(OUT, gate)
        contact = handoff.competition._receipt(contacts_dir, f"{key}_{sid}_{side}",
            {"batch": key, "opaque_id": sid, "camera": side, "truth_sha256": previous["truth_sha256"], "gate_sha256": gate})
        require(digest(archive) == previous["truth_sha256"], "Prior used development label changed")
        with np.load(archive, allow_pickle=False) as data:
            truth[side] = metrics.truth_camera({field: data[field] for field in metrics.FIELDS})
        require(digest(archive) == previous["truth_sha256"], "Used development label changed during read")
        contacts[f"{key}_{sid}_{side}.json"] = contact
    tracking = case["tracking"]
    [window] = tracking["windows"]
    [variant] = tracking["variants"]
    batch = case["batch"]
    score = metrics.score_scene(frames=tracking["frames"], threshold=5., truth=truth,
        tracks={s: variant["tracking"][s]["tracks"] for s in ("A", "B")}, selected_exposures=window["pairs"],
        admitted=True, prediction=prediction, frozen_ids={"A": batch.ids_a, "B": batch.ids_b})
    mapping, scope = handoff.fate_tools.target_mapping(score, batch)
    require(scope == "full_common_set" and set(contacts) == {p.name for p in contacts_dir.glob("*.json")},
            "Outside-challenge identity or label contact roster differs")
    return mapping, score, contacts


def _positions(rank, mapping):
    size = rank["permutations_ranked"]
    encoded = np.frombuffer(b64decode(rank["rank_pairs_lex_u16_b64"], validate=True), dtype=DTYPE).reshape(-1, 2)
    require(size == math.factorial(len(mapping)) == len(encoded), "Malformed rank pair table")
    return tuple(int(v) for v in encoded[_lex_index(mapping)])


def _coverage(rows):
    result = {"rows": len(rows), "evaluable": sum(x["original_rank"] is not None for x in rows),
              "old_covered": sum(x["old_covered"] for x in rows), "new_covered": sum(x["new_covered"] for x in rows),
              "gained": [x["opaque_id"] for x in rows if not x["old_covered"] and x["new_covered"]],
              "lost": [x["opaque_id"] for x in rows if x["old_covered"] and not x["new_covered"]],
              "original_U_exact": sum(x["old_exact"] for x in rows),
              "original_U_exact_lost": [x["opaque_id"] for x in rows if x["old_exact"] and not x["new_covered"]]}
    result["net"] = result["new_covered"] - result["old_covered"]
    return result


def _score(reg, mode):
    gate = {name: digest(OUT / name) for name in ("registration.json", "predictions_frozen.json")}
    frozen = load(OUT / "predictions_frozen.json")
    require(frozen["registration_sha256"] == gate["registration.json"] and frozen["admitted_ranked"] == 57
            and frozen["refused"] == 11 and frozen["worker_failures"] == 0 and len(frozen["case_sha256"]) == 68,
            "Ranking lock is incomplete")
    receipts = {name: locked(OUT / "cases" / f"{name}.json", sha) for name, sha in frozen["case_sha256"].items()}
    if mode == "verify_score":
        replay = load(OUT / "rank_verification.json")
        require(replay == {"predictions_frozen_sha256": gate["predictions_frozen.json"], "ranked_replayed": 57,
                           "refusals_replayed": 11, "exact_replay": True}, "Ranking replay is not bound")
        scored = load(OUT / "scoring_lock.json")
        require(scored["gate_sha256"] == gate and digest(OUT / "analysis.json") == scored["analysis_sha256"],
                "Stored analysis no longer matches its freeze")
        check_hashes(OUT / "label_access/score", scored["label_contact_sha256"])
    check_hashes(original.OUT, NORM_REF)
    check_hashes(handoff.OUT, HANDOFF_REF)
    orig = load(original.OUT / "analysis.json")
    original_verify = load(original.OUT / "verification.json")
    additions = load(handoff.OUT / "analysis.json")
    u_lock = load(handoff.OUT / "predictions_frozen.json")
    u_verify = load(handoff.OUT / "verification.json")
    u_score = load(handoff.OUT / "scoring_lock.json")
    require(original_verify["analysis_sha256"] == NORM_REF["analysis.json"] and original_verify["replayed_rankings"] == 52
            and u_verify["exact_replay"] and u_verify["analysis_sha256"] == HANDOFF_REF["analysis.json"]
            and u_verify["prediction_lock_sha256"] == HANDOFF_REF["predictions_frozen.json"]
            and u_score["analysis_sha256"] == HANDOFF_REF["analysis.json"], "Missing verified scores")
    rows, contacts = [], {}

    def append(group, key, sid, scope, exact, mapping, expected_rank=None):
        saved = receipts[f"{group}/{key}/{sid}"]
        require(saved["admitted"] == (scope != "not_admitted"), f"Public/score admission differs: {sid}")
        old, new = _positions(saved["rank"], mapping) if mapping is not None else (None, None)
        old_hit, new_hit = old is not None and old <= WIDTH, new is not None and new <= WIDTH
        require((expected_rank is None or old == expected_rank) and (not exact or old_hit), f"Original rank differs: {sid}")
        if new_hit:
            require(saved["rank"]["variant_shortlist"][new - 1]["columns"] == list(mapping), "Rank/variant shortlist differs")
        cut = saved["rank"]["variant_shortlist"] if saved["rank"] else []
        rows.append({"group": group, "batch": key, "opaque_id": sid, "scope": scope, "old_exact": exact,
                     "correct_columns": list(mapping) if mapping is not None else None,
                     "original_rank": old, "variant_rank": new, "old_covered": old_hit, "new_covered": new_hit,
                     "promoted_from_outside_old_top32": sum(x["original_rank"] > WIDTH for x in cut)})

    for row in orig["cases"]:
        key, sid = row["batch"], row["opaque_id"]
        saved = receipts[f"{ORIGINAL}/{key}/{sid}"]
        ranked = row.get("rank")
        require(saved["input_hash"] == row["input_hash"] and saved["actual_n"] == row["actual_n"]
                and ((ranked is not None) == (row["mapping_scope"] == "full_common_set")), f"Original scored input differs: {sid}")
        append(ORIGINAL, key, sid, row["mapping_scope"], row["scene_exact"]["U"],
               tuple(ranked["true_mapping_columns"]) if ranked else None, ranked["true_mapping_rank"] if ranked else None)
    for key, batch in additions["batches"].items():
        for row in batch["rows"]:
            sid = row["opaque_id"]
            name = f"{key}/{sid}"
            prediction = locked(handoff.OUT / "cases" / name / "prediction.json", u_lock["solver_receipt_sha256"][name])["output"]["prediction"]
            require(receipts[f"{HANDOFF}/{name}"]["input_hash"] == prediction["input_hash"] and row["mapping_scope"] == "full_common_set",
                    f"Handoff scored input differs: {name}")
            if row["scene_exact"]:
                mapping = tuple(prediction["diagnostics"]["candidates"][0]["mapping_columns"])
            else:
                require(name == LABEL_CASE and row["fate"]["state"] == "outside_shortlist", "Unexpected handoff reference")
                mapping, score, contacts = _outside_mapping(reg, prediction, u_score, gate, mode)
                require(row["edges"] == {k: score["edges"][k] for k in ("TP", "FP", "FN")}
                        and row["scene_exact"] == score["scene_exact"], "Outside challenge score differs")
            require(handoff.fate_tools.fate(row["terminal"], prediction, mapping, scope=row["mapping_scope"],
                                           scene_exact=row["scene_exact"]) == row["fate"], "Handoff fate differs")
            append(HANDOFF, key, sid, row["mapping_scope"], row["scene_exact"], mapping, row["fate"]["shortlist_position"])
            require(rows[-1]["old_covered"] == (row["fate"]["shortlist_position"] is not None), "Handoff coverage differs")
    require(len(contacts) == 2 and len(rows) == 68 and len({(r["group"], r["batch"], r["opaque_id"]) for r in rows}) == 68,
            "Coverage or contact ledger incomplete")
    groups = {g: _coverage([r for r in rows if r["group"] == g]) for g in (ORIGINAL, HANDOFF)}
    batches = {k: _coverage([r for r in rows if r["group"] == ORIGINAL and r["batch"] == k]) for k in ("pilot", "fresh")}
    require([(batches[k]["evaluable"], batches[k]["old_covered"]) for k in ("pilot", "fresh")] == [(25, 22), (27, 21)]
            and (groups[HANDOFF]["evaluable"], groups[HANDOFF]["old_covered"]) == (4, 3), "Baseline coverage drifted")
    criteria = reg["score_gate"]
    failed = (["insufficient_original_total_gain"] if groups[ORIGINAL]["net"] < criteria["minimum_original_total_gain"] else [])
    failed += [f"original_{key}_coverage_decreased" for key, stats in batches.items()
               if stats["net"] < criteria["minimum_original_gain_in_each_batch"]]
    for group, limit in ((ORIGINAL, "maximum_original_U_exact_mapping_losses"),
                         (HANDOFF, "maximum_handoff_U_exact_mapping_losses")):
        if len(groups[group]["original_U_exact_lost"]) > criteria[limit]:
            failed.append(f"{group}_original_U_exact_mapping_removed")
    if frozen["worker_failures"] > criteria["maximum_rank_resource_or_worker_failures"]:
        failed.append("ranking_worker_failure")
    report = {"registration_sha256": gate["registration.json"], "rank_lock_sha256": gate["predictions_frozen.json"],
              "coverage_only": True, "poses_optimized": 0, "end_to_end_evaluated": False, "raw_images_opened": False,
              "formal_assets_accessed": False, "groups": groups, "original_batches": batches, "rows": rows,
              "rank_resource_failures": frozen["worker_failures"], "scorer_label_npz_count": 2,
              "gate_passed": not failed, "stop_reasons": failed}
    path = OUT / "analysis.json"
    check_hashes(OUT, gate)
    if mode == "score":
        _save_atomic(path, report)
        _save_atomic(OUT / "scoring_lock.json", {"gate_sha256": gate, "analysis_sha256": digest(path),
                                                "label_contact_sha256": contacts})
    else:
        require(load(path) == report, "Coverage analysis did not replay")
        _save_atomic(OUT / "verification.json", {"gate_sha256": gate, "analysis_sha256": digest(path),
            "scoring_lock_sha256": digest(OUT / "scoring_lock.json"), "label_contact_sha256": contacts,
            "rank_verification_sha256": digest(OUT / "rank_verification.json"), "exact_replay": True})
    print(f"EPOCH_BALANCE_{mode.upper()} gate={report['gate_passed']} analysis_sha256={digest(path)}", flush=True)
    print({"groups": groups, "original_batches": batches, "stop_reasons": failed}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "rank", "score", "verify_rank", "verify_score"))
    mode = parser.parse_args().mode
    require(sys.executable == original.PYTHON, "Use the existing shuangxing environment")
    check_hashes(ROOT, FORMAL_RECEIPT)
    if mode != "prepare":
        pools = threadpool_info()
        require(os.environ.get("STY", "").partition(".")[2] == SCREEN and pools
                and all(p["num_threads"] == 1 for p in pools) and resource.getrlimit(resource.RLIMIT_AS) == (original.MEMORY,) * 2,
                "Use the named screen, 2 GiB address-space cap, and one native thread")
    OUT.mkdir(mode=0o700, exist_ok=True)
    with (OUT / ".audit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        reg = _registration()
        reg_path = OUT / "registration.json"
        if mode == "prepare":
            _save_atomic(reg_path, reg)
            print(f"EPOCH_BALANCE_PREPARE sha256={digest(reg_path)}", flush=True)
        else:
            require(load(reg_path) == reg, "Coverage registration changed")
            if mode in ("rank", "verify_rank"):
                _predict(reg, mode)
            else:
                _score(reg, mode)
        check_hashes(ROOT, reg["source_sha256"])
        check_hashes(ROOT, FORMAL_RECEIPT)


if __name__ == "__main__":
    os.umask(0o077)
    main()
