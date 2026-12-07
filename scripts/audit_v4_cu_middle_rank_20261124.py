"""Preregister, freeze, and replay a middle-observation shortlist on used dev."""

import argparse
from base64 import b64encode
import fcntl
from hashlib import sha256
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

import audit_v4_cu_epoch_balance_20261124 as previous
import audit_v4_cu_middle_public_preflight_20261124 as preflight
from dualstar.baselines import g0_v4_middle_rank as middle
from dualstar.io.v4_candidate import canonical_json
from v4_candidate_artifacts import check_hashes, digest, require
from v4_fresh_dev_arms import middle_document

ROOT = previous.ROOT
OUT = ROOT / "runs/20261124_v4_cu_middle_rank_v1"
SCREEN = "shuangxing_v4_cu_middle_rank_20261124"
PUBLIC = {"preflight.json": "23c26d1af7bba953ddc2b1b8a7c0c77b11dd093be9cb86580af9da0ecdb3f11f",
          "verification.json": "ff27d8ac8db3c92538ba3c0bf9b4a2c3bff859fc489e37033eea447feacf8712"}
REFERENCES = {"analysis.json": "a8cc006dbc84fc50faaec8cd286d9e37c32154fed4929b4f8819c3e0793a83dd",
              "verification.json": "11a29323e64ac157242974a52a8b71b0f721a3f70cebe2193ad9b51606b005d3"}
WIDTH = middle.WIDTH
ORIGINAL, HANDOFF = previous.ORIGINAL, previous.HANDOFF
locked, load, save = previous.locked, previous.load, previous._save_atomic


def _configure():
    parent = locked(previous.OUT / "registration.json", preflight.PARENT_SHA)
    require(parent == previous._registration(), "Parent experiment registration differs")
    public = locked(preflight.OUT / "preflight.json", PUBLIC["preflight.json"])
    audit = locked(preflight.OUT / "verification.json", PUBLIC["verification.json"])
    require(audit == {"exact_replay": True, "preflight_sha256": PUBLIC["preflight.json"], "replayed_rows": 68},
            "Midpoint source preflight not reverified")
    check_hashes(ROOT, public["source_sha256"])
    paths = [Path(__file__).resolve(), Path(middle.__file__).resolve(),
             ROOT / "scripts/run_v4_cu_middle_rank_screen_20261124.sh"]
    reg = {"scope": "coverage_only_reused_synthetic_dev", "parent_binding_sha256": preflight.PARENT_SHA,
           "preflight_sha256": PUBLIC, "score_only_reference_sha256": REFERENCES,
           "source_sha256": {p.relative_to(ROOT).as_posix(): digest(p) for p in paths},
           "fit_proxy_on_seconds": [44, 76], "extra_residual_seconds": 60,
           "protected_original_prefix": middle.PROTECTED, "width": WIDTH,
           "score_on_remainder": ["J44+J76+J60", "J44+J76", "lexicographic_B_permutation"],
           "weight_on_J60": 1., "fallback_if_no_middle": "original_top32_no_interpolation",
           "score_gate": parent["score_gate"], "screen": SCREEN,
           "rank_budget_per_admitted_scene_s": previous.BUDGET_S,
           "address_space_bytes": previous.original.MEMORY, "native_threads": 1,
           "formal_assets_accessed": False, "new_dev_parents": 0, "association_solver_runs": 0}
    return reg, parent, public


def _document(parent, group, key, sid, batch):
    bind = parent["original_public_bindings"][key]
    run = ROOT / "runs" / bind["run_id"]
    public = ROOT / "data/v4_fresh_dev" / bind["data_id"] / "payload/anonymous_stage"
    job = locked(ROOT / "reports" / f"{run.name}_registration.json", bind["registration_sha256"])
    manifest = locked(run / "public_manifest.json", bind["public_manifest_sha256"])
    pred = locked(run / "predictions_frozen.json", bind["prediction_lock_sha256"])
    rel = f"{sid}/algorithm_input/camera.json"
    check_hashes(public, {rel: manifest["files"][rel]})
    if group == ORIGINAL:
        path = run / "C" / sid / "payload/result.json"
        data = locked(path, pred["scene_artifacts"]["C"][sid]["payload/result.json"])["tracking"]
    else:
        parent_track = locked(previous.handoff.full.OUT / "predictions_frozen.json", parent["full_window_public_lock_sha256"])
        case = previous.handoff._case((run, public, job, None, pred, manifest), key, sid, parent_track)
        require(case["batch"].input_hash == batch.input_hash, "Changed midpoint handoff source")
        data = case["tracking"]
    return middle_document(batch, data, previous._camera(public / rel))[0]


def _measure(batch, document, ref, stop):
    old, new = middle.rank_orders(batch, document, deadline=stop)
    n = len(batch.ids_a)
    size = math.factorial(n)
    diag = ref["diagnostics"]
    require(len(old) == len(new) == size and ref["input_hash"] == batch.input_hash
            and not diag["timed_out"] and diag["mappings_completed"] == WIDTH
            and previous._same_ordered_costs(diag["ranked_beam"], [{"mapping_columns": list(p), "rank_J": j}
                for j, p, _ in old[:WIDTH]], "rank_J"), "Original endpoint shortlist did not replay")
    old_index, new_index = ({p: i for i, (_, p, _) in enumerate(order, 1)} for order in (old, new))
    require(len(old_index) == size and new_index.keys() == old_index.keys(), "Malformed rank enumeration")
    table = np.asarray([(old_index[p], new_index[p]) for p in sorted(old_index)], dtype=previous.DTYPE)
    result = {"permutations_ranked": size, "original_top32_replayed": True,
              "rank_pairs_lex_u16_b64": b64encode(table.tobytes()).decode("ascii"),
              "variant_shortlist": [{"columns": list(p), "original_rank": old_index[p], "J_ends": j, "J_60": j60}
                                    for j, p, j60 in new[:WIDTH]]}
    middle.rank.v1._check(stop)
    return result


def _rank(parent, public, reg_sha, verify):
    hashes, admissions = {}, 0
    for group, key, sid, batch, ref in previous._public_inputs(parent):
        start = time.monotonic()
        name = f"{group}/{key}/{sid}"
        path = OUT / "cases" / f"{name}.json"
        pre = public["rows"][name]
        input_hash = batch.input_hash if batch else None
        require(pre["k2_input_sha256"] == input_hash, f"Preflight input drift: {name}")
        header = {"case": name, "registration_sha256": reg_sha, "k2_input_sha256": input_hash,
                  "middle_sha256": pre["k3_middle_document_sha256"], "admitted": batch is not None}
        if not verify and path.is_file():
            require({k: v for k, v in load(path).items() if k != "rank"} == header, f"Checkpoint drift: {name}")
            state = "checkpoint"
        else:
            doc = _document(parent, group, key, sid, batch) if batch else None
            require(header["middle_sha256"] == (sha256(canonical_json(doc)).hexdigest() if doc else None),
                    f"Midpoint source drift: {name}")
            payload = {**header, "rank": _measure(batch, doc, ref, start + previous.BUDGET_S) if batch else None}
            if verify:
                require(load(path) == payload, f"Ranking replay differs: {name}")
            else:
                path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                save(path, payload)
            state = "ranked" if batch else "refused"
        hashes[name] = digest(path)
        admissions += batch is not None
        print(f"MIDDLE_RANK_CASE phase={'verify_rank' if verify else 'rank'} case={name} state={state} "
              f"wall_s={time.monotonic() - start:.6f}", flush=True)
    require(set(hashes) == set(public["rows"]) and len(hashes) == 68 and admissions == 57, "Incomplete midpoint roster")
    lock = OUT / "predictions_frozen.json"
    frozen = {"registration_sha256": reg_sha, "case_sha256": hashes,
              "ranked": admissions, "refused": 68 - admissions, "execution_failures": 0,
              "correct_mapping_reference_opened": False, "private_truth_read": False}
    if verify:
        require(load(lock) == frozen, "Midpoint frozen lists differ from replay")
        save(OUT / "rank_verification.json", {"predictions_frozen_sha256": digest(lock), "exact_replay": True, "cases": 68})
    else:
        save(lock, frozen)
    print(f"MIDDLE_RANK_{'VERIFY_RANK' if verify else 'RANK'} frozen_sha256={digest(lock)}", flush=True)


def _score(reg, reg_sha, verify):
    pred = OUT / "predictions_frozen.json"
    frozen = load(pred)
    lock_sha = digest(pred)
    require(frozen["registration_sha256"] == reg_sha and frozen["ranked"] == 57 and frozen["refused"] == 11
            and frozen["execution_failures"] == 0 and len(frozen["case_sha256"]) == 68
            and load(OUT / "rank_verification.json") == {"predictions_frozen_sha256": lock_sha, "exact_replay": True, "cases": 68},
            "Incomplete prediction lock or rank replay")
    records = {name: locked(OUT / "cases" / f"{name}.json", sha) for name, sha in frozen["case_sha256"].items()}
    check_hashes(previous.OUT, REFERENCES)
    last = load(previous.OUT / "analysis.json")
    rows = []
    for prior in last["rows"]:
        group, key, sid = prior["group"], prior["batch"], prior["opaque_id"]
        current = records[f"{group}/{key}/{sid}"]["rank"]
        mapping = prior["correct_columns"]
        old, new = previous._positions(current, tuple(mapping)) if mapping is not None else (None, None)
        require(old == prior["original_rank"], f"Original correct rank changed: {sid}")
        hit = new is not None and new <= WIDTH
        if hit:
            require(current["variant_shortlist"][new - 1]["columns"] == mapping, "Shortlist does not match rank table")
        rows.append({**prior, "variant_rank": new, "new_covered": hit,
                     "promoted_from_outside_old_top32": sum(row["original_rank"] > WIDTH for row in current["variant_shortlist"]) if current else 0})
    require(len(rows) == 68, "Incomplete score roster")
    groups = {g: previous._coverage([r for r in rows if r["group"] == g]) for g in (ORIGINAL, HANDOFF)}
    batches = {k: previous._coverage([r for r in rows if r["group"] == ORIGINAL and r["batch"] == k]) for k in ("pilot", "fresh")}
    require([(batches[k]["evaluable"], batches[k]["old_covered"]) for k in ("pilot", "fresh")] == [(25, 22), (27, 21)]
            and (groups[HANDOFF]["evaluable"], groups[HANDOFF]["old_covered"]) == (4, 3), "Coverage baseline changed")
    limits = reg["score_gate"]
    reasons = ["insufficient_original_total_gain"] if groups[ORIGINAL]["net"] < limits["minimum_original_total_gain"] else []
    reasons += [f"original_{k}_coverage_decreased" for k, row in batches.items() if row["net"] < limits["minimum_original_gain_in_each_batch"]]
    for group, limit in ((ORIGINAL, "maximum_original_U_exact_mapping_losses"), (HANDOFF, "maximum_handoff_U_exact_mapping_losses")):
        if len(groups[group]["original_U_exact_lost"]) > limits[limit]:
            reasons.append(f"{group}_original_U_exact_mapping_removed")
    path = OUT / "analysis.json"
    result = {"registration_sha256": reg_sha, "rank_lock_sha256": lock_sha, "groups": groups, "original_batches": batches,
              "rows": rows, "gate_passed": not reasons, "stop_reasons": reasons, "coverage_only": True,
              "private_truth_read": False, "formal_assets_accessed": False, "raw_images_opened": False,
              "association_solver_runs": 0, "rank_resource_failures": frozen["execution_failures"]}
    if verify:
        require(load(path) == result, "Midpoint coverage scoring replay differs")
        save(OUT / "verification.json", {"analysis_sha256": digest(path), "predictions_frozen_sha256": lock_sha,
             "rank_verification_sha256": digest(OUT / "rank_verification.json"), "exact_replay": True})
    else:
        save(path, result)
    print(f"MIDDLE_RANK_{'VERIFY_SCORE' if verify else 'SCORE'} gate={result['gate_passed']} sha256={digest(path)}", flush=True)
    print({"groups": groups, "original_batches": batches, "stop_reasons": reasons}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "rank", "verify_rank", "score", "verify_score"))
    mode = parser.parse_args().mode
    require(sys.executable == previous.original.PYTHON, "Use the existing shuangxing environment")
    if mode != "prepare":
        from resource import getrlimit, RLIMIT_AS
        from threadpoolctl import threadpool_info
        pools = threadpool_info()
        require(os.environ.get("STY", "").partition(".")[2] == SCREEN and pools
                and all(p["num_threads"] == 1 for p in pools) and getrlimit(RLIMIT_AS) == (previous.original.MEMORY,) * 2,
                "Use the dedicated screen, 2 GiB cap, and one native thread")
    check_hashes(ROOT, previous.FORMAL_RECEIPT)
    OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (OUT / ".audit.lock").open("a") as audit:
        fcntl.flock(audit, fcntl.LOCK_EX | fcntl.LOCK_NB)
        reg, parent, public = _configure()
        path = OUT / "registration.json"
        if mode == "prepare":
            save(path, reg)
            print(f"MIDDLE_RANK_PREPARE sha256={digest(path)}", flush=True)
        else:
            require(load(path) == reg, "Middle sorting registration changed")
            if mode in ("rank", "verify_rank"):
                _rank(parent, public, digest(path), mode == "verify_rank")
            else:
                _score(reg, digest(path), mode == "verify_score")
        check_hashes(ROOT, reg["source_sha256"])
        check_hashes(ROOT, previous.FORMAL_RECEIPT)


if __name__ == "__main__":
    os.umask(0o077)
    main()
