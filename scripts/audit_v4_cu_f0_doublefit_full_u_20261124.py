"""Check U on the four newly admitted used-dev cases, locking predictions first."""

import argparse
from hashlib import sha256
import fcntl
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from tempfile import mkdtemp

import numpy as np

import audit_v4_cu_f0_doublefit_full_tracking_20261124 as full
import audit_v4_cu_f0_endpoint_competition_20261124 as competition
import audit_v4_cu_f0_threshold4_attribution_20261124 as detector
import audit_v4_cu_tracker_handoff_u_20261124 as handoff
import audit_v4_fresh_dev_arms_20261123 as fate_tools
from dualstar.evaluation import v4_candidate_metrics as metrics
from dualstar.io.v4_candidate import admit_candidate, canonical_json
from dualstar.io.v4_reader import _camera
from dualstar.io.v4_tracklets import adapt_result
from run_v4_1_dev_preflight import _command
from run_v4_cl_uniform_refit_20261124 import APP as SOLVER_APP, _save_atomic
from v4_candidate_artifacts import check_hashes, digest, load, require
from v4_f0_worker import namespace_ids


ROOT = full.ROOT
OUT = ROOT / "runs/20261124_v4_cu_f0_doublefit_full_u_v1"
SCREEN = "shuangxing_v4_cu_f0_doublefit_full_u_20261124"
WORKER = handoff.WORKER
WALL = handoff.WALL
PIN = {
    "registration.json": "a40475e8993da99557199d37296cfc8381ba66021d958b19d856da29dc5d1981",
    "predictions_frozen.json": "95eaddb36158eebe53f66eace8c2dff22ce819b690755520d4e7f93d00e3912b",
    "scoring_lock.json": "b7bc41ebc2c7b6bb9d13f56744b23846923ec339d08f707185a2560a9f116911",
    "analysis.json": "351ee6abe37249595d93cfe3c596485fc57f16d2f07a10e8c14d7a51d1fad7d3",
    "verification.json": "1fcc7c0a315ec8efdacc65beabec52fbe6e0812966086f6538c25e59c72b3b98",
}
APP = tuple(dict.fromkeys((*SOLVER_APP, WORKER)))
FAILURES = ("worker_error", "wall_timeout", "solver_timeout")


def _inputs():
    check_hashes(full.OUT, PIN)
    registration = load(full.OUT / "registration.json")
    prediction_lock = load(full.OUT / "predictions_frozen.json")
    verification = load(full.OUT / "verification.json")
    analysis = load(full.OUT / "analysis.json")
    require(verification["exact_replay"] and analysis["full_window_gate_passed"],
            "Full-window tracking gate is not verified")
    opened = {key: detector.rank._open_batch(key) for key in detector.rank.BATCHES}
    selected, unchanged_controls = {}, {}
    for batch, (source, _) in opened.items():
        roster = registration["batches"][batch]["roster"]
        records = prediction_lock["admission"][batch]
        selected[batch] = [sid for sid in roster if records[sid]["baseline"]["ids"] is None
                           and records[sid]["doublefit"]["ids"] is not None]
        unchanged_controls[batch] = [sid for sid in roster if records[sid]["baseline"]["ids"] is not None
                                     and records[sid]["baseline"] == records[sid]["doublefit"]]
        require(set(selected[batch]) == set(analysis["batches"][batch]["fully_identity_covered_gains"])
                and len(unchanged_controls[batch]) == 4, "Coverage or controls changed in frozen full-window probe")
        require(all(source[3]["rows"]["U"][source[2]["roster"].index(sid)]["terminal"] == "refused"
                    for sid in selected[batch]), "Handoff roster includes a non-refusal")
        frozen_sources = source[2]["source_sha256"]
        check_hashes(ROOT, {p: frozen_sources[p] for p in APP if p in frozen_sources})
    require({b: len(ids) for b, ids in selected.items()} == {"pilot": 3, "fresh": 1}, "Unexpected U roster")
    allowed = detector.rank._locked_json(detector.OUT / "scoring_registration.json", full.F0_SCORING_SHA)["allowed_truth_paths"]
    sources = {batch: source for batch, (source, _) in opened.items()}
    names = (*APP, Path(__file__).relative_to(ROOT).as_posix(), "scripts/run_v4_cu_f0_doublefit_full_u_screen_20261124.sh",
             "scripts/audit_v4_cu_f0_doublefit_full_tracking_20261124.py",
             "scripts/audit_v4_cu_tracker_handoff_u_20261124.py", "scripts/audit_v4_cu_f0_endpoint_competition_20261124.py",
             "scripts/audit_v4_fresh_dev_arms_20261123.py", "scripts/run_v4_cl_uniform_refit_20261124.py",
             "scripts/run_v4_1_dev_preflight.py", "dualstar_assoc/dualstar/baselines/g0_v4_uniform_refit.py",
             "dualstar_assoc/dualstar/io/v4_candidate.py", "dualstar_assoc/dualstar/io/v4_tracklets.py",
             "dualstar_assoc/dualstar/evaluation/v4_candidate_metrics.py",
             "dualstar_assoc/dualstar/search/assignment.py")
    run_registration = {"scope": "only_public_admission_gains_from_the_verified_full_window_used_dev_probe",
        "full_window_sha256": PIN,
        "source_sha256": {p: digest(ROOT / p) for p in names},
        "cases": {batch: ids for batch, ids in selected.items()},
        "controls_with_identical_admission_and_solver_input_not_rerun": unchanged_controls,
        "input_registrations": {batch: bound for batch, (_, bound) in opened.items()},
        "solver": "original fixed U uniform-refit configuration and 32-mapping candidate width",
        "staged_wall_seconds": WALL, "host_validation_reserve_seconds": 2.,
        "staged_wall_definition": "previous full-window worker+validation plus U worker+validation; not cold end-to-end",
        "expansion_gate": "all_four_exact_and_no_FP_or_resource_failures_in_this_diagnostic",
        "address_space_bytes": handoff.MEMORY, "threads": 1,
        "score_rule": "original selected 44/76 s common-target identity mapping and full-scene exactness",
        "formal_assets_accessed": False, "new_dev_parents": 0, "truth_read_before_prediction_lock": False,
        "release_authorized": False, "screen_name": SCREEN}
    return sources, selected, allowed, run_registration, prediction_lock


def _case(source, batch_name, sid, full_lock):
    _, public, registration, _, _, manifest = source
    full_checkpoint = full.OUT / "worker" / batch_name / sid / "checkpoint.json"
    checkpoint_hash = full_lock["scene_checkpoint_sha256"][f"{batch_name}/{sid}"]
    require(digest(full_checkpoint) == checkpoint_hash, "Full-window scene checkpoint changed")
    checkpoint = load(full_checkpoint)
    require(re.fullmatch(r"attempt-[a-z0-9_]+", checkpoint["attempt"]) and 0 < checkpoint["wall_s"] < WALL - 2.,
            "Invalid full-window checkpoint")
    attempt = full_checkpoint.parent / checkpoint["attempt"]
    check_hashes(attempt, {"payload/result.json": checkpoint["result_sha256"],
                           "worker.log": checkpoint["worker_log_sha256"]})
    tracked = load(attempt / "payload/result.json")["tracking"]
    record = full_lock["admission"][batch_name][sid]["doublefit"]
    index = registration["roster"].index(sid)
    rel = f"{sid}/algorithm_input/camera.json"
    require(digest(public / rel) == manifest["files"][rel], "Public camera input changed")
    camera = _camera(public / rel)
    solver_job = registration["jobs"]["U"]
    source_sha = sha256(canonical_json(tracked)).hexdigest()
    [view] = adapt_result(tracked, camera, solver_job["adapter"], source_sha)
    candidate, decision = admit_candidate(view, scene_id=sid, tracking_sha256=source_sha)
    require(candidate is not None and decision["admitted"] and candidate.input_hash == record["candidate_input_hash"]
            and decision == record["decision"] and record["ids"] == {"A": list(candidate.ids_a), "B": list(candidate.ids_b)},
            "Full-window U candidate differs from lock")
    return {"tracking": tracked, "batch": candidate, "decision": decision, "view": view,
            "tracking_sha": source_sha, "solver": solver_job["solver"],
            "index": index, "frontend_wall_s": checkpoint["wall_s"], "frontend_checkpoint_sha256": checkpoint_hash}


def _solve(case, batch_name, sid, reg_sha, *, run):
    folder = OUT / "cases" / batch_name / sid
    scene_dir, view_path, job_path = folder / "input" / sid, folder / "input" / sid / "raw_view.json", folder / "job.json"
    if run:
        scene_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        _save_atomic(view_path, case["view"])
    require(load(view_path) == case["view"], "Frozen public solver view changed")
    job = {"input_hash": case["batch"].input_hash, "view_sha256": digest(view_path),
           "tracking_sha256": case["tracking_sha"], "solver": case["solver"]}
    if run:
        _save_atomic(job_path, job)
    require(load(job_path) == job, "Frozen U solver job changed")
    job_sha = digest(job_path)
    binding = {"job_sha256": job_sha, "registration_sha256": reg_sha,
               "input_hash": case["batch"].input_hash, "frontend_wall_s": case["frontend_wall_s"],
               "frontend_checkpoint_sha256": case["frontend_checkpoint_sha256"]}
    remaining = WALL - case["frontend_wall_s"]
    path = folder / "prediction.json"
    if path.exists():
        receipt = load(path)
        require(all(receipt[k] == v for k, v in binding.items()),
                "Saved full-window U receipt changed")
        attempt = receipt["attempt"]
        require(re.fullmatch(r"attempt-[a-z0-9_]+", attempt), "Invalid U solver attempt receipt")
        check_hashes(folder / attempt, {"worker.log": receipt["worker_log_sha256"]})
        require(0 < receipt["wall_s"] and receipt["staged_wall_s"] == case["frontend_wall_s"] + receipt["wall_s"],
                "U staged timing receipt mismatch")
        term = receipt["terminal"]
        if receipt["result_sha256"] is not None:
            check_hashes(folder / attempt, {"payload/result.json": receipt["result_sha256"]})
            result = receipt["output"]
            require(load(folder / attempt / "payload/result.json") == result, "U solver output differs from the receipt")
            _check_isolation(result, receipt["host_namespaces"])
            expected = handoff._verified_candidate(result, job_sha, case["batch"], case["decision"], case["solver"])
            require(term == (expected if receipt["wall_s"] < remaining else "wall_timeout"), "U disposition changed")
        else:
            require(receipt["output"] is None and term in ("worker_error", "wall_timeout"), "Missing U result")
        return receipt
    require(run, "Full-window U prediction missing")
    attempt = Path(mkdtemp(prefix="attempt-", dir=folder))
    output = attempt / "payload"
    output.mkdir()
    start, host = time.monotonic(), namespace_ids()
    stop = start + remaining
    command = _command(WORKER, APP, job_path, output, scene=scene_dir)
    with (attempt / "worker.log").open("xb") as stream:
        try:
            completed = subprocess.run([*command, str(stop - 2.)], stdin=subprocess.DEVNULL,
                stdout=stream, stderr=subprocess.STDOUT, timeout=max(.01, stop - time.monotonic()), check=False)
            status = "worker_error" if completed.returncode else "returned"
        except subprocess.TimeoutExpired:
            status = "wall_timeout"
    result = None
    if status == "returned":
        result = load(output / "result.json")
        _check_isolation(result, host)
        status = handoff._verified_candidate(result, job_sha, case["batch"], case["decision"], case["solver"])
    elapsed = time.monotonic() - start
    if elapsed >= remaining:
        status = "wall_timeout"
    receipt = {**binding, "terminal": status, "wall_s": elapsed, "staged_wall_s": case["frontend_wall_s"] + elapsed,
               "host_namespaces": host,
               "attempt": attempt.name, "result_sha256": digest(output / "result.json") if result is not None else None,
               "worker_log_sha256": digest(attempt / "worker.log"),
               "output": result}
    _save_atomic(path, receipt)
    print(f"DOUBLEFIT_FULL_U {batch_name}/{sid} {status} wall_s={elapsed:.2f}", flush=True)
    return receipt


def _check_isolation(result, host):
    iso = result["isolation"]
    worker = iso["namespaces"]
    require(host and set(worker) == set(host) and all(host[k] != worker[k] for k in host)
            and all(iso["unavailable"].values()), "U solver did not meet its public-data isolation contract")


def _truth(source, batch_name, sid, allowed, contacts_dir, gate, previous_contacts):
    registration = source[2]
    data = ROOT / "data/v4_fresh_dev" / registration["batch_id"] / "payload"
    prior_root = full.OUT / "label_access/score"
    truth, contacts = {}, {}
    for side in ("A", "B"):
        rel = f"private_truth/{sid}/{side}_truth.npz"
        require(rel in allowed[batch_name], "U score requested an unregistered label")
        name = f"{batch_name}_{sid}_{side}_truth.json"
        prior = detector.rank._locked_json(prior_root / name, previous_contacts[name])
        require((prior["batch"], prior["opaque_id"], prior["camera"]) == (batch_name, sid, side),
                "Prior used-dev label receipt mismatch")
        truth_path = data / rel
        check_hashes(OUT, gate)
        contact_name = f"{batch_name}_{sid}_{side}_full_u.json"
        contacts[contact_name] = competition._receipt(contacts_dir, f"{batch_name}_{sid}_{side}_full_u",
            {"batch": batch_name, "opaque_id": sid, "camera": side, "truth_sha256": prior["truth_sha256"],
             "gate_sha256": gate})
        require(prior["truth_sha256"] == digest(truth_path), "U score label hash differs from full-window ledger")
        with np.load(truth_path, allow_pickle=False) as archive:
            truth[side] = metrics.truth_camera({k: archive[k] for k in metrics.FIELDS})
        require(digest(truth_path) == prior["truth_sha256"], "U score label changed while reading")
    require(truth["A"].target_ids == truth["B"].target_ids, "Used-dev truth rosters differ")
    return truth, contacts


def _score_case(case, receipt, source, batch_name, sid, allowed, label_dir, gate, prior_contacts):
    truth, contacts = _truth(source, batch_name, sid, allowed, label_dir, gate, prior_contacts)
    tracking = case["tracking"]
    [window] = tracking["windows"]
    [variant] = tracking["variants"]
    pairs = window["pairs"]
    require([(p["frame_a"], p["frame_b"]) for p in pairs] == [(22, 22), (38, 38)], "Wrong U score epochs")
    original_score = source[3]["rows"]["C"][case["index"]]["score"]
    prediction = receipt["output"]["prediction"] if receipt["terminal"] == "candidate" else None
    rescored = metrics.score_scene(frames=tracking["frames"], threshold=5., truth=truth,
        tracks={side: variant["tracking"][side]["tracks"] for side in ("A", "B")}, selected_exposures=pairs,
        admitted=True, prediction=prediction, frozen_ids={"A": case["batch"].ids_a, "B": case["batch"].ids_b})
    mapping, scope = fate_tools.target_mapping(rescored, case["batch"])
    require(scope == "full_common_set", "U handoff lacks stable full-set identity coverage")
    fate = fate_tools.fate(receipt["terminal"], prediction, mapping, scope=scope, scene_exact=rescored["scene_exact"])
    old_u = source[3]["rows"]["U"][case["index"]]
    counts = lambda score: {k: score["edges"][k] for k in ("TP", "FP", "FN")}
    return {"opaque_id": sid, "terminal": receipt["terminal"], "scene_exact": rescored["scene_exact"],
            "edges": counts(rescored),
            "losses": rescored["losses"], "mapping_scope": scope, "fate": fate,
            "prior_C": {"scene_exact": original_score["scene_exact"], "edges": counts(original_score)},
            "prior_U": {"terminal": old_u["terminal"], "scene_exact": old_u["score"]["scene_exact"],
                        "edges": counts(old_u["score"])},
            "timing": {"full_window_worker_and_validation_s": receipt["frontend_wall_s"],
                       "U_worker_and_validation_s": receipt["wall_s"], "staged_sum_s": receipt["staged_wall_s"]}}, contacts


def _analyze(records, reg, sources, allowed, contacts_dir, gate, prior_contacts):
    batches, contacts = {}, {}
    for batch, ids in reg["cases"].items():
        rows = []
        for sid in ids:
            record, contact = _score_case(records[batch][sid][0], records[batch][sid][1], sources[batch], batch,
                sid, allowed, contacts_dir, gate, prior_contacts)
            rows.append(record)
            contacts.update(contact)
        exact_gains = [row["opaque_id"] for row in rows if row["scene_exact"] and not row["prior_U"]["scene_exact"]]
        exact_losses = [row["opaque_id"] for row in rows if not row["scene_exact"] and row["prior_U"]["scene_exact"]]
        batches[batch] = {"scenes": len(rows), "exact_gains_vs_prior_U": exact_gains,
                          "exact_losses_vs_prior_U": exact_losses,
                          "edges": {arm: {key: sum((row["edges"] if arm == "doublefit_U" else row[arm]["edges"])[key] for row in rows)
                                          for key in ("TP", "FP", "FN")} for arm in ("prior_C", "prior_U", "doublefit_U")},
                          "worker_failures": [r["opaque_id"] for r in rows if r["terminal"] in
                                              FAILURES], "rows": rows}
    gained = sum(len(row["exact_gains_vs_prior_U"]) for row in batches.values())
    lost = sum(len(row["exact_losses_vs_prior_U"]) for row in batches.values())
    fp_delta = sum(row["edges"]["doublefit_U"]["FP"] - row["edges"]["prior_U"]["FP"] for row in batches.values())
    failed = sum(len(row["worker_failures"]) for row in batches.values())
    case_count = sum(map(len, reg["cases"].values()))
    gate_passed = gained == case_count and lost == 0 and fp_delta == 0 and failed == 0
    check_hashes(OUT, gate)
    require(len(contacts) == 2 * case_count and set(contacts) == {p.name for p in contacts_dir.glob("*.json")},
            "Full-window U contact roster differs")
    return {"registration_sha256": digest(OUT / "registration.json"), "batches": batches,
            "summary": {"exact_gains_vs_prior_U": gained, "exact_losses_vs_prior_U": lost,
                        "FP_delta_vs_prior_U": fp_delta, "worker_failures": failed,
                        "association_solver_runs": case_count, "formal_assets_accessed": False,
                        "end_to_end_wall_verified": False,
                        "max_staged_sum_s": max(r["timing"]["staged_sum_s"] for b in batches.values() for r in b["rows"]),
                        "gate_passed": gate_passed,
                        "scope": "only_new_admissions_on_reused_dev_not_an_accuracy_estimate"}}, contacts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "verify"))
    mode = parser.parse_args().mode
    require(os.environ.get("STY", "").partition(".")[2] == SCREEN and sys.executable == detector.PYTHON,
            "Use the dedicated full-window U screen and existing shuangxing environment")
    OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (OUT / ".audit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sources, selected, allowed, reg, full_lock = _inputs()
        reg_path = OUT / "registration.json"
        if mode == "run":
            _save_atomic(reg_path, reg)
        else:
            require(load(reg_path) == reg, "Full-window U registration changed")
        reg_sha = digest(reg_path)
        records = {batch: {} for batch in selected}
        receipts = {}
        for batch, ids in selected.items():
            source = sources[batch]
            for sid in ids:
                case = _case(source, batch, sid, full_lock)
                check_hashes(ROOT, reg["source_sha256"])
                receipt = _solve(case, batch, sid, reg_sha, run=(mode == "run"))
                records[batch][sid] = (case, receipt)
                receipts[f"{batch}/{sid}"] = digest(OUT / "cases" / batch / sid / "prediction.json")
                print(f"DOUBLEFIT_FULL_U_CASE {batch}/{sid} admitted={case['decision']['admitted']} terminal={receipt['terminal']}", flush=True)
        lock_doc = {"registration_sha256": reg_sha, "solver_receipt_sha256": receipts,
                    "new_dev_parents": 0, "truth_read": False}
        predictions_path = OUT / "predictions_frozen.json"
        if mode == "run":
            _save_atomic(predictions_path, lock_doc)
        else:
            require(load(predictions_path) == lock_doc, "Full-window U predictions changed")
        gate = {"registration.json": reg_sha, "predictions_frozen.json": digest(predictions_path)}
        label_dir = OUT / "label_access" / mode
        label_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        analysis = OUT / "analysis.json"
        if mode == "verify":
            prior = load(OUT / "scoring_lock.json")
            require(prior["analysis_sha256"] == digest(analysis) and prior["gate_sha256"] == gate,
                    "Full-window U scoring lock changed")
            check_hashes(OUT / "label_access/run", prior["label_contact_sha256"])
        check_hashes(full.OUT, PIN)
        previous_contacts = load(full.OUT / "scoring_lock.json")["label_contact_sha256"]
        report, contacts = _analyze(records, reg, sources, allowed, label_dir, gate, previous_contacts)
        if mode == "run":
            _save_atomic(analysis, report)
            _save_atomic(OUT / "scoring_lock.json", {"analysis_sha256": digest(analysis), "gate_sha256": gate,
                "label_contact_sha256": contacts, "exact_replay": False})
        else:
            require(load(analysis) == report, "Full-window U label score did not replay")
            _save_atomic(OUT / "verification.json", {"analysis_sha256": digest(analysis),
                "prediction_lock_sha256": digest(predictions_path), "gate_sha256": gate,
                "label_contact_sha256": contacts, "exact_replay": True, "solvers_rerun": False})
        print(f"DOUBLEFIT_FULL_U_{mode.upper()} sha256={digest(analysis)} gate={report['summary']['gate_passed']}", flush=True)
        print(report["summary"], flush=True)


if __name__ == "__main__":
    main()
