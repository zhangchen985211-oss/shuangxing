"""Independent read-only audit for the no-label/no-solver C/UA front-end probe."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BATCH = "20261126_v4_uf_stratified_v1"
DATA = ROOT / "data/v4_fresh_dev" / BATCH
PUBLIC = DATA / "payload/anonymous_stage"
PUBLIC_ROSTER = DATA / "public_roster.json"
PUBLIC_MANIFEST = DATA / "anonymous_manifest.json"
RUN_ID = "20261201_v4_c_ua_frontend_coverage_probe_v2"
RUN = ROOT / "runs" / RUN_ID
REG = RUN / "probe_registration.json"
LOCK = RUN / "coverage_lock.json"
AUDIT = ROOT / "reports/20261201_v4_c_ua_frontend_coverage_probe_audit_v2.json"
PRIOR_SMOKE = ROOT / "runs/20261201_v4_c_ua_factorial_dispatch_receipt_smoke_v2"
PILOT_IDS = ("S8878", "S6762")
PILOT_ARMS = {"C": "FC_SC", "UA": "FU_SC"}
FRONTS = ("C", "UA")


def digest(path):
    if not path.is_file() or path.resolve() != path:
        raise ValueError(f"Invalid file path: {path}")
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    if not path.is_file() or path.resolve() != path:
        raise ValueError(f"Invalid JSON path: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def _result_summary(result):
    admission = result["admission"]
    return {
        "frontend": result["frontend"],
        "arrays": result["arrays"],
        "admitted": admission["admitted"],
        "primary_reason": admission["primary_reason"],
        "reasons": admission["reasons"],
        "actual_track_counts": admission["actual_track_counts"],
        "complete_track_counts": admission["complete_track_counts"],
        "raw_batch_sha256": admission["raw_batch_sha256"],
        "admission_sha256": admission["decision_sha256"],
        "tracking_frames_sha256": result["tracking_frames_sha256"],
        "tracking_sha256": result["tracking_sha256"],
        "fit": result["fit"],
        "elapsed_s": result["elapsed_s"],
        "worker_peak_rss_kib": result["resources"]["worker_peak_rss_kib"],
    }


def _aggregate(registration, summaries):
    rows = {}
    strata_counts = Counter()
    primary = []
    secondary = []
    changed = ua_admitted = c_admitted = admission_changed = 0
    for sid in registration["roster"]:
        c, ua = summaries[sid]["C"], summaries[sid]["UA"]
        meta = registration["scenes"][sid]
        key = f"n={meta['n']},baseline_km={meta['baseline_km']}"
        strata_counts[key] += 1
        require(c["arrays"] == ua["arrays"], f"Paired C/UA input pixel/time digest differs: {sid}")
        tracking_changed = c["tracking_sha256"] != ua["tracking_sha256"]
        changed += tracking_changed
        c_admitted += c["admitted"]
        ua_admitted += ua["admitted"]
        state_changed = c["admission_sha256"] != ua["admission_sha256"]
        admission_changed += state_changed
        primary_observable = tracking_changed and c["admitted"] and ua["admitted"]
        secondary_observable = tracking_changed and ua["admitted"]
        if primary_observable:
            primary.append(sid)
        if secondary_observable:
            secondary.append(sid)
        rows[sid] = {"n": meta["n"], "baseline_km": meta["baseline_km"],
                     "C": c, "UA": ua, "tracking_changed": tracking_changed,
                     "admission_changed": state_changed,
                     "both_frontends_admitted_and_tracking_changed": primary_observable,
                     "UA_admitted_and_tracking_changed": secondary_observable}
    require(dict(strata_counts) == registration["strata_counts"], "Stratum denominator differs")
    return {
        "kind": "v4_c_ua_frontend_coverage_probe_result_v1",
        "batch_id": RUN_ID,
        "decision": "COMPLETED_NO_PERFORMANCE_CLAIM",
        "truth_opened": False,
        "scoring_performed": False,
        "solver_invoked": False,
        "candidate_or_prediction_output": False,
        "independent_validation": False,
        "roster_count": len(rows),
        "strata_counts": dict(strata_counts),
        "tracking_changed_count": changed,
        "admission_changed_count": admission_changed,
        "C_admitted_count": c_admitted,
        "UA_admitted_count": ua_admitted,
        "primary_engineering_condition_count": len(primary),
        "primary_engineering_condition_scenes": primary,
        "secondary_engineering_condition_count": len(secondary),
        "secondary_engineering_condition_scenes": secondary,
        "rows": rows,
    }


def audit():
    registration = load(REG)
    lock = load(LOCK)
    require(registration["kind"] == "v4_c_ua_frontend_coverage_probe_registration_v1"
            and registration["batch_id"] == RUN_ID and registration["dataset_independence"] is False
            and registration["truth_access"] is False and registration["scoring"] is False
            and registration["solver_invoked"] is False
            and registration["candidate_or_prediction_output"] is False,
            "Registration boundary differs")
    require(lock["kind"] == "v4_c_ua_frontend_coverage_probe_output_lock_v1"
            and lock["registration_sha256"] == digest(REG)
            and lock["roster"] == registration["roster"] and lock["frontends"] == list(FRONTS)
            and lock["task_count"] == 96, "Coverage output lock/registration mismatch")

    # Verify source pins and immutable app snapshots without importing worker code.
    for rel, expected in registration["source_sha256"].items():
        require(digest(ROOT / rel) == expected, f"Registered source changed: {rel}")
    for rel, expected in registration["app_source_sha256"].items():
        require(digest(RUN / "app" / rel) == expected and digest(ROOT / rel) == expected,
                f"Frozen app snapshot changed: {rel}")
    require(registration["source_sha256"][Path(__file__).resolve().relative_to(ROOT).as_posix()] == digest(Path(__file__).resolve()),
            "Auditor source differs from registration")

    roster = load(PUBLIC_ROSTER)
    manifest = load(PUBLIC_MANIFEST)
    ids = [row["opaque_id"] for row in roster]
    require(registration["roster"] == ids and len(ids) == 48
            and digest(PUBLIC_ROSTER) == registration["public_roster_sha256"]
            and digest(PUBLIC_MANIFEST) == registration["public_manifest_sha256"],
            "Public fixed roster or manifest pin differs")
    require({p.name for p in PUBLIC.iterdir()} == set(ids), "Public input directory roster differs")
    for sid in ids:
        for name in ("A.npz", "B.npz", "camera.json"):
            rel_manifest = f"anonymous_stage/{sid}/algorithm_input/{name}"
            rel_run = f"{sid}/algorithm_input/{name}"
            expected = registration["public_input_sha256"][rel_run]
            require(manifest.get(rel_manifest) == expected and digest(PUBLIC / rel_run) == expected,
                    f"Public input hash differs: {rel_run}")

    actual_artifacts = {path.relative_to(RUN).as_posix(): digest(path)
                        for path in sorted(RUN.rglob("*")) if path.is_file() and path != LOCK}
    require(actual_artifacts == lock["artifact_sha256"], "Write-once output artifact set/hash differs")
    require({p.name for p in (RUN / "worker").iterdir()} == set(ids), "Worker scene set differs")
    summaries = {sid: {} for sid in ids}
    worker_tasks = 0
    for sid in ids:
        require({p.name for p in (RUN / "worker" / sid).iterdir()} == set(FRONTS),
                f"Front-end task set differs: {sid}")
        for front in FRONTS:
            folder = RUN / "worker" / sid / front
            terminal = load(folder / "terminal.json")
            result_path = folder / "payload/result.json"
            result = load(result_path)
            worker_tasks += 1
            require(terminal["opaque_id"] == sid and terminal["frontend"] == front
                    and terminal["status"] == "passed" and terminal["returncode"] == 0
                    and terminal["result_sha256"] == digest(result_path)
                    and terminal["stderr_sha256"] == digest(folder / "worker.stderr.log")
                    and terminal["stdout_sha256"] == digest(folder / "worker.stdout.log")
                    and digest(folder / "worker.stderr.log") == sha256(b"").hexdigest()
                    and digest(folder / "worker.stdout.log") == sha256(b"").hexdigest(),
                    f"Terminal/log receipt differs: {sid}/{front}")
            require(result["opaque_id"] == sid and result["frontend"] == front
                    and result["job_sha256"] == registration["job_sha256"][front]
                    and result["truth_opened"] is False and result["scoring_performed"] is False
                    and result["solver_invoked"] is False and result["candidate_output_present"] is False
                    and result["batch_object_persisted"] is False,
                    f"No-truth/no-score/no-solver result boundary differs: {sid}/{front}")
            forbidden = {"truth", "ground_truth", "truth_mapping", "evaluation", "labels", "prediction",
                         "predictions", "candidate", "predicted_mapping", "score"}
            require(not (forbidden & set(result)), f"Forbidden result key present: {sid}/{front}")
            arrays = result["arrays"]
            require(set(arrays) == {"A", "B"} and all(
                        arrays[side]["dtype"] == "uint16" and arrays[side]["shape"] == [61, 512, 512]
                        and len(arrays[side]["pixels_le_c_order_sha256"]) == 64
                        and len(arrays[side]["timestamps_le_sha256"]) == 64 for side in ("A", "B")),
                    f"Malformed public image/camera digest: {sid}/{front}")
            require(result["resources"]["runtime"] == registration["runtime"]
                    and result["resources"]["address_space_limits"] == [registration["resource_contract"]["memory_bytes"]] * 2
                    and result["resources"]["file_size_limits"] == [registration["resource_contract"]["file_bytes"]] * 2
                    and result["resources"]["opencv_threads"] == 1
                    and set(result["resources"]["library_threads"]) == {1}
                    and result["resources"]["threadpool_receipt"]["decision"] == "PASS_RUNTIME_THREADPOOL_CROSSCHECK"
                    and not result["resources"]["threadpool_receipt"]["issues"],
                    f"Resource/runtime receipt differs: {sid}/{front}")
            for key in ("tracking_frames_sha256", "tracking_sha256", "windows_sha256"):
                require(len(result[key]) == 64, f"Malformed digest: {sid}/{front}/{key}")
            summaries[sid][front] = _result_summary(result)
            require(terminal["summary"] == summaries[sid][front], f"Terminal summary mismatch: {sid}/{front}")

    require(worker_tasks == 96, "Incomplete public roster tasks")
    pilot = load(RUN / "pilot_check.json")
    prior = load(PRIOR_SMOKE / "smoke_result.json")
    require(pilot["decision"] == "PASS_MATCHED_EXISTING_PUBLIC_SMOKE_NO_TRUTH_NO_SCORE"
            and pilot["fixed_scenes"] == list(PILOT_IDS)
            and pilot["prior_smoke_registration_sha256"] == registration["prior_smoke_registration_sha256"]
            and pilot["prior_smoke_result_sha256"] == registration["prior_smoke_result_sha256"]
            and digest(PRIOR_SMOKE / "smoke_registration.json") == registration["prior_smoke_registration_sha256"]
            and digest(PRIOR_SMOKE / "smoke_result.json") == registration["prior_smoke_result_sha256"],
            "Fixed public pilot reference differs")
    prior_registration = load(PRIOR_SMOKE / "smoke_registration.json")
    for sid in PILOT_IDS:
        for front, arm in PILOT_ARMS.items():
            expected = prior["results"][sid][arm]
            actual = summaries[sid][front]
            require(actual["arrays"] == prior_registration["inputs"][sid]["arrays"]
                    and actual["tracking_frames_sha256"] == expected["tracking_frames_sha256"]
                    and actual["admission_sha256"] == expected["admission_sha256"]
                    and actual["raw_batch_sha256"] == expected["raw_batch_sha256"]
                    and actual["admitted"] == expected["admitted"],
                    f"Fixed smoke pilot mismatch: {sid}/{front}")

    computed = _aggregate(registration, summaries)
    saved = load(RUN / "probe_result.json")
    require(saved == {**computed, "registration_sha256": digest(REG),
                      "pilot_check_sha256": digest(RUN / "pilot_check.json")},
            "Saved coverage summary does not replay")
    require(not os.path.lexists(AUDIT), f"Preserve existing independent audit: {AUDIT}")
    return {
        "kind": "v4_c_ua_frontend_coverage_probe_independent_audit_v1",
        "batch_id": RUN_ID,
        "decision": "PASS_ENGINEERING_COVERAGE_ONLY_NO_PERFORMANCE_CLAIM",
        "registration_sha256": digest(REG),
        "coverage_lock_sha256": digest(LOCK),
        "probe_result_sha256": digest(RUN / "probe_result.json"),
        "public_roster_sha256": registration["public_roster_sha256"],
        "public_manifest_sha256": registration["public_manifest_sha256"],
        "tasks_verified": worker_tasks,
        "truth_opened": False,
        "scoring_performed": False,
        "solver_invoked": False,
        "independent_validation": False,
        "dataset_independence": False,
        "summary": {key: value for key, value in computed.items() if key != "rows"},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Write the one-time independent audit receipt")
    args = parser.parse_args(argv)
    receipt = audit()
    if args.write:
        raw = (json.dumps(receipt, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
        fd = os.open(AUDIT, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
        receipt["audit_receipt_sha256"] = sha256(raw).hexdigest()
    print(json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
