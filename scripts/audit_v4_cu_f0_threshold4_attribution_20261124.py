"""Freeze F0-only detections on 16 used development families before label access."""

import argparse
import fcntl
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import mkdtemp
import time

import audit_v4_cu_shortlist_rank_coverage_20261124 as rank
from audit_v4_1_g2_preflight import scene_view
from run_v4_1_dev_preflight import _command
from run_v4_cl_uniform_refit_20261124 import _save_atomic
from v4_candidate_artifacts import check_hashes, digest, load, require
from v4_cu_f0_attribution_worker import BASE, FRAMES, MEMORY, PROBE, SIDES, job_configuration
from v4_f0_worker import namespace_ids

ROOT, PYTHON = rank.ROOT, rank.PYTHON
OUT = ROOT / "runs/20261124_v4_cu_f0_threshold4_attribution_v1"
SCREEN = "shuangxing_v4_cu_f0_threshold4_20261124"
WORKER = "scripts/v4_cu_f0_attribution_worker.py"
APP = (WORKER, "scripts/v4_candidate_artifacts.py", "scripts/v4_f0_worker.py",
       "dualstar_assoc/dualstar/__init__.py", "dualstar_assoc/dualstar/f0.py",
       "dualstar_assoc/dualstar/f0_exact.py", "dualstar_assoc/dualstar/f0_background_exact.py",
       "dualstar_assoc/dualstar/io/__init__.py", "dualstar_assoc/dualstar/io/v4_reader.py")
WALL = 60.
ENDPOINT_PATH = ROOT / "reports/20261124_v4_cu_endpoint_repeat.json"
ENDPOINT_SHA = "312ab4b85303317af6d3f4e20033209a9c45f5b2ee96fd516d16fb3a9e410fb2"
SOURCE_GENERATION = {"pilot": "20261124_v4_fresh_dev_cl_arms_v1", "fresh": rank.BATCHES["fresh"][0]}
GENERATION_RECEIPTS = {
    "pilot": "6e5b4e73f4b30da174f21420418e5ada73d5ebfd1533982cf38995468e20557c",
    "fresh": "dc7eafe51fc9f01bed39498b2123eb32f1e1a3847b713b3e7b4d8e385d8eea73",
}
SCORING_PROTOCOL = {
    "gate": "all registered detections frozen and original detections replay exactly before label access",
    "matcher": "frozen maximum-cardinality/minimum-squared-distance 1.5-px scorer",
    "attribution_order": ["no_local_maximum_at_4", "threshold_5", "nms_at_5", "localization_rejected",
                          "localization_displaced", "within_radius_but_unassigned"],
    "seed_neighborhood_px": 1.5, "endpoints": [FRAMES[0], FRAMES[-1]],
    "report": ["matched_target_frames", "matched_endpoints", "FP", "TP", "FN", "new_merge_flags"],
    "scope": "failure-selected and stratum-matched controls; no candidate or held-out accuracy estimate",
}


def _source_generation(batch, registration):
    original_sha = registration.get("parent_registration_sha256", rank.BATCHES[batch][2])
    original = rank._locked_json(ROOT / f"reports/{SOURCE_GENERATION[batch]}_registration.json", original_sha)
    expected = GENERATION_RECEIPTS[batch]
    data = registration["batch_id"]
    path = ROOT / "runs" / data / "generation_receipt.json"
    receipt = rank._locked_json(path, expected)
    require(original["generation_receipt_sha256"] == expected and receipt["batch_id"] == data
            and original["roster"] == registration["roster"] and receipt["families"] == len(original["roster"])
            and receipt["anonymous_manifest_sha256"] == registration["public_manifest_sha256"]
            and receipt["formal_payload_scores_or_key_mounted"] is False and receipt["release_authorized"] is False,
            f"Generation and scored development roster differ: {batch}")
    return {"receipt_sha256": expected, "generation_qa_sha256": receipt["generation_qa_sha256"],
            "generation_registration_sha256": receipt["registration_sha256"],
            "anonymous_manifest_sha256": receipt["anonymous_manifest_sha256"]}


def _registered(opened):
    endpoint = rank._locked_json(ENDPOINT_PATH, ENDPOINT_SHA)
    require(endpoint["scope"] == "already_used_dev_scored_F0_matches_not_raw_image_detection_diagnosis",
            "Unexpected endpoint analysis scope")
    job = job_configuration()
    batches = {}
    hashes = {name: digest(ROOT / name) for name in APP}
    for key, (source, binding) in opened.items():
        _, _, reg, evaluation, _, manifest = source
        failed = set(endpoint["cases"][key])
        require(len(failed) == 4 and failed <= set(reg["roster"])
                and endpoint["evaluation_sha256"][key] == binding["evaluation_sha256"],
                f"Unexpected endpoint diagnostic roster: {key}")
        require(all(reg["jobs"][arm]["exposures"]["f0"] == job["f0"]
                    and reg["jobs"][arm]["frontend_backend"] == "f0_exact_reflect_median" for arm in ("C", "U"))
                and all(reg["source_sha256"][p] == h for p, h in hashes.items() if p != WORKER),
                "The diagnostic is not based on the frozen F0 sources and configuration")
        by_stratum = {}
        for scene, row in zip(reg["scenes"], evaluation["rows"]["C"], strict=True):
            sid = scene["opaque_id"]
            if sid in failed:
                require(row["terminal"] == "refused", f"Endpoint miss is not a frozen refusal: {sid}")
            elif row["score"]["scene_exact"]:
                by_stratum.setdefault(f"N{scene['n']}_B{scene['baseline_km']:g}", sid)
        require(set(by_stratum) == {f"N{n}_B{b:g}" for n in (6, 8) for b in (.3, 3.)},
                f"Missing originally exact controls in {key}")
        selected = [sid for sid in reg["roster"] if sid in failed or sid in by_stratum.values()]
        batches[key] = {"inputs": binding, "generation": _source_generation(key, reg), "roster": selected,
                        "refused": [sid for sid in selected if sid in failed], "controls": by_stratum,
                        "input_files": {sid: {rel: h for rel, h in manifest["files"].items()
                                              if rel.startswith(sid + "/")} for sid in selected}}
    names = (Path(__file__).relative_to(ROOT).as_posix(), "scripts/audit_v4_cu_shortlist_rank_coverage_20261124.py",
             "scripts/run_v4_1_dev_preflight.py", "scripts/audit_v4_1_g2_preflight.py",
             "scripts/run_v4_cu_f0_attribution_screen_20261124.sh")
    return {"run_id": OUT.name, "role": "used_synthetic_development_only", "batches": batches,
            "endpoint_repeat_sha256": ENDPOINT_SHA, "job": job, "scoring_protocol": SCORING_PROTOCOL,
            "worker_sources_sha256": hashes, "driver_sources_sha256": {p: digest(ROOT / p) for p in names},
            "worker_wall_s": WALL, "memory_bytes": MEMORY, "native_threads": 1,
            "python": sys.version.split()[0], "screen_name": SCREEN,
            "truth_read_before_detection_lock": False, "formal_assets_accessed": False, "release_authorized": False}


def _peak_key(peak):
    return peak["seed_u"], peak["seed_v"]


def _ignoring_suppression(peak):
    row = {k: v for k, v in peak.items() if k != "nms_suppressed_peaks"}
    return {**row, "flags": {**row["flags"], "merged": False}}


def _check_stages(frame, original):
    identity = ("camera", "frame", "timestamp_s")
    require(all(frame[k] == original[k] for k in identity) and frame["baseline_5"] == original["peaks"],
            "Original F0 detections did not replay exactly")
    seeds = {_peak_key(p): p["score"] for p in frame["pre_nms_ge4"]}
    require(len(seeds) == len(frame["pre_nms_ge4"]) and all(s >= PROBE for s in seeds.values()),
            "Invalid pre-NMS maxima")
    for name, threshold in (("baseline_5", BASE), ("probe_4", PROBE)):
        peaks = frame[name]
        require(len({_peak_key(p) for p in peaks}) == len(peaks)
                and all(p["score"] >= threshold and seeds.get(_peak_key(p)) == p["score"] for p in peaks)
                and sum(1 + p["nms_suppressed_peaks"] for p in peaks) == sum(s >= threshold for s in seeds.values()),
                "Pre-/post-NMS diagnostic counts differ")
    require([_ignoring_suppression(p) for p in frame["baseline_5"]]
            == [_ignoring_suppression(p) for p in frame["probe_4"] if p["score"] >= BASE],
            "Lower threshold unexpectedly changed the original fit or high-score peak order")


def _check_result(batch, sid, source, result, job_sha, host):
    run, _, _, _, pred_lock, manifest = source
    baseline_hash = pred_lock["scene_artifacts"]["C"][sid]["payload/result.json"]
    prior = rank._locked_json(run / "C" / sid / "payload/result.json", baseline_hash)
    iso = result["isolation"]
    require(result["opaque_id"] == prior["opaque_id"] == sid and result["job_sha256"] == job_sha
            and result["arrays"] == prior["arrays"] == manifest["scenes"][sid]["arrays"]
            and result["limits"] == [MEMORY, MEMORY] and set(result["native_threads"]) == {1}
            and result["opencv_threads"] == 1 and iso["backend"] == "bwrap_unshare_all"
            and host.keys() == iso["namespaces"].keys() and all(host[k] != iso["namespaces"][k] for k in host)
            and all(iso["read_only"].values()) and all(iso["unavailable"].values()),
            f"Invalid isolated detector result: {batch}/{sid}")
    frames = result["frames"]
    require([(f["camera"], f["frame"]) for f in frames] == [(s, f) for s in SIDES for f in FRAMES],
            f"Wrong diagnostic frames: {batch}/{sid}")
    for current, old in zip(frames, prior["tracking"]["frames"], strict=True):
        _check_stages(current, old)


def _checkpoint(batch, sid, artifact, source, registration, job_sha):
    folder = OUT / "worker" / batch / sid
    attempt = artifact["attempt"]
    require(re.fullmatch(r"attempt-[a-z0-9_]+", attempt) and artifact["registration_sha256"] == digest(OUT / "registration.json")
            and artifact["job_sha256"] == job_sha and 0 < artifact["wall_s"] < WALL,
            f"Invalid detector checkpoint: {batch}/{sid}")
    expected = {f"{attempt}/payload/result.json": artifact["result_sha256"],
                f"{attempt}/worker.log": artifact["worker_log_sha256"]}
    check_hashes(folder, expected)
    result = load(folder / attempt / "payload/result.json")
    _check_result(batch, sid, source, result, job_sha, artifact["host_namespaces"])
    require(artifact["input_files"] == registration["batches"][batch]["input_files"][sid], "Public file commitment changed")
    return result


def _run_scene(batch, sid, source, registration, job_path):
    folder = OUT / "worker" / batch / sid
    checkpoint = folder / "checkpoint.json"
    job_sha = digest(job_path)
    if checkpoint.is_file():
        saved = load(checkpoint)
        _checkpoint(batch, sid, saved, source, registration, job_sha)
        return saved
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    attempt = Path(mkdtemp(prefix="attempt-", dir=folder))
    output, log = attempt / "payload", attempt / "worker.log"
    output.mkdir()
    input_files = registration["batches"][batch]["input_files"][sid]
    scene = scene_view(source[1], sid, input_files)
    host = namespace_ids()
    command = _command(WORKER, APP, job_path, output, scene=scene)
    start = time.monotonic()
    with log.open("xb") as stream:
        completed = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                   timeout=WALL, check=False)
    require(completed.returncode == 0, f"F0 worker failed on {batch}/{sid}; see {log}")
    result_path = output / "result.json"
    _check_result(batch, sid, source, load(result_path), job_sha, host)
    scene_view(source[1], sid, input_files)
    wall = time.monotonic() - start
    require(wall < WALL, f"F0 diagnostic worker and validation exceeded budget: {batch}/{sid}")
    artifact = {"attempt": attempt.name, "job_sha256": job_sha, "registration_sha256": digest(OUT / "registration.json"),
                "result_sha256": digest(result_path), "worker_log_sha256": digest(log),
                "input_files": input_files, "wall_s": wall, "host_namespaces": host}
    _save_atomic(checkpoint, artifact)
    print(f"F0_ATTRIBUTION {batch}/{sid} {len(FRAMES) * len(SIDES)} frames wall_s={wall:.3f}", flush=True)
    return artifact


def _frozen(opened, registration):
    job_path, lock_path = OUT / "job.json", OUT / "predictions_frozen.json"
    lock = load(lock_path)
    require(load(job_path) == registration["job"] and lock["job_sha256"] == digest(job_path)
            and lock["registration_sha256"] == digest(OUT / "registration.json")
            and set(lock["cases"]) == set(opened), "F0 detection lock differs from the registration")
    rows = {}
    for batch, (source, _) in opened.items():
        roster = registration["batches"][batch]["roster"]
        require(set(lock["cases"][batch]) == set(roster), "Incomplete diagnostic lock")
        rows[batch] = {}
        for sid in roster:
            checkpoint = OUT / "worker" / batch / sid / "checkpoint.json"
            require(digest(checkpoint) == lock["cases"][batch][sid], "Changed F0 checkpoint")
            rows[batch][sid] = _checkpoint(batch, sid, load(checkpoint), source, registration, lock["job_sha256"])
    return rows


def load_frozen():
    opened = {key: rank._open_batch(key) for key in rank.BATCHES}
    registration = _registered(opened)
    require(load(OUT / "registration.json") == registration, "F0 diagnostic registration drifted")
    return opened, registration, _frozen(opened, registration)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "verify"))
    mode = parser.parse_args().mode
    require(os.environ.get("STY", "").partition(".")[2] == SCREEN and sys.executable == PYTHON,
            "Use the named screen and existing shuangxing environment")
    if mode == "run":
        OUT.mkdir(mode=0o700, exist_ok=True)
        with (OUT / ".detector.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            opened = {key: rank._open_batch(key) for key in rank.BATCHES}
            reg_path, job_path = OUT / "registration.json", OUT / "job.json"
            registration = _registered(opened)
            _save_atomic(reg_path, registration)
            _save_atomic(job_path, registration["job"])
            cases = {}
            for batch, (source, _) in opened.items():
                cases[batch] = {}
                for sid in registration["batches"][batch]["roster"]:
                    _run_scene(batch, sid, source, registration, job_path)
                    cases[batch][sid] = digest(OUT / "worker" / batch / sid / "checkpoint.json")
            require(registration == _registered(opened), "F0 registration or source changed during worker calls")
            _save_atomic(OUT / "predictions_frozen.json", {"registration_sha256": digest(reg_path),
                                                          "job_sha256": digest(job_path), "cases": cases})
    _, _, rows = load_frozen()
    print(f"F0_ATTRIBUTION_LOCK_{mode.upper()} families={sum(map(len, rows.values()))} "
          f"frames={sum(len(r['frames']) for b in rows.values() for r in b.values())} "
          f"sha256={digest(OUT / 'predictions_frozen.json')}", flush=True)


if __name__ == "__main__":
    main()
