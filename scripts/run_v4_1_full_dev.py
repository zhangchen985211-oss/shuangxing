"""One frozen full-frame development run; no formal generation or holdout access."""

import argparse
from hashlib import sha256
import importlib.metadata
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np

import run_v4_1_dev_preflight as base
from dualstar.evaluation.v4_candidate_metrics import evaluation_configuration, score_scene
from dualstar.geometry.essential import essential_from_pose
from dualstar.geometry.objective_v2 import objective_v2
from dualstar.geometry.refinement import check_positive_depth
from dualstar.io.v4_reader import _camera, read_public_sequence
from v4_1_dev_evaluate import _archive, _camera_checks
from v4_1_full_dev_lineage import NEAR_POLICY, audit, seeds_for
from v4_1_full_dev_worker import BUDGET_S, MEMORY_BYTES, PAIRS, TIMESTAMPS, admitted, job_config
from v4_candidate_artifacts import PROTOCOL, ROOT, check_hashes, digest, load, require, write
from v4_f0_worker import NAMESPACES, READ_ONLY, THREAD_ENV, namespace_ids

RUN_ID = "20261120_v4_1_full_dev_v1"
RUN = ROOT / "data/v4_1_full_dev" / RUN_ID
REG = ROOT / "reports" / f"{RUN_ID}_registration.json"
RENDER = "scripts/v4_1_full_dev_render.py"
WORKER = "scripts/v4_1_full_dev_worker.py"
DEV_SPEC = "docs/审查附件/v4.1完整帧开发验收规格_v1.0.md"
DRAFT = "docs/审查附件/v4.1正式批设计草案_v0.1.md"
TEST = "dualstar_assoc/tests/test_v4_1_full_dev.py"
LOCK = "predictions_frozen.json"
RENDER_S = 180
APP = (*base.PROBE_APP, WORKER, "scripts/v4_f0_track_worker.py", *(f"dualstar_assoc/dualstar/{p}" for p in (
    "f0_tracking.py", "schema.py", "io/v4_tracklets.py", "io/v4_candidate.py", "geometry/__init__.py",
    "geometry/essential.py", "geometry/objective.py", "geometry/objective_v2.py", "geometry/refinement.py",
    "baselines/__init__.py", "baselines/g0.py", "baselines/epoch_vote.py", "baselines/f16.py", "baselines/g0_v4.py", "baselines/g0_v4_rank.py")))
LINEAGE = "scripts/v4_1_full_dev_lineage.py"
RENDER_APP = (*base.RENDER_APP, LINEAGE, RENDER)
PARENT_SHA = {base.REG: "865b55e95d8322da411829764d23fb75c3080976fffddcbd8bdf91ce8b0f6b8e",
              base.RUN / base.LOCK_NAME: "8a7252300463c0d4ff009627e0b5726df2c8ad8ee8a6f7930e1e334a8d4fb894",
              base.RUN / "audit.json": "7e69e1823cd0ebd131e414569a076ce65953c917b10bf9ab4fe4e7b7e74d2fce"}


def rel(path):
    return path.relative_to(ROOT).as_posix()


def versions():
    return {**base._versions(), "opencv-python-headless": importlib.metadata.version("opencv-python-headless")}


def registration():
    for path, value in PARENT_SHA.items():
        require(digest(path) == value, "Previous dev receipt changed")
    parent = base._registration()
    qa = load(base.RUN / "audit.json")
    require(qa["status"] == "DEV_PREFLIGHT_PASSED_NO_RELEASE" and qa["release_authorized"] is False, "Previous dev gate not passed")
    require(load(PROTOCOL) == evaluation_configuration(), "Scoring rules changed")
    dev = {**parent["development"], "original_exposure_times_s": TIMESTAMPS}
    dev["run_id"], dev["render_timeout_s"] = RUN_ID, RENDER_S
    sources = (*APP, *RENDER_APP, DEV_SPEC, DRAFT, rel(PROTOCOL), TEST, rel(Path(__file__)), "scripts/run_v4_1_full_dev_screen.sh")
    return {"kind": RUN_ID, "role": "dev_only", "generation_of_formal_batch": False, "release_authorized": False,
            "development": dev, "legacy": parent["legacy"], "runtime": versions(), "job": job_config(),
            "source_sha256": {**parent["artifact_sha256"], **{rel(p): sha for p, sha in PARENT_SHA.items()},
                              **{name: digest(ROOT / name) for name in dict.fromkeys(sources)}},
            "lineage": NEAR_POLICY, "read_scope": "frozen_legacy_source_metadata_and_the_two_already_used_development_families",
            "timeout_scope": "process_start_to_validated_per_scene_prediction_commit_no_cached_front_end"}


def require_registered():
    reg = load(REG)
    require(reg == registration(), "Registration, source, environment or prior dev evidence changed")
    return reg


def roster(reg):
    return [r["opaque_id"] for r in reg["development"]["scenes"]]


def public_manifest(run, reg):
    ids = roster(reg)
    public = run / "public"
    require(public.is_dir() and public.resolve() == public and {p.name for p in public.iterdir()} == set(ids), "Unknown public scene")
    files, scenes = {}, {}
    for sid in ids:
        seq = read_public_sequence(public, sid)
        require(seq.camera.height == seq.camera.width == 512 and all(x.timestamps_s.tolist() == TIMESTAMPS for x in (seq.a, seq.b)),
                "Full-frame camera or grid changed")
        scenes[sid] = {"arrays": base.public_arrays(seq), "pairs": base.pair(seq, reg["development"]["window"])}
        require(scenes[sid]["pairs"] == PAIRS, "Full-grid exposure pairing changed")
        files.update({name: digest(public / name) for name in (f"{sid}/algorithm_input/{p}" for p in base.PUBLIC_FILES)})
    return {"role": "dev_only", "release_authorized": False, "roster": ids, "files": files, "scenes": scenes}


def freeze(run, filename, paths):
    doc = {"registration_sha256": digest(REG), "files": {p: digest(run / p) for p in paths}}
    write(run / filename, doc)
    return digest(run / filename)


def verify_lock(run, filename, paths):
    path = run / filename
    lock_sha = digest(path)
    data = load(path)
    require(set(data) == {"registration_sha256", "files"} and data["registration_sha256"] == digest(REG)
            and set(data["files"]) == set(paths), "Missing locked receipt or registration changed")
    check_hashes(run, data["files"])
    require(digest(path) == lock_sha, "Lock changed during verification")
    return lock_sha


def probe_paths(reg):
    return ("launch.json", "public_manifest.json", "probe_job.json", "render.log",
            *(f"probes/{sid}/{name}" for sid in roster(reg) for name in ("probe.json", "worker.log")))


def check_public(run, reg):
    lock = verify_lock(run, "public_frozen.json", probe_paths(reg))
    manifest = load(run / "public_manifest.json")
    require(public_manifest(run, reg) == manifest, "Public data changed")
    host = load(run / "launch.json")["host_namespaces"]
    for sid in roster(reg):
        base._check_probe(load(run / f"probes/{sid}/probe.json"), manifest["scenes"][sid], sid, host,
                          digest(run / "probe_job.json"))
    return manifest, lock


def read_truth(run, sid, registered, manifest):
    seq = read_public_sequence(run / "public", sid)
    label_root = run / "evaluation_only" / sid
    require(label_root.resolve() == label_root and {p.name for p in label_root.iterdir()} == {"A_truth.npz", "B_truth.npz", "render.json"},
            "Unexpected private dev files")
    digest(label_root / "render.json")
    render = load(label_root / "render.json")
    require(render["role"] == "dev_only" and render["family_id"] == registered["family_id"] and
            render["camera_sha256"] == manifest["files"][f"{sid}/algorithm_input/camera.json"], "Wrong private renderer row")
    cameras, local = {}, {}
    for side, lo in (("A", 101), ("B", 201)):
        row = render["sides"][side]
        fields = _archive(label_root / f"{side}_truth.npz", row["truth_sha256"])
        exposure = getattr(seq, side.lower())
        cameras[side], local[side] = _camera_checks(fields, exposure, seq.camera, registered["target_count"], lo)
        require(row["public_sha256"] == manifest["files"][f"{sid}/algorithm_input/{side}.npz"] and
                row["pixel_frame_sha256"] == [sha256(frame.astype("<u2", copy=False).tobytes()).hexdigest() for frame in exposure.images],
                "Public pixel/renderer binding differs")
    require(cameras["A"].target_ids == cameras["B"].target_ids and not set(local["A"]) & set(local["B"]), "Wrong truth identity roster")
    common = set.intersection(*(set(cameras[side].geometry[p[f"frame_{side.lower()}"]]) for side in ("A", "B") for p in PAIRS))
    return cameras, {"opaque_id": sid, "target_count": registered["target_count"], "common_ids_count": len(common),
                     "baseline_km": render["baseline_km"], "render_wall_s": render["render_wall_s"]}


def generation_audit(run, reg):
    public, lock = check_public(run, reg)  # No full-dev private files read before this.
    private = run / "evaluation_only"
    require(private.is_dir() and private.resolve() == private, "Invalid private dev root")
    renderer = private / "renderer.json"
    digest(renderer)
    rr = load(renderer)
    lineage = private / "family_provenance.json"
    require(rr["family_provenance_sha256"] == digest(lineage)
            and rr["address_space_limits"] == [MEMORY_BYTES] * 2 and set(rr["thread_counts"]) == {1}, "Private renderer receipt differs")
    data = load(lineage)
    old, new = data["legacy_reconstructed"], data["development"]
    parent = base._registration()
    parent_audit = load(base.RUN / "audit.json")
    previous_lineage = base.RUN / "evaluation_only/family_provenance.json"
    require(digest(previous_lineage) == parent_audit["family_provenance_sha256"], "Original dev family evidence changed")
    prior = load(previous_lineage)
    require([r["family_id"] for r in old] == reg["legacy"]["family_ids"] and all(r["namespace"] == "legacy_v4_reconstructed" for r in old)
            and [r["family_id"] for r in new] == [r["family_id"] for r in reg["development"]["scenes"]]
            and all(r["namespace"] == reg["development"]["seed_namespace"] for r in new), "Wrong provenance roster")
    for group, label, master in ((old, "legacy_reconstructed", reg["legacy"]["master_seed"]),
                                 (new, "development", parent["development"]["master_seed"])):
        for row, orig in zip(group, prior[label], strict=True):
            require({k: row[k] for k in orig} == orig and row["seeds"] == seeds_for(master, row["family_id"]),
                    "Reconstructed orbit or seed differs from the previous dev evidence")
    comparison = audit(old, new)
    require(comparison == data["comparison"] and not comparison["conflicts"], "Shared tracks or seeds found")
    ids = roster(reg)
    require({p.name for p in private.iterdir()} == {"renderer.json", "family_provenance.json", *ids}, "Unknown private dev scene")
    rows = [read_truth(run, item["opaque_id"], item, public)[1] for item in reg["development"]["scenes"]]
    paths = ("renderer.json", "family_provenance.json", *(f"{sid}/{name}" for sid in ids for name in ("render.json", "A_truth.npz", "B_truth.npz")))
    return {"status": "FULL_FRAME_DEV_EXPORT_VALIDATED", "release_authorized": False, "public_lock_sha256": lock,
            "render_elapsed_s": rr["elapsed_s"], "private_sha256": {p: digest(private / p) for p in paths},
            "comparison": comparison, "total_frames": 2 * len(ids) * len(TIMESTAMPS), "scenes": rows}


def check_isolation(sid, iso, host):
    mounts = {p: set(opts.split(",")) for p, opts in iso["mounts"]}
    ro = {"/", "/config.json", "/runtime", *base.SYSTEM_RO, *(f"/app/{p}" for p in APP), f"/input/{sid}"}
    rw = {"/dev", "/proc", "/tmp", "/output"}
    require(iso["backend"] == "bwrap_unshare_all" and iso["read_only"] == dict.fromkeys(READ_ONLY, True)
            and iso["writable"] == {"/output": True, "/tmp": True}
            and iso["unavailable"] == dict.fromkeys(("/home/DATA", "/eval", f"/input/{sid}/evaluation_only"), True)
            and iso["thread_environment"] == dict.fromkeys(THREAD_ENV, "1")
            and set(host) == set(iso["namespaces"]) == set(NAMESPACES)
            and all(host[k] != iso["namespaces"][k] for k in NAMESPACES)
            and len(mounts) == len(iso["mounts"]) and ro | rw <= mounts.keys()
            and all("ro" in mounts[p] and "rw" not in mounts[p] for p in ro)
            and all("rw" in mounts[p] and "ro" not in mounts[p] for p in rw)
            and all(p in ro | rw or p.startswith("/dev/") for p in mounts), "Cold worker not isolated")


def replay_pose(pred, batch, expected):
    require(pred["confirmation_policy"] == "candidate_only" and pred["state"] in ("candidate_only", "undetermined")
            and pred["scene_id"] == batch.scene_id and pred["input_hash"] == batch.input_hash
            and pred["objective_version"] == expected["objective_version"] and pred["method"] == expected["method"], "Prediction scope differs")
    diag = pred["diagnostics"]
    reasons = pred["reason_codes"]
    require(type(diag["timed_out"]) is bool and ("SOLVER_TIMEOUT" in reasons) == diag["timed_out"], "Inconsistent deadline flag")
    edges, pose = pred["predicted_mapping"], pred["pose"]
    if pred["state"] == "undetermined":
        require(not edges and pose is None and pred["J"] is None and pred["q"] is None, "Undetermined candidate declared edges or pose")
        return
    require([edge[0] for edge in edges] == list(batch.ids_a) and sorted(edge[1] for edge in edges) == sorted(batch.ids_b)
            and all(len(edge) == 2 for edge in edges), "Candidate not a full anonymous bijection")
    R, t = np.array(pose["R"]), np.array(pose["t"])
    require(R.shape == (3, 3) and t.shape == (3,) and np.isfinite(R).all() and np.isfinite(t).all()
            and np.allclose(R @ R.T, np.eye(3), rtol=0, atol=1e-10) and abs(np.linalg.det(R) - 1.) <= 1e-10
            and abs(np.linalg.norm(t) - 1.) <= 1e-10, "Invalid anonymous pose witness")
    obs = batch.observations([batch.ids_b.index(edge[1]) for edge in edges])
    value = objective_v2(essential_from_pose(R, t), obs)
    positive, *_ = check_positive_depth(R, t, obs)
    require(positive and math.isclose(value.J, pred["J"], rel_tol=1e-12, abs_tol=1e-12)
            and math.isclose(value.q, pred["q"], rel_tol=1e-12, abs_tol=1e-12), "Public pose witness failed objective/depth replay")


def validate_result(run, sid, result, scene, job):
    require(result["opaque_id"] == sid and result["job_sha256"] == digest(run / "cold_job.json")
            and result["arrays"] == scene["arrays"], "Worker received different public data or job")
    check_isolation(sid, result["isolation"], load(run / "launch.json")["host_namespaces"])
    resources = result["resources"]
    require(resources["address_space_limits"] == [MEMORY_BYTES] * 2 and set(resources["library_threads"]) == {1}
            and resources["opencv_threads"] == 1 and 0 < resources["worker_peak_rss_kib"] <= MEMORY_BYTES // 1024,
            "Cold worker resource receipt differs")
    track = result["tracking"]
    require(track["opaque_id"] == sid and len(track["windows"]) == 1 and track["windows"][0]["pairs"] == PAIRS
            and [(f["camera"], f["frame"], f["timestamp_s"]) for f in track["frames"]] ==
            [(side, idx, float(2*idx)) for side in ("A", "B") for idx in range(22, 39)], "Missing original F0 frame or window")
    camera = _camera(run / f"public/{sid}/algorithm_input/camera.json")
    batch, decision = admitted(track, camera, job)
    pred = result["prediction"]
    require(decision == result["admission"] and (batch is None) == (pred is None), "Admission replay differs")
    if batch is not None:
        replay_pose(pred, batch, job["solver"])
    return "refused" if pred is None else "solver_timeout" if pred["diagnostics"]["timed_out"] else "solved"


def run_scene(run, sid, reg, manifest):
    scene = run / "cold" / sid
    scene.mkdir(parents=True)
    output = scene / "payload"
    output.mkdir()
    argv = base._command(WORKER, APP, run / "cold_job.json", output, scene=run / "public" / sid)
    code = error = wall = None
    with (scene / "worker.log").open("xb") as log:
        start = time.monotonic()
        deadline = start + BUDGET_S
        try:
            proc = subprocess.run([*argv, str(deadline)], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                  timeout=max(0., deadline - time.monotonic()), check=False)
            code = proc.returncode
            status = "worker_error" if code else "receipt_invalid"
            exit_wall = time.monotonic() - start
            if not code:
                result_file = output / "result.json"
                require({p.name for p in output.iterdir()} == {result_file.name}, "Missing or excess worker output")
                result_sha = digest(result_file)
                result = load(result_file)
                disp = validate_result(run, sid, result, manifest["scenes"][sid], reg["job"])
                # Commit the validated per-scene hash before checking elapsed time. Even a valid
                # tentative commit past the deadline cannot be scored as an on-time candidate.
                write(scene / "verified_commit.json", {"result_sha256": result_sha, "disposition": disp})
                wall = time.monotonic() - start
                status = disp if wall < BUDGET_S else "wall_timeout"
        except subprocess.TimeoutExpired:
            exit_wall = time.monotonic() - start
            status = "wall_timeout"
        except (ValueError, RuntimeError, OSError, TypeError, KeyError, IndexError) as exc:
            exit_wall = time.monotonic() - start
            status, error = "receipt_invalid", str(exc)
    artifacts = {p.name: digest(p) for p in sorted(output.iterdir())}
    require(set(artifacts) <= {"result.json", "result.pending"}, "Unexpected worker artifact; batch invalid")
    terminal = {"opaque_id": sid, "status": status, "returncode": code, "process_wall_s": exit_wall,
                "validated_commit_wall_s": wall, "error": error, "payload_sha256": artifacts}
    write(scene / "terminal.json", terminal)
    print(f"{sid}: {status}; process={exit_wall:.3f}s; validated commit={wall}", flush=True)
    return terminal


def predicted_paths(run, reg):
    ids = roster(reg)
    require({p.name for p in (run / "cold").iterdir()} == set(ids), "Incomplete cold-terminal roster")
    paths = ["launch.json", "cold_job.json", "public_manifest.json", "public_frozen.json", "generation_audit.json"]
    for sid in ids:
        path = run / "cold" / sid
        files = {p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file() or p.is_symlink()}
        require({"worker.log", "terminal.json"} <= files <= {"worker.log", "terminal.json", "verified_commit.json",
                                                             "payload/result.json", "payload/result.pending"}, "Unexpected cold run file")
        paths.extend(f"cold/{sid}/{p}" for p in sorted(files))
    return paths


def verify_predictions(run, reg):
    lock = verify_lock(run, LOCK, predicted_paths(run, reg))
    m, _ = check_public(run, reg)
    require(load(run / "cold_job.json") == reg["job"], "Frozen cold job changed")
    rows = []
    for sid in roster(reg):
        scene = run / "cold" / sid
        term = load(scene / "terminal.json")
        require(term["opaque_id"] == sid and term["status"] in {"solved", "refused", "solver_timeout", "wall_timeout"},
                "Cold execution/receipt invalid; no scoring")
        files = term["payload_sha256"]
        require(set(files) == {p.name for p in (scene / "payload").iterdir()}, "Cold terminal manifest incomplete")
        check_hashes(scene / "payload", files)
        r = None
        if (scene / "verified_commit.json").exists():
            commit = load(scene / "verified_commit.json")
            require(files == {"result.json": commit["result_sha256"]} and term["returncode"] == 0 and
                    term["validated_commit_wall_s"] >= term["process_wall_s"] >= 0, "Inconsistent cold commit")
            r = load(scene / "payload/result.json")
            status = validate_result(run, sid, r, m["scenes"][sid], reg["job"])
            require(status == commit["disposition"] and term["status"] ==
                    (status if term["validated_commit_wall_s"] < BUDGET_S else "wall_timeout"), "Cold deadline or outcome not reproducible")
        else:
            require(term["status"] == "wall_timeout" and term["returncode"] is None and term["validated_commit_wall_s"] is None,
                    "Missing validated cold commit")
        rows.append((term, r))
    require(digest(run / LOCK) == lock, "Prediction lock changed before evaluation")
    return m, lock, rows


def score_locked(run, reg):
    m, lock, rows = verify_predictions(run, reg)
    qa = load(run / "generation_audit.json")
    require(qa["status"] == "FULL_FRAME_DEV_EXPORT_VALIDATED" and qa["release_authorized"] is False, "Generation QA not accepted")
    check_hashes(run / "evaluation_only", qa["private_sha256"])
    summary = []
    for (term, result), registered in zip(rows, reg["development"]["scenes"], strict=True):
        sid = term["opaque_id"]
        require(digest(run / LOCK) == lock, "Prediction lock changed before private scoring")
        truth, _ = read_truth(run, sid, registered, m)
        track = result["tracking"] if result is not None else None
        tracks = {s: track["variants"][0]["tracking"][s]["tracks"] if track else [] for s in ("A", "B")}
        # Only an on-time, independently validated result can supply scoring edges.
        pred = result["prediction"] if term["status"] == "solved" else None
        admission = bool(result and result["admission"]["admitted"])
        ids = {s: {r["track_id"] for r in tracks[s]} for s in ("A", "B")}
        score = score_scene(frames=track["frames"] if track else [], tracks=tracks, selected_exposures=PAIRS if track else [],
                            truth=truth, threshold=5., admitted=admission if track else False, prediction=pred, frozen_ids=ids)
        summary.append({"opaque_id": sid, "terminal": term["status"], "admitted": admission,
                        "reasons": result["admission"]["reasons"] if result else [], "score": score})
    on_time = all(t["status"] in {"refused", "solved"} for t, _ in rows)
    cold_ok = on_time and any(t["status"] == "solved" for t, _ in rows)
    return {"status": "DEV_FULL_CHAIN_VALIDATED_NO_RELEASE" if cold_ok else "DEV_FULL_CHAIN_LIMITATION_NO_RELEASE",
            "role": "dev_only", "release_authorized": False, "prediction_lock_sha256": lock, "sequence_denominator": len(rows),
            "all_scenes_completed_under_budget": on_time,
            "solver_completed": sum(t["status"] == "solved" for t, _ in rows),
            "scene_exact": sum(r["score"]["scene_exact"] for r in summary), "confirmed": 0, "scenes": summary}


def run_once(reg):
    require(bool(os.environ.get("STY")), "Use a named screen for the full-frame development run")
    base._fresh_run_path(RUN, ROOT / "data/v4_1_full_dev")
    require(shutil.disk_usage(RUN.parent.parent).free >= 2**30, "Need 1 GiB of free development space")
    RUN.parent.mkdir(exist_ok=True)
    RUN.mkdir(mode=0o700)
    write(RUN / "launch.json", {"host_namespaces": namespace_ids(), "screen_session": os.environ["STY"], "environment": versions()})
    stage = RUN / "render_stage"
    stage.mkdir(mode=0o700)
    snap = base._snapshot(stage, {"artifact_sha256": reg["source_sha256"]})
    job, out = stage / "private_job.json", stage / "out"
    out.mkdir(mode=0o700)
    write(job, {"legacy": reg["legacy"], "development": reg["development"]})
    print("Reconstructing legacy control states and rendering two already-used full-frame dev fixtures", flush=True)
    base._invoke(base._command(RENDER, RENDER_APP, job, out, snapshot=snap), RUN / "render.log", RENDER_S)
    for name in ("public", "evaluation_only"):
        (out / name).rename(RUN / name)
    out.rmdir()
    m = public_manifest(RUN, reg)
    write(RUN / "public_manifest.json", m)
    probe_job = RUN / "probe_job.json"
    write(probe_job, {"window": reg["development"]["window"], "address_space_bytes": MEMORY_BYTES})
    for sid in roster(reg):
        folder = RUN / "probes" / sid
        folder.mkdir(parents=True)
        with TemporaryDirectory(prefix=".probe-", dir=folder) as temp:
            output = Path(temp)
            base._invoke(base._command(base.PROBE, base.PROBE_APP, probe_job, output, scene=RUN / "public" / sid), folder / "worker.log", 20)
            require({p.name for p in output.iterdir()} == {"probe.json"}, "Unexpected public probe output")
            (output / "probe.json").rename(folder / "probe.json")
    freeze(RUN, "public_frozen.json", probe_paths(reg))
    write(RUN / "generation_audit.json", generation_audit(RUN, reg))
    print("Full-frame dev export + shared orbit audit passed. Starting one cold candidate-only run per family.", flush=True)
    write(RUN / "cold_job.json", reg["job"])
    for sid in roster(reg):
        term = run_scene(RUN, sid, reg, m)
        require(term["status"] not in ("worker_error", "receipt_invalid"), f"Cold dev execution failed: {sid}")
    freeze(RUN, LOCK, predicted_paths(RUN, reg))
    print("Predictions and terminal states locked; replaying isolated dev score.", flush=True)
    start = time.monotonic()
    result = score_locked(RUN, reg)
    write(RUN / "evaluation.json", result)
    write(RUN / "evaluation_timing.json", {"after_prediction_lock_wall_s": time.monotonic() - start})
    print(result["status"], f"solved={result['solver_completed']}; exact={result['scene_exact']}/{len(m['roster'])}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("prepare", "run", "verify"))
    step = p.parse_args().step
    if step == "prepare":
        base._fresh_run_path(RUN, ROOT / "data/v4_1_full_dev")
        old_umask = os.umask(0o077)
        try:
            write(REG, registration())
        finally:
            os.umask(old_umask)
        print(f"Frozen dev-only registration: {rel(REG)}")
    elif step == "run":
        reg = require_registered()
        base._fresh_run_path(RUN, ROOT / "data/v4_1_full_dev")
        try:
            run_once(reg)
        except (ValueError, OSError, TypeError, KeyError, RuntimeError, subprocess.TimeoutExpired) as exc:
            if (RUN / "launch.json").is_file() and not isinstance(exc, FileExistsError):
                write(RUN / "failure.json", {"status": "DEV_FULL_FRAME_FAILED_NO_RELEASE", "release_authorized": False, "error": str(exc)})
            raise
    else:
        reg = require_registered()
        require(load(RUN / "generation_audit.json") == generation_audit(RUN, reg), "Read-only generation audit differs")
        require(load(RUN / "evaluation.json") == score_locked(RUN, reg), "Read-only scoring replay differs")
        print("Read-only full-frame export, track lineage, prediction lock and scoring replay verified")


if __name__ == "__main__":
    main()
