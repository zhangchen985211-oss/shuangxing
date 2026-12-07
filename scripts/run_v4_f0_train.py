"""Materialize, register, run and audit the v4 train-only F0 diagnostic."""

import argparse
from collections import Counter
import csv
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from dualstar.f0 import F0Config
from dualstar.io.v4_reader import PUBLIC_FILES, read_public_sequence, sequence_id
from v4_f0_worker import (NAMESPACES, READ_ONLY, THREAD_ENV, exposure_digest, file_sha256,
                          namespace_ids, pair_windows, write_json)


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "双星视觉目标匹配方案/交付/双星研究数据集_v4"
VIEW = ROOT / "data/v4/public"
SPLITS = "configs/splits.json"
CATALOG = "reports/sequence_catalog.csv"
WORKER = "scripts/v4_f0_worker.py"
MODULES = ("dualstar/__init__.py", "dualstar/f0.py", "dualstar/io/__init__.py", "dualstar/io/v4_reader.py")
CODE = [*(f"dualstar_assoc/{p}" for p in MODULES), WORKER,
        "scripts/run_v4_f0_train.py", "dualstar_assoc/tests/test_v4_f0.py"]
RUN_KIND = "v4_train_control_f0_cpu_v1"
TIMEOUT_S = 60
SCOPE = {"truth_scoring": False, "tracking": False, "cross_camera_association": False,
         "calibration": False, "validation_test_images": False, "threshold_selection": False}


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def train_roster(source):
    splits = load(source / SPLITS)
    if splits.keys() != {"train", "validation", "test"} or any(not isinstance(v, list) for v in splits.values()):
        raise ValueError("Invalid v4 split schema")
    declared = {sequence_id(sid): split for split, ids in splits.items() for sid in ids}
    if len(declared) != sum(map(len, splits.values())):
        raise ValueError("Duplicate or overlapping v4 split IDs")
    roster = {}
    seen = set()
    seen_family = set()
    with (source / CATALOG).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            sid = sequence_id(row["sequence_id"])
            if sid in seen or declared.get(sid) != row["split"]:
                raise ValueError("v4 catalog/splits mismatch")
            seen.add(sid)
            if declared[sid] == "train" and row["profile"] == "control" and row["target_count"] in ("6", "8"):
                if row["family_id"] in seen_family:
                    raise ValueError("Expected one eligible control per v4 family")
                seen_family.add(row["family_id"])
                roster[sid] = int(row["target_count"])
    if seen != declared.keys() or Counter(roster.values()) != {6: 5, 8: 7}:
        raise ValueError("v4 train control roster differs from plan; no images were selected")
    return dict(sorted(roster.items()))


def config():
    f0 = asdict(F0Config())
    f0["thresholds"] = list(f0["thresholds"])
    return {"center_s": 60., "durations_s": [8., 16., 32., 64.], "epochs": [2, 3],
            "primary_duration_s": 32., "target_tolerance_s": 1., "sync_tolerance_s": .05,
            "f0": f0}


def public_manifest_path(registration):
    return registration.with_suffix(".public.sha256")


def arrays(sequence):
    return {name: exposure_digest(exposures) for name, exposures in (("A", sequence.a), ("B", sequence.b))}


def public_paths(roster):
    return sorted(f"{sid}/algorithm_input/{filename}" for sid in roster for filename in PUBLIC_FILES)


def verify_view(view, roster, expected, *, verify_source=True):
    if view.is_symlink() or not view.is_dir() or {p.name for p in view.iterdir()} != roster.keys() or set(expected) != set(public_paths(roster)):
        raise ValueError("Unexpected v4 public view roster or manifest")
    # Check directories before bwrap can resolve them as host mount sources.
    for sid in roster:
        scene = view / sid
        for directory, members in ((scene, {"algorithm_input"}), (scene / "algorithm_input", PUBLIC_FILES)):
            if directory.is_symlink() or not directory.is_dir() or {p.name for p in directory.iterdir()} != members:
                raise ValueError(f"Unexpected v4 public directory: {directory.relative_to(view)}")
    for rel, digest in expected.items():
        path = view / rel
        if path.is_symlink() or not path.is_file() or file_sha256(path) != digest:
            raise ValueError(f"Materialized file digest mismatch: {rel}")
        if verify_source and file_sha256(SOURCE / "data" / rel) != digest:
            raise ValueError(f"Source file digest mismatch: {rel}")


def prepare(registration):
    manifest = public_manifest_path(registration)
    if any(os.path.lexists(p) for p in (VIEW, registration, manifest)):
        raise FileExistsError("v4 preparation requires a new public view and registration")
    roster = train_roster(SOURCE)
    code = {rel: file_sha256(ROOT / rel) for rel in CODE}
    roster_files = {rel: file_sha256(SOURCE / rel) for rel in (SPLITS, CATALOG)}
    VIEW.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix=".materialize_", dir=VIEW.parent) as temp:
        stage = Path(temp) / "public"
        expected = {}
        for rel in public_paths(roster):
            source = SOURCE / "data" / rel
            target = stage / rel
            if source.is_symlink() or not source.is_file():
                raise ValueError(f"Missing regular public source: {rel}")
            target.parent.mkdir(parents=True, exist_ok=True)
            expected[rel] = file_sha256(source)
            shutil.copyfile(source, target)
            target.chmod(0o444)
        verify_view(stage, roster, expected, verify_source=False)
        pixels = {sid: arrays(read_public_sequence(stage, sid)) for sid in roster}
        stage.rename(VIEW)
    with manifest.open("x", encoding="ascii") as stream:
        for rel, digest in expected.items():
            stream.write(f"{digest}  {rel}\n")
    write_json(registration, {
        "kind": RUN_KIND, "declared_role": "train_only_development", "selection": "all train/control N=6 or 8",
        "roster": roster, "roster_source_sha256": roster_files, "code_sha256": code, "configuration": config(),
        "wall_timeout_seconds_per_sequence": TIMEOUT_S, "isolation": "bwrap_required",
        "public_file_sha256": expected, "public_manifest_sha256": file_sha256(manifest), "public_arrays": pixels,
        "pairing_policy": "complete_window_lexicographic_by_max_target_dt_sync_dt_time_a_b_indices_a_b",
        "filter_policy": "unit_sum_gaussian_of_median_subtracted_frame_over_local_patch_mad_or_noise_floor",
        "scope": SCOPE,
    })
    print(f"Registered {len(roster)} train sequences / {len(expected)} public files", flush=True)


def load_registration(path):
    reg = load(path)
    manifest = public_manifest_path(path)
    expected_manifest = "".join(f"{h}  {rel}\n" for rel, h in sorted(reg["public_file_sha256"].items()))
    if (reg["kind"] != RUN_KIND or reg["configuration"] != config() or reg["isolation"] != "bwrap_required"
            or reg["scope"] != SCOPE
            or reg["wall_timeout_seconds_per_sequence"] != TIMEOUT_S or reg["roster"] != train_roster(SOURCE)
            or reg["roster_source_sha256"] != {p: file_sha256(SOURCE / p) for p in (SPLITS, CATALOG)}
            or reg["code_sha256"] != {p: file_sha256(ROOT / p) for p in CODE}
            or reg["public_manifest_sha256"] != file_sha256(manifest)
            or manifest.read_text(encoding="ascii") != expected_manifest):
        raise ValueError("v4 registration or registered source changed")
    verify_view(VIEW, reg["roster"], reg["public_file_sha256"])
    return reg


def command(bwrap, sid, config_path, output):
    runtime = Path(sys.prefix).resolve()
    python = Path(sys.executable).relative_to(sys.prefix)
    argv = [bwrap, "--die-with-parent", "--new-session", "--unshare-all", "--unshare-user",
            "--cap-drop", "ALL", "--clearenv"]
    for p in ("/usr", "/lib", "/lib64"):
        argv += ["--ro-bind", p, p]
    argv += ["--ro-bind", str(runtime), "/runtime", "--ro-bind", str(config_path), "/config.json",
             "--ro-bind", str(VIEW / sid), f"/input/{sid}", "--bind", str(output), "/output",
             "--ro-bind", str(ROOT / WORKER), f"/app/{WORKER}"]
    for rel in MODULES:
        argv += ["--ro-bind", str(ROOT / "dualstar_assoc" / rel), f"/app/dualstar_assoc/{rel}"]
    argv += ["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--remount-ro", "/", "--chdir", "/app"]
    for key, value in {"PATH": "/runtime/bin:/usr/bin", "PYTHONPATH": "/app/dualstar_assoc",
                       "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1",
                       **dict.fromkeys(THREAD_ENV, "1")}.items():
        argv += ["--setenv", key, value]
    return argv + [f"/runtime/{python}", f"/app/{WORKER}", sid]


def check_result(sid, result, reg, config_sha, host_ns):
    iso = result["isolation"]
    if (result["opaque_id"] != sid or result["config_sha256"] != config_sha
            or iso["backend"] != "bwrap_unshare_all"
            or iso["read_only"] != dict.fromkeys(READ_ONLY, True)
            or iso["writable"] != {"/output": True, "/tmp": True}
            or iso["unavailable"] != dict.fromkeys(("/home/DATA", "/eval", f"/input/{sid}/evaluation_only"), True)
            or iso["thread_environment"] != dict.fromkeys(THREAD_ENV, "1")
            or set(iso["namespaces"]) != set(NAMESPACES)
            or any(iso["namespaces"][key] == host_ns[key] for key in NAMESPACES)
            or not result["thread_pools"] or any(p["num_threads"] != 1 for p in result["thread_pools"])):
        raise ValueError(f"Invalid isolated v4 worker receipt: {sid}")
    sequence = read_public_sequence(VIEW, sid)
    if result["arrays"] != reg["public_arrays"][sid] or result["arrays"] != arrays(sequence):
        raise ValueError(f"Uncompressed pixels or timestamps changed: {sid}")
    cfg = reg["configuration"]
    windows = pair_windows(sequence, cfg)
    if result["windows"] != windows:
        raise ValueError(f"Exposure pairing receipt differs from public input: {sid}")
    wanted = {(cam.upper(), p[f"frame_{cam}"], p[f"time_{cam}_s"]) for w in windows
              if w["duration_s"] == cfg["primary_duration_s"] for p in w["pairs"] for cam in ("a", "b")}
    entries = result["frames"]
    if {(e["camera"], e["frame"], e["timestamp_s"]) for e in entries} != wanted or len(entries) != len(wanted):
        raise ValueError(f"F0 frames differ from selected exposures: {sid}")
    return windows


def frame_stats(entries, thresholds):
    grid = {}
    for level in thresholds:
        selected = [[peak["status"] for peak in e["peaks"] if peak["score"] >= level] for e in entries]
        counts = Counter(status for statuses in selected for status in statuses)
        grid[str(level)] = {"peak_count": sum(counts.values()), "location_status_counts": dict(counts),
                            "frames_with_no_peaks": sum(not statuses for statuses in selected),
                            "frames_with_no_valid_location": sum("ok" not in statuses for statuses in selected)}
    return grid


def audit(run_dir, reg, registration_sha):
    config_path = run_dir / "config.json"
    cfg = reg["configuration"]
    if load(config_path) != cfg:
        raise ValueError("Worker configuration differs from v4 registration")
    config_sha = file_sha256(config_path)
    launch = load(run_dir / "launch.json")
    if launch["registration_sha256"] != registration_sha:
        raise ValueError("Registration hash mismatch")
    rows = []
    paired = Counter({f"{d:g}s/K{k}": 0 for d in cfg["durations_s"] for k in cfg["epochs"]})
    primary = {f"K{k}/{t:g}": Counter() for k in cfg["epochs"] for t in cfg["f0"]["thresholds"]}
    all_frames = []
    for sid, n in reg["roster"].items():
        scene = run_dir / "scenes" / sid
        execution = load(scene / "execution.json")
        result_path = scene / "payload" / "result.json"
        payload = result_path.parent
        members = {p.name for p in payload.iterdir()}
        if (members not in (set(), {"result.json"}) or result_path.is_symlink()
                or execution["result_sha256"] != (file_sha256(result_path) if result_path.is_file() else None)
                or execution["log_sha256"] != file_sha256(scene / "worker.log")):
            raise ValueError(f"Unexpected v4 worker artifacts: {sid}")
        row = {"opaque_id": sid, "design_n": n, **execution}
        rows.append(row)
        if execution["status"] != "complete":
            for counts in primary.values():
                counts["worker_failed"] += 1
            continue
        result = load(result_path)
        windows = check_result(sid, result, reg, config_sha, launch["host_namespaces"])
        frame_map = {(e["camera"], e["frame"]): e for e in result["frames"]}
        for w in windows:
            paired[f"{w['duration_s']:g}s/K{w['k']}"] += w["status"] == "paired"
            if w["duration_s"] != cfg["primary_duration_s"]:
                continue
            for t in cfg["f0"]["thresholds"]:
                if not w["pairs"]:
                    status = "no_complete_pairing"
                elif all(any(p["score"] >= t and p["status"] == "ok" for p in frame_map[cam.upper(), pair[f"frame_{cam}"]]["peaks"])
                         for pair in w["pairs"] for cam in ("a", "b")):
                    status = "all_selected_frames_have_valid_locations"
                else:
                    status = "one_or_more_frames_without_valid_locations"
                primary[f"K{w['k']}/{t:g}"][status] += 1
        all_frames.extend(result["frames"])
        row.update(windows=windows, f0_frame_count=len(result["frames"]), isolation_verified=True,
                   worker_peak_rss_kib=result["worker_peak_rss_kib"], worker_elapsed_s=result["worker_elapsed_s"],
                   versions=result["versions"], frame_grid=frame_stats(result["frames"], cfg["f0"]["thresholds"]))
    return {"kind": RUN_KIND, "registration_sha256": registration_sha, "config_sha256": config_sha,
            "sequence_denominator": len(rows), "pairing_grid_complete": dict(paired), "primary_window_grid": primary,
            "f0_unique_frame_count": len(all_frames), "f0_frame_grid": frame_stats(all_frames, cfg["f0"]["thresholds"]),
            "scope": reg["scope"], "sequences": rows}


def run(registration, run_dir):
    reg = load_registration(registration)
    bwrap = shutil.which("bwrap")
    if not bwrap:
        raise RuntimeError("bwrap is required; there is no unisolated fallback")
    run_dir.mkdir()
    config_path = run_dir / "config.json"
    write_json(config_path, reg["configuration"])
    registration_sha = file_sha256(registration)
    write_json(run_dir / "launch.json", {"registration_sha256": registration_sha, "host_namespaces": namespace_ids()})
    for sid in reg["roster"]:
        directory = run_dir / "scenes" / sid
        output = directory / "payload"
        output.mkdir(parents=True)
        log_path = directory / "worker.log"
        start = time.monotonic()
        with log_path.open("xb") as log:
            try:
                proc = subprocess.run(command(bwrap, sid, config_path, output), stdin=subprocess.DEVNULL,
                                      stdout=log, stderr=subprocess.STDOUT, timeout=TIMEOUT_S, check=False)
                status = "complete" if proc.returncode == 0 else "worker_error"
                code = proc.returncode
            except subprocess.TimeoutExpired:
                status, code = "timeout", None
        result = output / "result.json"
        elapsed = time.monotonic() - start
        write_json(directory / "execution.json", {
            "status": status, "returncode": code, "host_wall_seconds": elapsed, "log_sha256": file_sha256(log_path),
            "result_sha256": file_sha256(result) if result.is_file() else None,
        })
        print(f"{sid} {status} {elapsed:.3f}s", flush=True)
    load_registration(registration)
    summary = audit(run_dir, reg, registration_sha)
    write_json(run_dir / "audit.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "verify"))
    parser.add_argument("registration", type=lambda p: Path(p).absolute())
    parser.add_argument("run_directory", type=lambda p: Path(p).absolute(), nargs="?")
    args = parser.parse_args()
    if (args.action == "prepare") != (args.run_directory is None):
        parser.error("run directory is required for run/verify only")
    if args.action == "prepare":
        prepare(args.registration)
    elif args.action == "run":
        summary = run(args.registration, args.run_directory)
        if any(row["status"] != "complete" for row in summary["sequences"]):
            sys.exit(1)
    else:
        summary = audit(args.run_directory, load_registration(args.registration), file_sha256(args.registration))
        if summary != load(args.run_directory / "audit.json"):
            raise ValueError("v4 audit differs on read-only replay")
        print(f"Replayed {summary['sequence_denominator']} v4 sequences without writes")


if __name__ == "__main__":
    main()
