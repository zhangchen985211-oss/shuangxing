"""Prepare, run once, and verify two isolated v4.1 development fixtures."""

import argparse
from hashlib import sha256
import importlib.metadata
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np

from dualstar.io.v4_reader import PUBLIC_FILES, read_public_sequence, sequence_id
from v4_1_dev_evaluate import evaluate_scene
from v4_1_dev_family import POLICY, audit_families, signature
from v4_1_dev_public_probe import pair, public_arrays
from v4_candidate_artifacts import ROOT, check_hashes, digest, load, require, write
from v4_f0_worker import NAMESPACES, READ_ONLY, THREAD_ENV, namespace_ids

KIND = "v4_1_dev_preflight_v1"
RUN_ID = "20261120_v4_1_dev_preflight_v1"
CONFIG = ROOT / "configs/v4_1_dev_preflight_v1.json"
REG = ROOT / "reports" / f"{RUN_ID}_registration.json"
RUN = ROOT / "data/v4_1_dev_preflight" / RUN_ID
LEGACY = ROOT / "双星视觉目标匹配方案/交付/双星研究数据集_v4"
LEGACY_FILES = ("design.py", "orbit_core.py", "legacy_geometry.py", "generate.py")
LEGACY_FINGERPRINT = "d7832a5212f81a0f9126bdaa55b809a233294c8cc299185402f7153ae987985f"
COMMON_APP = ("scripts/v4_candidate_artifacts.py", "dualstar_assoc/dualstar/__init__.py",
              "dualstar_assoc/dualstar/io/__init__.py", "dualstar_assoc/dualstar/io/v4_reader.py")
PROBE = "scripts/v4_1_dev_public_probe.py"
RENDER = "scripts/v4_1_dev_render.py"
PROBE_APP = (*COMMON_APP, PROBE, "scripts/v4_f0_worker.py", "dualstar_assoc/dualstar/f0.py")
RENDER_APP = (*COMMON_APP, RENDER, "scripts/v4_1_dev_family.py")
SOURCES = (*dict.fromkeys((*PROBE_APP, *RENDER_APP)), "scripts/v4_1_dev_evaluate.py", "scripts/run_v4_1_dev_preflight.py",
           "scripts/run_v4_1_dev_preflight_screen.sh", "dualstar_assoc/dualstar/evaluation/v4_candidate_metrics.py",
           "dualstar_assoc/dualstar/search/assignment.py", "dualstar_assoc/tests/test_v4_1_dev_preflight.py",
           "docs/审查附件/v4.1独立开发预验收规格_v1.0.md")
LOCK_NAME = "public_probe_frozen.json"
SYSTEM_RO = ("/usr", "/lib", "/lib64")
AS_BYTES = 2**31


def _fresh_run_path(path, root):
    if not path.is_absolute() or path.resolve() != path or path.parent != root or not re.fullmatch(r"[a-zA-Z0-9_-]+", path.name):
        raise ValueError("Preflight requires a canonical path directly under the dedicated development directory")
    if os.path.lexists(path):
        raise FileExistsError(f"Preflight output already exists; no overwrite: {path}")


def _versions():
    return {"python": sys.version.split()[0], "executable": sys.executable,
            **{p: importlib.metadata.version(p) for p in ("numpy", "scipy", "Pillow", "threadpoolctl")}}


def _config():
    d = load(CONFIG)
    fixed = {"kind": KIND, "run_id": RUN_ID, "role": "dev_only", "release_authorized": False,
             "seed_namespace": "shuangxing/v4.1/dev-preflight/v1", "original_exposure_times_s": [44., 60., 76.],
             "window": {"center_s": 60., "duration_s": 32., "k": 2, "target_tolerance_s": 1., "sync_tolerance_s": .05},
             "worker_address_space_bytes": AS_BYTES, "render_timeout_s": 90, "probe_timeout_s": 20}
    require(set(d) == {*fixed, "master_seed", "scenes"} and all(d[k] == v for k, v in fixed.items())
            and d["release_authorized"] is False and type(d["master_seed"]) is int and 2**95 <= d["master_seed"] < 2**96,
            "Only the registered development preflight is allowed")
    require(len(d["scenes"]) == 2, "Expected exactly two development families")
    for row, fid, n in zip(d["scenes"], (500, 501), (6, 8), strict=True):
        require(set(row) == {"opaque_id", "family_id", "profile_index", "target_count"}
                and (row["family_id"], row["profile_index"], row["target_count"]) == (fid, 0, n)
                and sequence_id(row["opaque_id"]) >= "S6000", "Changed family, control profile or anonymous ID")
    require(len({r["opaque_id"] for r in d["scenes"]}) == 2, "Duplicate anonymous scene ID")
    return d


def _legacy():
    """Inspect hashes and the old metadata only; never open image or truth payloads."""
    rels = [f"src/{n}" for n in LEGACY_FILES] + ["configs/manifest.json", "reports/environment.json",
                                               "reports/release_inventory.json", "requirements-lock.txt"]
    paths = {name: LEGACY / name for name in rels}
    files = {p.relative_to(ROOT).as_posix(): digest(p) for p in paths.values()}
    inventory = load(paths["reports/release_inventory.json"])["files"]
    family = load(paths["configs/manifest.json"])
    env = load(paths["reports/environment.json"])
    fingerprint = sha256()
    for n in LEGACY_FILES:
        name = f"src/{n}"
        file = paths[name]
        require(inventory[name] == {"bytes": file.stat().st_size, "sha256": files[file.relative_to(ROOT).as_posix()]},
                f"Legacy release inventory differs: {n}")
        fingerprint.update(n.encode())
        fingerprint.update(file.read_bytes())
    ids = sorted({r["family_id"] for r in family["sequences"]})
    seq = {sequence_id(r["sequence_id"]) for r in family["sequences"]}
    # This is a catalog integrity check, not an assignment or use of old holdout rows.
    by_profile = {(r["family_id"], r["profile_index"]) for r in family["sequences"]}
    require(fingerprint.hexdigest() == env["generator_sha256"] == LEGACY_FINGERPRINT
            and family["version"] == "4.0.0-research" and family["master_seed"] == 20261101
            and ids == list(range(50)) and len(family["sequences"]) == len(seq) == 400
            and by_profile == {(i, j) for i in ids for j in range(8)}, "Frozen v4 source fingerprint or family catalog differs")
    return {"version": family["version"], "master_seed": family["master_seed"], "family_ids": ids,
            "generator_sha256": fingerprint.hexdigest(), "original_environment": env["packages"],
            "metadata_only": True}, files, seq


def registration_contents():
    dev = _config()
    old, legacy_sources, old_ids = _legacy()
    require(not {r["opaque_id"] for r in dev["scenes"]} & old_ids, "Anonymous ID overlaps old v4")
    require(Path(sys.prefix).name == "shuangxing", "Run in the existing shuangxing environment")
    sources = {rel: digest(ROOT / rel) for rel in SOURCES}
    require(all(Path(x).is_file() for x in ("/usr/bin/bwrap", "/usr/bin/prlimit")), "Isolation or address-space limit unavailable")
    return {"kind": KIND, "development": dev, "legacy": old, "output_root": RUN.relative_to(ROOT).as_posix(),
            "configuration_sha256": digest(CONFIG), "artifact_sha256": {**legacy_sources, **sources}, "runtime": _versions(),
            "boundaries": {"render": "legacy_code_snapshot_read_only_no_data_mount", "probe": "one_scene_three_public_files_only",
                           "old_images_or_truth_used": False, "legacy_writer_used": False, "association_or_scoring": False,
                           "calibration_or_formal_release": False}, "duplicate_check": POLICY}


def _registration():
    reg = load(REG)
    require(reg == registration_contents(), "Registered source, config, runtime or metadata changed")
    return reg


def _snapshot(stage, reg):
    directory = stage / "legacy_source"
    directory.mkdir()
    for n in LEGACY_FILES:
        source = LEGACY / "src" / n
        target = directory / n
        with target.open("xb") as stream:
            stream.write(source.read_bytes())
        require(digest(target) == reg["artifact_sha256"][source.relative_to(ROOT).as_posix()], "Frozen source snapshot differs")
        target.chmod(0o444)
    return directory


def _command(script, code, job, output, *, snapshot=None, scene=None):
    argv = ["/usr/bin/bwrap", "--die-with-parent", "--new-session", "--unshare-all", "--unshare-user", "--cap-drop", "ALL", "--clearenv"]
    mounts = [(p, p) for p in SYSTEM_RO] + [(Path(sys.prefix).resolve(), "/runtime"), (job, "/config.json")]
    mounts.extend((ROOT / rel, f"/app/{rel}") for rel in code)
    if snapshot is not None:
        mounts.extend((snapshot / n, f"/legacy/src/{n}") for n in LEGACY_FILES)
    else:
        require(scene is not None, "Expected a single public input")
        mounts.append((scene, f"/input/{sequence_id(scene.name)}"))
    for a, b in mounts:
        argv += ["--ro-bind", str(a), b]
    argv += ["--bind", str(output), "/output", "--tmpfs", "/tmp", "--proc", "/proc", "--dev", "/dev",
             "--remount-ro", "/", "--chdir", "/app"]
    env = {"PATH": "/runtime/bin:/usr/bin", "PYTHONPATH": "/app/dualstar_assoc" + (":/legacy/src" if snapshot else ""),
           "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1", **dict.fromkeys(THREAD_ENV, "1")}
    for k, v in env.items():
        argv += ["--setenv", k, v]
    python = Path(sys.executable).relative_to(sys.prefix)
    return argv + ["/usr/bin/prlimit", f"--as={AS_BYTES}:{AS_BYTES}", "--", f"/runtime/{python}", f"/app/{script}"] + ([scene.name] if scene else [])


def _invoke(argv, log, timeout):
    with log.open("xb") as out:
        proc = subprocess.run(argv, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, timeout=timeout, check=False)
    require(proc.returncode == 0, f"Isolated subprocess failed; see {log}")


def _expected_pairs(dev):
    ts = dev["original_exposure_times_s"]
    return [{"target_s": ts[i], "frame_a": i, "frame_b": i, "time_a_s": ts[i], "time_b_s": ts[i]} for i in (0, len(ts) - 1)]


def _public_manifest(root, dev):
    ids = [r["opaque_id"] for r in dev["scenes"]]
    require(not root.is_symlink() and {p.name for p in root.iterdir()} == set(ids), "Wrong anonymous public roster")
    rows, files = {}, {}
    for sid in ids:
        sequence = read_public_sequence(root, sid)
        require(all(getattr(sequence, side).timestamps_s.tolist() == dev["original_exposure_times_s"] for side in ("a", "b")),
                "Public exposure times differ")
        actual = pair(sequence, dev["window"])
        require(actual == _expected_pairs(dev), "Did not select the original registered exposures")
        rows[sid] = {"arrays": public_arrays(sequence), "pairs": actual}
        for name in sorted(PUBLIC_FILES):
            rel = f"{sid}/algorithm_input/{name}"
            files[rel] = digest(root / rel)
    return {"kind": "v4_1_dev_public_manifest_v1", "role": "dev_only", "release_authorized": False,
            "opaque_ids": ids, "public_file_sha256": files, "scenes": rows}


def _check_probe(row, expected, sid, host, job_sha):
    iso = row["isolation"]
    mounts = {p: set(opts.split(",")) for p, opts in iso["mounts"]}
    ro = {"/", "/config.json", "/runtime", *SYSTEM_RO, *(f"/app/{f}" for f in PROBE_APP), f"/input/{sid}"}
    rw = {"/dev", "/proc", "/tmp", "/output"}
    require(row["opaque_id"] == sid and row["config_sha256"] == job_sha and row["address_space_limits"] == [AS_BYTES] * 2
            and row["thread_counts"] and set(row["thread_counts"]) == {1} and row["arrays"] == expected["arrays"]
            and row["pairs"] == expected["pairs"], f"Public worker results or resource limits differ: {sid}")
    require(iso["backend"] == "bwrap_unshare_all" and iso["read_only"] == dict.fromkeys(READ_ONLY, True)
            and iso["writable"] == {"/output": True, "/tmp": True}
            and iso["unavailable"] == dict.fromkeys(("/home/DATA", "/eval", f"/input/{sid}/evaluation_only"), True)
            and iso["thread_environment"] == dict.fromkeys(THREAD_ENV, "1")
            and set(host) == set(iso["namespaces"]) == set(NAMESPACES)
            and all(host[k] != iso["namespaces"][k] for k in NAMESPACES)
            and len(mounts) == len(iso["mounts"]) and ro | rw <= mounts.keys()
            and all("ro" in mounts[p] and "rw" not in mounts[p] for p in ro)
            and all("rw" in mounts[p] and "ro" not in mounts[p] for p in rw)
            and all(p in ro | rw or p.startswith("/dev/") for p in mounts), f"Unexpected public probe mounts or namespace: {sid}")


def _freeze(run, reg):
    dev = reg["development"]
    sids = [r["opaque_id"] for r in dev["scenes"]]
    paths = ("public_manifest.json", "probe_job.json", "launch.json",
             *(f"worker/{sid}/{name}" for sid in sids for name in ("worker.log", "probe.json")))
    write(run / LOCK_NAME, {"roster": sids, "registration_sha256": digest(REG),
                            "public_outputs_sha256": {name: digest(run / name) for name in paths}})


def verify_public(run, reg):
    """Return a validated public snapshot without reading any evaluation files."""
    doc = load(run / LOCK_NAME)
    lock_sha = digest(run / LOCK_NAME)
    m = _public_manifest(run / "public", reg["development"])
    ids = m["opaque_ids"]
    require(doc["roster"] == ids and doc["registration_sha256"] == digest(REG)
            and set(doc["public_outputs_sha256"]) == {"public_manifest.json", "probe_job.json", "launch.json",
                *(f"worker/{sid}/{n}" for sid in ids for n in ("probe.json", "worker.log"))}, "Wrong or incomplete public lock")
    check_hashes(run, doc["public_outputs_sha256"])
    check_hashes(run / "public", m["public_file_sha256"])
    require(m == load(run / "public_manifest.json") and {p.name for p in (run / "worker").iterdir()} == set(ids)
            and load(run / "probe_job.json") == {"window": reg["development"]["window"], "address_space_bytes": AS_BYTES},
            "Public files or probe job changed")
    host = load(run / "launch.json")["host_namespaces"]
    for sid in ids:
        folder = run / "worker" / sid
        require({p.name for p in folder.iterdir()} == {"worker.log", "probe.json"}, "Unexpected public worker artifact")
        _check_probe(load(folder / "probe.json"), m["scenes"][sid], sid, host, digest(run / "probe_job.json"))
    require(digest(run / LOCK_NAME) == lock_sha, "Public lock changed during verification")
    return m, lock_sha


def _audit(run, reg):
    m, sha = verify_public(run, reg)

    def open_lock():
        require(digest(run / LOCK_NAME) == sha, "Public lock changed before evaluation-only access")
        check_hashes(run / "public", m["public_file_sha256"])

    open_lock()  # No evaluation-only paths are read before this point.
    private = run / "evaluation_only"
    render_path = private / "renderer.json"
    render_sha = digest(render_path)
    render = load(render_path)
    provenance = private / "family_provenance.json"
    require(digest(provenance) == render["family_provenance_sha256"], "Family provenance hash differs")
    family_sha = digest(provenance)
    family = load(provenance)
    dev = reg["development"]
    old, new = family["legacy_reconstructed"], family["development"]
    require([r["family_id"] for r in old] == reg["legacy"]["family_ids"] and all(r["namespace"] == "legacy_v4_reconstructed" for r in old)
            and [r["family_id"] for r in new] == [r["family_id"] for r in dev["scenes"]]
            and all(r["namespace"] == dev["seed_namespace"] for r in new), "Unexpected private lineage roster")
    for rows, master in ((old, reg["legacy"]["master_seed"]), (new, dev["master_seed"])):
        for row in rows:
            require(signature(row["reference_state"], row["target_states"])["state_sha256"] == row["state_sha256"]
                    and np.random.SeedSequence([master, row["family_id"], 0, 0]).generate_state(1)[0] == row["base_seed"],
                    "Private base seed or state signature did not replay")
    result = audit_families(old, new)
    require(result == family["comparison"] and not result["conflicts"], "Family comparison did not replay")
    ids = m["opaque_ids"]
    require({p.name for p in private.iterdir()} == {"renderer.json", "family_provenance.json", *ids}
            and set(render["rows"]) == set(ids) and render["development_master_seed"] == dev["master_seed"]
            and render["address_space_limits"] == [AS_BYTES] * 2 and set(render["thread_counts"]) == {1}, "Private render manifest changed")
    rows = []
    for r, parent in zip(dev["scenes"], new, strict=True):
        sid, fid = r["opaque_id"], r["family_id"]
        row = render["rows"][sid]
        seeds = {side: {label: int(np.random.SeedSequence([dev["master_seed"], fid, 0, stream]).generate_state(1)[0])
                        for label, stream in (("noise", noise), ("truth_local_id", local))}
                 for side, noise, local in (("A", 11, 21), ("B", 12, 22))}
        require(row["family_id"] == fid and row["profile_index"] == 0 and row["role"] == "dev_only"
                and row["base_seed"] == parent["base_seed"] and row["seeds"] == seeds
                and set(row["truth_files"]) == {"A_truth.npz", "B_truth.npz"}
                and {p.name for p in (private / sid).iterdir()} == set(row["truth_files"]), "Per-scene private lineage changed")
        seq = read_public_sequence(run / "public", sid)
        rows.append(evaluate_scene(run, sid, seq, dev, {**row, "target_count": r["target_count"]}, m["scenes"][sid], open_lock))
    require(verify_public(run, reg) == (m, sha) and digest(render_path) == render_sha and digest(provenance) == family_sha,
            "Artifacts changed during private validation")
    return {"status": "DEV_PREFLIGHT_PASSED_NO_RELEASE", "role": "dev_only", "release_authorized": False,
            "registration_sha256": digest(REG), "public_lock_sha256": sha, "renderer_manifest_sha256": render_sha,
            "family_provenance_sha256": family_sha, "family_check": result, "all_public_probes_isolated": True,
            "old_scene_payloads_accessed": False, "association_executed": False, "formal_splits_created": False, "scenes": rows}


def run_once(reg):
    _fresh_run_path(RUN, ROOT / "data/v4_1_dev_preflight")
    require(bool(os.environ.get("STY")), "Use a named screen for this run")
    RUN.parent.mkdir(exist_ok=True)
    RUN.mkdir(mode=0o700)
    dev = reg["development"]
    write(RUN / "launch.json", {"host_namespaces": namespace_ids(), "screen_session": os.environ.get("STY"), "runtime": _versions()})
    require(shutil.disk_usage(RUN).free >= 2**30, "Preflight requires at least 1 GiB free")
    # Preserve committed and partial failure evidence in the unique run root;
    # never retry or replace a family after looking at the smoke-test result.
    stage = RUN / "render_staging"
    stage.mkdir(mode=0o700)
    snapshot = _snapshot(stage, reg)
    output = stage / "render_out"
    output.mkdir(mode=0o700)
    job = stage / "job.json"
    write(job, {"development": dev, "legacy": reg["legacy"]})
    print("Rendering two development fixtures from frozen source", flush=True)
    _invoke(_command(RENDER, RENDER_APP, job, output, snapshot=snapshot), RUN / "render.log", dev["render_timeout_s"])
    for name in ("public", "evaluation_only"):
        (output / name).rename(RUN / name)
    output.rmdir()
    public = RUN / "public"
    m = _public_manifest(public, dev)
    write(RUN / "public_manifest.json", m)
    job = RUN / "probe_job.json"
    write(job, {"window": dev["window"], "address_space_bytes": AS_BYTES})
    for sid in m["opaque_ids"]:
        folder = RUN / "worker" / sid
        folder.mkdir(parents=True)
        # The worker's writable output does not include the supervisor's log.
        with TemporaryDirectory(prefix=".probe_", dir=folder) as stage:
            out = Path(stage)
            _invoke(_command(PROBE, PROBE_APP, job, out, scene=public / sid), folder / "worker.log", dev["probe_timeout_s"])
            require({p.name for p in out.iterdir()} == {"probe.json"}, "Unexpected worker output")
            (out / "probe.json").rename(folder / "probe.json")
        print(f"{sid}: public probe completed", flush=True)
    _freeze(RUN, reg)
    print("Public inputs and probe receipts locked; starting development-only private schema verification", flush=True)
    result = _audit(RUN, reg)
    write(RUN / "audit.json", result)
    print(result["status"], len(result["scenes"]), "development fixtures", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("prepare", "run", "verify"))
    args = p.parse_args()
    if args.step == "prepare":
        _fresh_run_path(RUN, ROOT / "data/v4_1_dev_preflight")
        write(REG, registration_contents())
        print("Prerecorded two development families; no rendering requested")
    elif args.step == "run":
        start = time.monotonic()
        _fresh_run_path(RUN, ROOT / "data/v4_1_dev_preflight")
        reg = _registration()
        try:
            run_once(reg)
        except (ValueError, OSError, KeyError, TypeError, subprocess.TimeoutExpired) as exc:
            # Only mark a newly opened, incomplete run; never edit old receipts.
            if RUN.is_dir() and (RUN / "launch.json").is_file() and not isinstance(exc, FileExistsError) and not (RUN / "audit.json").exists():
                write(RUN / "failure.json", {"status": "DEV_PREFLIGHT_FAILED_NO_RELEASE", "release_authorized": False,
                                             "error": str(exc)})
            raise
        print(f"Run elapsed: {time.monotonic()-start:.3f} s")
    else:
        reg = _registration()
        require(load(RUN / "audit.json") == _audit(RUN, reg), "Read-only audit replay differs")
        print("Read-only public lock, family signatures and private schema replay verified")


if __name__ == "__main__":
    main()
