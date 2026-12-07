"""Post-hoc CLI/lifecycle checks using only placeholder artifacts.

The only project CLI subprocesses are a read-only module-binding probe and a
write-stage invocation with an intentionally invalid screen token. Both run
inside a read-only workspace namespace. The solver and data-generation paths
are never entered.
"""

import hashlib
import os
from pathlib import Path
import stat
import subprocess
import sys

import pytest

import run_v4_c_ua_independent_replication_v4_20261201 as runner
import v4_candidate_artifacts as artifacts
import v4_ua_bridge_pair_generation as bridge


THREAD_ENV = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def _tree_metadata(root):
    """Record directory entries without reading potentially large payloads."""
    root = Path(root)
    if not os.path.lexists(root):
        return {"state": "ABSENT"}
    result = {}
    pending = [root]
    while pending:
        directory = pending.pop()
        info = directory.lstat()
        rel = "." if directory == root else directory.relative_to(root).as_posix()
        result[rel] = ("dir", info.st_mode, info.st_dev, info.st_ino,
                       info.st_mtime_ns, info.st_ctime_ns)
        if not stat.S_ISDIR(info.st_mode):
            continue
        with os.scandir(directory) as entries:
            for entry in entries:
                path = Path(entry.path)
                child = path.lstat()
                child_rel = path.relative_to(root).as_posix()
                if stat.S_ISLNK(child.st_mode):
                    result[child_rel] = ("symlink", os.readlink(path), child.st_dev,
                                         child.st_ino, child.st_mtime_ns, child.st_ctime_ns)
                elif stat.S_ISDIR(child.st_mode):
                    pending.append(path)
                else:
                    result[child_rel] = ("file", child.st_mode, child.st_dev, child.st_ino,
                                         child.st_size, child.st_mtime_ns, child.st_ctime_ns)
    return result


def _frozen_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _sandboxed_cli(step, *, sty=None):
    root = runner.ROOT
    runtime = Path(runner.generation.PY).parent
    command = [
        "bwrap", "--unshare-all", "--die-with-parent", "--clearenv",
        "--ro-bind", "/usr", "/usr",
        "--ro-bind", "/home", "/home",
        "--ro-bind", "/etc", "/etc",
        "--symlink", "usr/bin", "/bin",
        "--symlink", "usr/lib", "/lib",
        "--symlink", "usr/lib64", "/lib64",
        "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
        "--chdir", str(root),
        "--setenv", "PATH", f"{runtime}:/usr/bin",
        "--setenv", "HOME", "/tmp", "--setenv", "TMPDIR", "/tmp",
        "--setenv", "PYTHONPATH", os.pathsep.join((str(root / "scripts"),
                                                        str(root / "dualstar_assoc"),
                                                        str(root / "reports"))),
        "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
        "--setenv", "PYTHONNOUSERSITE", "1",
        "--setenv", "LC_ALL", "C.UTF-8",
    ]
    for name in THREAD_ENV:
        command += ["--setenv", name, "1"]
    if sty is not None:
        command += ["--setenv", "STY", sty]
    command += ["--remount-ro", "/", runner.generation.PY, "-B",
                str(root / runner.ENTRY), step]
    return subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, timeout=90, check=False)


def test_placeholder_hash_guard_accepts_pinned_payload_and_rejects_tampering(tmp_path):
    payload = tmp_path / "placeholder.bin"
    payload.write_bytes(b"opaque placeholder payload\x00v1")
    expected = hashlib.sha256(payload.read_bytes()).hexdigest()

    artifacts.check_hashes(tmp_path, {"placeholder.bin": expected})
    with pytest.raises(ValueError, match="Artifact hash mismatch"):
        artifacts.check_hashes(tmp_path, {"placeholder.bin": "0" * 64})

    payload.write_bytes(b"opaque placeholder payload\x00v2")
    with pytest.raises(ValueError, match="Artifact hash mismatch"):
        artifacts.check_hashes(tmp_path, {"placeholder.bin": expected})
    with pytest.raises(ValueError, match="Artifact hash mismatch"):
        artifacts.check_hashes(tmp_path, {"../outside.bin": expected})


def test_readonly_stage_guard_never_creates_directory_or_lock(tmp_path):
    absent = tmp_path / "absent-stage"
    with pytest.raises(ValueError, match="Cannot create an execution lock"):
        with bridge.batch_guard(absent, write=False, create=True):
            pytest.fail("read-only stage unexpectedly entered")
    assert not os.path.lexists(absent)

    with pytest.raises(ValueError, match="Missing execution directory"):
        with bridge.batch_guard(absent, write=False):
            pytest.fail("missing stage unexpectedly entered")
    assert not os.path.lexists(absent)


def test_readonly_stage_guard_refuses_to_rebuild_missing_lock_over_placeholder(tmp_path):
    stage = tmp_path / "placeholder-stage"
    stage.mkdir(mode=0o700)
    marker = stage / "registration.json"
    marker.write_text('{"kind":"placeholder"}\n', encoding="utf-8")
    before = _tree_metadata(stage)

    with pytest.raises(ValueError, match="Missing execution lock"):
        with bridge.batch_guard(stage, write=False):
            pytest.fail("stage without its pre-existing lock unexpectedly entered")

    assert _tree_metadata(stage) == before
    assert not (stage / bridge.EXECUTION_LOCK).exists()


def test_actual_cli_binding_probe_and_unauthorized_writer_are_read_only():
    if sys.executable != runner.generation.PY:
        pytest.skip("CLI contract requires the registered shuangxing interpreter")

    before = {
        "run": _tree_metadata(runner.RUN),
        "data": _tree_metadata(runner.DATA),
        "stage": _tree_metadata(runner.STAGE),
        "frozen_prediction_lock": _frozen_digest(
            runner.ROOT / "runs/20261201_v4_c_ua_independent_replication_v4/predictions/predictions_frozen.json"),
        "frozen_score": _frozen_digest(
            runner.ROOT / "runs/20261201_v4_c_ua_independent_replication_v4/scoring/summary.json"),
        "prior_v4_smoke": _frozen_digest(
            runner.ROOT / "runs/20261201_v4_c_ua_factorial_engineering_smoke_v4/smoke_result.json"),
    }

    binding = _sandboxed_cli("binding-probe")
    assert binding.returncode == 0, binding.stderr.decode("utf-8", errors="replace")
    assert b"PASS_CLI_MODULE_BINDING_PROBE" in binding.stdout

    rejected = _sandboxed_cli("predict", sty="unauthorized-placeholder-screen")
    combined = rejected.stdout + rejected.stderr
    assert rejected.returncode != 0
    assert b"Use the dedicated screen" in combined
    assert b"execution contract differs" not in combined.lower()

    after = {
        "run": _tree_metadata(runner.RUN),
        "data": _tree_metadata(runner.DATA),
        "stage": _tree_metadata(runner.STAGE),
        "frozen_prediction_lock": _frozen_digest(
            runner.ROOT / "runs/20261201_v4_c_ua_independent_replication_v4/predictions/predictions_frozen.json"),
        "frozen_score": _frozen_digest(
            runner.ROOT / "runs/20261201_v4_c_ua_independent_replication_v4/scoring/summary.json"),
        "prior_v4_smoke": _frozen_digest(
            runner.ROOT / "runs/20261201_v4_c_ua_factorial_engineering_smoke_v4/smoke_result.json"),
    }
    assert after == before
