"""Launch the one fixed source-only G1 rendering exercise in screen."""

from importlib.metadata import version
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from audit_v4_1_g1_render_wiring import AS_BYTES, FLAGS, JOB, NAMESPACES, namespace_ids
from v4_candidate_artifacts import ROOT, check_hashes, digest, load, require, write

RUN = "20261120_v4_1_g1_render_wiring_v1"
SCREEN = "shuangxing_v41_g1_render_wiring_20261120"
PYTHON = "/home/ps/anaconda3/envs/shuangxing/bin/python"
REG = ROOT / "reports" / f"{RUN}_registration.json"
REG_SHA = REG.with_suffix(".json.sha256")
OUT = ROOT / "reports/v4_1_g1_render_wiring_audit_20261120.json"
LOG = ROOT / "runs/logs" / f"{RUN}_worker.log"
PARENT = "reports/v4_1_g1_artificial_audit_20261120.json"
DEV_REG = "reports/20261120_v4_1_full_dev_v1_registration.json"
ANCHORS = {PARENT: "4c9ad565072dd90615015296bf37cf0f94066258c68e7fc30a4ebcc97f1f48ac",
           DEV_REG: "7f09e82aab71ce0ce8fd3b40dddea85908f3103489692edc07c115b40f24b224"}
LEGACY = "双星视觉目标匹配方案/交付/双星研究数据集_v4/src"
LEGACY_FILES = ("design.py", "orbit_core.py", "legacy_geometry.py")
WORKER = "audit_v4_1_g1_render_wiring.py"
APP = (WORKER, "v4_1_g1_rendering.py", "v4_1_g1_sampling.py", "v4_candidate_artifacts.py")
TOOLS = ("scripts/run_v4_1_g1_render_wiring.py", "scripts/run_v4_1_g1_render_wiring_screen.sh",
         "dualstar_assoc/tests/test_v4_1_g1_rendering.py")
THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
TIMEOUT_S = 90


def _environment():
    return {"executable": sys.executable, "python": sys.version, "machine": os.uname().machine,
            **{p: version(p) for p in ("numpy", "scipy", "threadpoolctl")}}


def _registration():
    check_hashes(ROOT, ANCHORS)
    prior = load(ROOT / PARENT)
    require(prior["status"] == "ARTIFICIAL_SAMPLING_INTERFACE_PASSED_NO_AUTHORIZATION"
            and all(prior[k] is False for k in FLAGS), "Previous sampling audit is not the expected artificial receipt")
    dev = load(ROOT / DEV_REG)
    legacy = {p: dev["source_sha256"][p] for p in (f"{LEGACY}/{name}" for name in LEGACY_FILES)}
    upstream = {f"scripts/{name}": prior["artifact_sha256"][f"scripts/{name}"]
                for name in ("v4_1_g1_sampling.py", "v4_candidate_artifacts.py")}
    sources = {p: digest(ROOT / p) for p in (*TOOLS, *(f"scripts/{n}" for n in APP))}
    sources.update(legacy)
    sources.update(upstream)
    sources.update(ANCHORS)
    check_hashes(ROOT, sources)
    return {"run_id": RUN, "job": JOB, "scope": "fixture_only", "environment": _environment(),
            "timeout_s": TIMEOUT_S, "address_space_bytes": AS_BYTES, "source_sha256": sources}


def _copy(src, dst, sources):
    shutil.copyfile(ROOT / src, dst)
    require(digest(dst) == sources[src], f"Staged source differs: {src}")


def _command(app, legacy, job, out):
    argv = ["/usr/bin/bwrap", "--die-with-parent", "--new-session", "--unshare-all", "--unshare-user", "--cap-drop", "ALL", "--clearenv"]
    mounts = [(p, p) for p in ("/usr", "/lib", "/lib64")]
    mounts += [(str(Path(sys.prefix).resolve()), "/runtime"), (str(app), "/app"), (str(legacy), "/legacy/src"), (str(job), "/config.json")]
    for src, dst in mounts:
        argv += ["--ro-bind", src, dst]
    argv += ["--bind", str(out), "/output", "--tmpfs", "/tmp", "--proc", "/proc", "--dev", "/dev", "--remount-ro", "/", "--chdir", "/app"]
    env = {"PATH": "/runtime/bin:/usr/bin", "PYTHONPATH": "/legacy/src", "PYTHONDONTWRITEBYTECODE": "1",
           "PYTHONNOUSERSITE": "1", **dict.fromkeys(THREAD_ENV, "1")}
    for k, v in env.items():
        argv += ["--setenv", k, v]
    return argv + ["/usr/bin/prlimit", f"--as={AS_BYTES}:{AS_BYTES}", "--", "/runtime/bin/python", f"/app/{WORKER}"]


def main():
    screen = os.environ.get("STY", "")
    require(sys.argv[1:] == [] and screen.partition(".")[2] == SCREEN and sys.executable == PYTHON,
            "Use the dedicated screen and existing shuangxing environment")
    require(not any(os.path.lexists(p) for p in (REG, REG_SHA, OUT, LOG)), "Refusing to overwrite this artificial attempt")
    reg = _registration()
    write(REG, reg)
    checksum = digest(REG)
    with REG_SHA.open("x", encoding="utf-8") as f:
        f.write(f"{checksum}  {REG.relative_to(ROOT).as_posix()}\n")

    with TemporaryDirectory(prefix="v41-g1-render-") as tmp:
        stage = Path(tmp)
        app, legacy, out = (stage / n for n in ("app", "legacy", "out"))
        for p in (app, legacy, out):
            p.mkdir()
        for name in APP:
            _copy(f"scripts/{name}", app / name, reg["source_sha256"])
        for name in LEGACY_FILES:
            _copy(f"{LEGACY}/{name}", legacy / name, reg["source_sha256"])
        job = stage / "job.json"
        write(job, JOB)
        host = namespace_ids()
        started = time.monotonic()
        with LOG.open("xb") as log:
            proc = subprocess.run(_command(app, legacy, job, out), stdin=subprocess.DEVNULL, stdout=log,
                                  stderr=subprocess.STDOUT, timeout=TIMEOUT_S, check=False)
        wall = time.monotonic() - started
        require(proc.returncode == 0, f"Isolated render exercise failed; see {LOG.relative_to(ROOT)}")
        require({p.name for p in out.iterdir()} == {"receipt.json"}, "Artificial worker wrote an unexpected artifact")
        receipt = load(out / "receipt.json")
        worker = receipt.pop("namespace_ids")
        require(set(worker) == set(host) == set(NAMESPACES) and all(worker[k] != host[k] for k in host), "Worker not isolated")
        require(receipt["status"] == "ARTIFICIAL_RENDER_WIRING_PASSED_NO_AUTHORIZATION"
                and all(receipt[k] is False for k in (*FLAGS, "formal_seeds_or_roster_created", "old_payloads_accessed"))
                and receipt["images_persisted"] == 0 and receipt["frames_rendered_in_primary_checks"] == 488,
                "Artificial exercise exceeded its scope or did not complete")
    check_hashes(ROOT, reg["source_sha256"])
    require(digest(REG) == checksum and _environment() == reg["environment"], "Registration or runtime changed during the exercise")
    write(OUT, {**receipt, "registration_sha256": checksum, "environment": reg["environment"], "screen": screen,
                "isolated_worker_wall_s": wall, "source_only_isolation_verified": True})
    print(receipt["status"], "488 primary artificial frames; no image files or formal data", flush=True)


if __name__ == "__main__":
    main()
