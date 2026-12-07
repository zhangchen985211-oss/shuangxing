"""One pre-registered artificial exclusion audit, isolated from all datasets."""

from importlib.metadata import version
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from audit_v4_1_g1_exclusion import AS_BYTES, JOB, NAMESPACES, PROPOSALS_SHA256, REQUIREMENTS_SHA256, namespace_ids
from v4_1_g1_exclusion import AUTHORIZATION_FLAGS
from v4_candidate_artifacts import ROOT, check_hashes, digest, load, require, write


RUN = "20261120_v4_1_g1_exclusion_v1"
SCREEN = "shuangxing_v41_g1_exclusion_20261120"
PYTHON = "/home/ps/anaconda3/envs/shuangxing/bin/python"
REG = ROOT / "reports" / f"{RUN}_registration.json"
REG_SHA = REG.with_suffix(".json.sha256")
OUT = ROOT / "reports/v4_1_g1_exclusion_audit_20261120.json"
LOG = ROOT / "runs/logs" / f"{RUN}_worker.log"
PARENT = "reports/v4_1_g1_render_wiring_audit_20261120.json"
PARENT_REG = "reports/20261120_v4_1_g1_render_wiring_v1_registration.json"
DESIGN = "docs/审查附件/v4.1正式批设计草案_v0.1.md"
ANCHORS = {PARENT: "39995bdebf706c176ac6dd1a2caa9a13f22d212b4916d96fa7c37a645af2ea48",
           PARENT_REG: "1a18f8a0634f4f924fc868f3655512cb5d3944660f4d15537e4fd09de3a82120",
           DESIGN: "fa461ead50e2bd1874b7a7a3c4f84d43e0dd696a302fd702825c6b6332fa6947"}
WORKER = "audit_v4_1_g1_exclusion.py"
APP = (WORKER, "v4_1_g1_exclusion.py", "v4_1_g1_sampling.py", "v4_candidate_artifacts.py")
TOOLS = ("scripts/run_v4_1_g1_exclusion.py", "scripts/run_v4_1_g1_exclusion_screen.sh", "dualstar_assoc/tests/test_v4_1_g1_exclusion.py")
THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
TIMEOUT_S = 20


def _environment():
    return {"executable": sys.executable, "python": sys.version, "machine": os.uname().machine,
            **{p: version(p) for p in ("numpy", "threadpoolctl")}}


def _registration():
    check_hashes(ROOT, ANCHORS)
    prior, prior_reg = load(ROOT / PARENT), load(ROOT / PARENT_REG)
    require(prior["registration_sha256"] == ANCHORS[PARENT_REG]
            and prior["status"] == "ARTIFICIAL_RENDER_WIRING_PASSED_NO_AUTHORIZATION"
            and all(prior[k] is False for k in AUTHORIZATION_FLAGS), "Unexpected preceding audit")
    sources = {p: digest(ROOT / p) for p in (*TOOLS, *(f"scripts/{n}" for n in APP))}
    for name in ("v4_1_g1_sampling.py", "v4_candidate_artifacts.py"):
        key = f"scripts/{name}"
        require(sources[key] == prior_reg["source_sha256"][key], "Previously checked dependency changed")
    return {"run_id": RUN, "scope": "fixture_only", "job": JOB, "environment": _environment(), "timeout_s": TIMEOUT_S,
            "address_space_bytes": AS_BYTES, "fixture_requirements_sha256": REQUIREMENTS_SHA256,
            "fixture_proposals_sha256": PROPOSALS_SHA256, "source_sha256": {**sources, **ANCHORS}}


def _command(app, job, out):
    cmd = ["/usr/bin/bwrap", "--die-with-parent", "--new-session", "--unshare-all", "--unshare-user", "--cap-drop", "ALL", "--clearenv"]
    mounts = [(p, p) for p in ("/usr", "/lib", "/lib64")]
    mounts += [(str(Path(sys.prefix).resolve()), "/runtime"), (str(app), "/app"), (str(job), "/config.json")]
    for src, dst in mounts:
        cmd += ["--ro-bind", src, dst]
    cmd += ["--bind", str(out), "/output", "--tmpfs", "/tmp", "--proc", "/proc", "--dev", "/dev", "--remount-ro", "/", "--chdir", "/app"]
    env = {"PATH": "/runtime/bin:/usr/bin", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1", **dict.fromkeys(THREAD_ENV, "1")}
    for key, value in env.items():
        cmd += ["--setenv", key, value]
    return cmd + ["/usr/bin/prlimit", f"--as={AS_BYTES}:{AS_BYTES}", "--", "/runtime/bin/python", f"/app/{WORKER}"]


def main():
    screen = os.environ.get("STY", "")
    require(sys.argv[1:] == [] and screen.partition(".")[2] == SCREEN and sys.executable == PYTHON,
            "Use the dedicated screen and the existing shuangxing environment")
    require(not any(os.path.lexists(p) for p in (REG, REG_SHA, OUT, LOG)), "Refusing to overwrite this artificial attempt")
    reg = _registration()
    write(REG, reg)
    reg_hash = digest(REG)
    with REG_SHA.open("x", encoding="utf-8") as f:
        f.write(f"{reg_hash}  {REG.relative_to(ROOT).as_posix()}\n")

    with TemporaryDirectory(prefix="v41-g1-exclusion-") as tmp:
        stage = Path(tmp)
        app, out, job = stage / "app", stage / "out", stage / "job.json"
        app.mkdir()
        out.mkdir()
        for name in APP:
            p = f"scripts/{name}"
            shutil.copyfile(ROOT / p, app / name)
            require(digest(app / name) == reg["source_sha256"][p], "Staged source differs from registration")
        write(job, JOB)
        host = namespace_ids()
        start = time.monotonic()
        with LOG.open("xb") as log:
            worker = subprocess.run(_command(app, job, out), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                    timeout=TIMEOUT_S, check=False)
        seconds = time.monotonic() - start
        require(worker.returncode == 0, f"Isolated exclusion audit failed; see {LOG.relative_to(ROOT)}")
        require({p.name for p in out.iterdir()} == {"receipt.json"}, "Unexpected worker output")
        result = load(out / "receipt.json")
        namespaces = result.pop("namespace_ids")
        require(set(namespaces) == set(host) == set(NAMESPACES) and all(host[k] != namespaces[k] for k in host), "Worker was not isolated")
        require(result["status"] == "ARTIFICIAL_EXCLUSION_GATE_PASSED_NO_AUTHORIZATION"
                and all(result[k] is False for k in (*AUTHORIZATION_FLAGS, "real_catalog_accessed", "old_payloads_accessed", "formal_roster_or_seeds_created"))
                and result["actual_render_calls"] == 0 and result["stopped_cases"] == 17 and result["fixture_stub_calls"] == 3
                and len(result["results"]) == 20 and all(result[k] == reg[k] for k in ("fixture_requirements_sha256", "fixture_proposals_sha256")),
                "Exclusion audit did not complete within its artificial scope")
    check_hashes(ROOT, reg["source_sha256"])
    require(digest(REG) == reg_hash and _environment() == reg["environment"], "Registration or runtime changed during the exercise")
    write(OUT, {**result, "registration_sha256": reg_hash, "environment": reg["environment"], "screen": screen,
                "isolated_worker_wall_s": seconds, "source_only_isolation_verified": True})
    print(result["status"], "17 stopped before stub; 3 controls; no actual rendering or data access", flush=True)


if __name__ == "__main__":
    main()
