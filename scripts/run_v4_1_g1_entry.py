"""One preregistered, source-only run of the G1 fixture entry in screen."""

from importlib.metadata import version
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from audit_v4_1_g1_entry import EXPECT, EXPOSURES, JOB, SLOTS, STATUS, expected_hashes
from audit_v4_1_g1_exclusion import AS_BYTES, NAMESPACES, namespace_ids
from run_v4_1_g1_render_wiring import LEGACY, LEGACY_FILES, _command as render_command
import v4_1_g1_entry as entry
from v4_1_g1_exclusion import AUTHORIZATION_FLAGS
from v4_candidate_artifacts import ROOT, check_hashes, digest, load, require, write


RUN = "20261120_v4_1_g1_entry_v2"
SCREEN = "shuangxing_v41_g1_entry_v2_20261120"
PYTHON = "/home/ps/anaconda3/envs/shuangxing/bin/python"
REG = ROOT / "reports" / f"{RUN}_registration.json"
REG_SHA = REG.with_suffix(".json.sha256")
OUT = ROOT / "reports/v4_1_g1_entry_v2_audit_20261120.json"
LOG = ROOT / "runs/logs" / f"{RUN}_worker.log"
DESIGN = "docs/审查附件/v4.1正式批设计草案_v0.1.md"
EXCL_REG = "reports/20261120_v4_1_g1_exclusion_v1_registration.json"
EXCL_OUT = "reports/v4_1_g1_exclusion_audit_20261120.json"
RENDER_REG = "reports/20261120_v4_1_g1_render_wiring_v1_registration.json"
RENDER_OUT = "reports/v4_1_g1_render_wiring_audit_20261120.json"
DEV_REG = "reports/20261120_v4_1_full_dev_v1_registration.json"
ANCHORS = {DESIGN: "fa461ead50e2bd1874b7a7a3c4f84d43e0dd696a302fd702825c6b6332fa6947",
           EXCL_REG: "3d68e791a6bfca97e50c45b491075171e13b28711d8c3b2119337025f901b77f",
           EXCL_OUT: "c6122e77997c7d870685063148cee17e07736f386ed72225df6f16b00307c90a",
           RENDER_REG: "1a18f8a0634f4f924fc868f3655512cb5d3944660f4d15537e4fd09de3a82120",
           RENDER_OUT: "39995bdebf706c176ac6dd1a2caa9a13f22d212b4916d96fa7c37a645af2ea48",
           DEV_REG: "7f09e82aab71ce0ce8fd3b40dddea85908f3103489692edc07c115b40f24b224"}
WORKER = "audit_v4_1_g1_entry.py"
APP = (WORKER, "v4_1_g1_entry.py", "v4_1_g1_entry_qa.py", "audit_v4_1_g1_exclusion.py", "audit_v4_1_g1_render_wiring.py",
       "v4_1_g1_exclusion.py", "v4_1_g1_rendering.py", "v4_1_g1_sampling.py", "v4_candidate_artifacts.py")
PACKAGE = ("dualstar/__init__.py", "dualstar/io/__init__.py", "dualstar/io/v4_reader.py")
TOOLS = ("scripts/run_v4_1_g1_entry.py", "scripts/run_v4_1_g1_entry_screen.sh", "scripts/run_v4_1_g1_render_wiring.py",
         "dualstar_assoc/tests/test_v4_1_g1_entry.py")
TIMEOUT_S = 180
NEGATIVE_FLAGS = (*AUTHORIZATION_FLAGS, "real_catalog_accessed", "old_payloads_accessed", "formal_roster_or_seeds_created",
                  "association_run", "fixture_payload_persisted")


def environment():
    return {"executable": sys.executable, "python": sys.version, "machine": os.uname().machine,
            **{p: version(p) for p in ("numpy", "scipy", "threadpoolctl")}}


def registration():
    check_hashes(ROOT, ANCHORS)
    for reg, receipt, status in ((EXCL_REG, EXCL_OUT, "ARTIFICIAL_EXCLUSION_GATE_PASSED_NO_AUTHORIZATION"),
                                 (RENDER_REG, RENDER_OUT, "ARTIFICIAL_RENDER_WIRING_PASSED_NO_AUTHORIZATION")):
        row = load(ROOT / receipt)
        require(row["status"] == status and row["registration_sha256"] == ANCHORS[reg]
                and all(row[k] is False for k in AUTHORIZATION_FLAGS), "Unexpected upstream receipt")
    ex, re, dev = (load(ROOT / p)["source_sha256"] for p in (EXCL_REG, RENDER_REG, DEV_REG))
    files = (*TOOLS, *(f"scripts/{name}" for name in APP), *(f"dualstar_assoc/{name}" for name in PACKAGE),
             *(f"{LEGACY}/{name}" for name in LEGACY_FILES))
    sources = {p: digest(ROOT / p) for p in files}
    for upstream in (ex, re, dev):
        require(all(sources[p] == h for p, h in upstream.items() if p in sources), "A previously checked source changed")
    return {"run_id": RUN, "scope": "fixture_only", "job": JOB, "environment": environment(), "fixture_hashes": expected_hashes(),
            "fixed_branches": [{"n": n, "baseline_km": b, "fixture_role": role} for n, _, b, role in SLOTS],
            "case_contract": {k: list(v) for k, v in EXPECT.items()}, "timeout_s": TIMEOUT_S, "address_space_bytes": AS_BYTES,
            "source_sha256": {**sources, **ANCHORS}, "persistence": "redacted receipt only; tmpfs payloads"}


def _copy(path, target, sources):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / path, target)
    require(digest(target) == sources[path], "Staged code changed")


def _hash(value):
    return type(value) is str and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def validate_receipt(result, host, reg):
    # Validate fields and their values, not substring matches across JSON. For
    # example "streams" is a valid stop stage, not a private payload field.
    require(type(result) is dict and result.keys() == {
        "status", *NEGATIVE_FLAGS, "fixture_hashes", "full_grid_fixture_families", "full_grid_frames", "preflight_stops",
        "failure_receipts", "address_space_bytes", "thread_counts", "results", "namespace_ids",
    }, "Unexpected entry receipt fields")
    names = result["namespace_ids"]
    require(type(names) is dict and set(names) == set(host) == set(NAMESPACES) and
            all(type(names[k]) is str and re.fullmatch(rf"{k}:\[[0-9]+\]", names[k]) and host[k] != names[k] for k in host),
            "Worker namespace isolation differs")
    require(result["status"] == STATUS and all(result[k] is False for k in NEGATIVE_FLAGS)
            and result["fixture_hashes"] == reg["fixture_hashes"] and result["full_grid_fixture_families"] == len(SLOTS)
            and result["full_grid_frames"] == len(SLOTS) * EXPOSURES and result["preflight_stops"] == 6 and result["failure_receipts"] == 5
            and result["address_space_bytes"] == AS_BYTES and type(result["thread_counts"]) is list and set(result["thread_counts"]) == {1}
            and type(result["results"]) is dict and result["results"].keys() == EXPECT.keys(), "Unexpected entry audit summary")
    events = {"ATTEMPT_STARTED", "BATCH_LOCKED", "ALL_SLOTS_PRECHECKED", "SLOT_STARTED", "PRIVATE_WRITTEN", "ANONYMOUS_STAGED",
              "SLOT_QA_PASSED", "ATTEMPT_TERMINAL"}
    for name, wanted in EXPECT.items():
        r = result["results"][name]
        require(type(r) is dict and r.keys() == {"terminal", "render_calls", "qa_calls", "journal_events", "whole_batch_single_track_comparisons",
                                                "same_attempt_restart_blocked", "batch_completion_manifest_present"}, "Unexpected case fields")
        t = r["terminal"]
        passing = name == "clean_full_grid"
        require(type(t) is dict and t.keys() == {"status", "stage", "reason", "batch_lock_sha256", "current_slot", "qa_completed_slots",
                                                  "qa_frames", "no_replacement", *AUTHORIZATION_FLAGS,
                                                  *({"qa_manifest_sha256"} if passing else set())}, "Unexpected terminal fields")
        require((t["status"], t["stage"], t["reason"], r["render_calls"], r["qa_calls"], t["qa_completed_slots"]) == wanted
                and t["qa_frames"] == wanted[-1] * EXPOSURES and r["same_attempt_restart_blocked"] is True
                and r["batch_completion_manifest_present"] is passing and t["no_replacement"] is True
                and t["current_slot"] == (wanted[-1] if t["status"] == entry.FAILED else None)
                and _hash(t["batch_lock_sha256"]) and (not passing or _hash(t["qa_manifest_sha256"]))
                and all(t[k] is False for k in AUTHORIZATION_FLAGS), "Unexpected case receipt")
        # 9+15+11+9 archived tracks; four new rows with 9,9,11,11 tracks.
        require(r["whole_batch_single_track_comparisons"] == (2358 if wanted[3] else None)
                and type(r["journal_events"]) is list and all(type(e) is str and e in events for e in r["journal_events"]),
                "Unexpected fixture comparison or journal event")
    del result["namespace_ids"]


def main():
    screen = os.environ.get("STY", "")
    require(sys.argv[1:] == [] and screen.partition(".")[2] == SCREEN and sys.executable == PYTHON,
            "Use the dedicated screen and existing shuangxing environment")
    require(not any(os.path.lexists(p) for p in (REG, REG_SHA, OUT, LOG)), "Refusing to overwrite this artificial attempt")
    reg = registration()
    write(REG, reg)
    reg_hash = digest(REG)
    with REG_SHA.open("x", encoding="utf-8") as f:
        f.write(f"{reg_hash}  {REG.relative_to(ROOT).as_posix()}\n")
    with TemporaryDirectory(prefix="v41-entry-launch-") as tmp:
        stage = Path(tmp)
        app, legacy, out = (stage / name for name in ("app", "legacy", "out"))
        out.mkdir(mode=0o700)
        for name in APP:
            _copy(f"scripts/{name}", app / name, reg["source_sha256"])
        for name in PACKAGE:
            _copy(f"dualstar_assoc/{name}", app / name, reg["source_sha256"])
        for name in LEGACY_FILES:
            _copy(f"{LEGACY}/{name}", legacy / name, reg["source_sha256"])
        job = stage / "job.json"
        write(job, JOB)
        host = namespace_ids()
        cmd = render_command(app, legacy, job, out)  # same mounts, but a different fixture worker
        require(cmd[-1] == "/app/audit_v4_1_g1_render_wiring.py", "Unexpected worker bootstrap")
        cmd[-1] = f"/app/{WORKER}"
        started = time.monotonic()
        with LOG.open("xb") as log:
            run = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, timeout=TIMEOUT_S, check=False)
        elapsed = time.monotonic() - started
        require(run.returncode == 0, f"Isolated G1 fixture entry failed; see {LOG.relative_to(ROOT)}")
        require({p.name for p in out.iterdir()} == {"receipt.json"} and not (out / "receipt.json").is_symlink(), "Unexpected persistent output")
        result = load(out / "receipt.json")
        validate_receipt(result, host, reg)
    check_hashes(ROOT, reg["source_sha256"])
    require(digest(REG) == reg_hash and environment() == reg["environment"], "Run registration or environment changed")
    write(OUT, {**result, "registration_sha256": reg_hash, "environment": reg["environment"], "screen": screen,
                "isolated_worker_wall_s": elapsed, "source_only_isolation_verified": True})
    print(STATUS, "488 complete frames; 6 preflight stops; 5 fault receipts; no formal samples", flush=True)


if __name__ == "__main__":
    main()
