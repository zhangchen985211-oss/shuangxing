"""Register and independently recheck the immutable v2 pose-refinement output."""

from datetime import datetime
from pathlib import Path
import shutil
import sys
import tempfile
from zoneinfo import ZoneInfo

from essential_structure_pose_protocol_20261121_v2 import (
    RUN_ID as PARENT_ID, SNAPSHOT_REL as PARENT_SNAPSHOT, verify_registration as verify_parent, write,
)
from essential_structure_pose_recheck_protocol_20261121 import (
    CLAIM_BOUNDARY, PLAN, PLAN_SHA, ROOT, RUN_ID, RUN_REL, SNAPSHOT_REL, REG_REL,
    LIMITS, SOURCES, digest, read, upstream_manifest, verify_hashes, verify_registration,
)


RUN = ROOT/RUN_REL
SNAPSHOT = ROOT/SNAPSHOT_REL
REG = ROOT/REG_REL
def prepare():
    if any(path.exists() or path.is_symlink() for path in (RUN, SNAPSHOT, REG)):
        raise FileExistsError("Supplementary pose recheck already exists")
    parent = verify_parent(ROOT)
    upstream = upstream_manifest(ROOT)
    sources = {name: digest(ROOT/name) for name in SOURCES}
    verify_hashes(ROOT/PARENT_SNAPSHOT, {**parent["input_sha256"], **parent["source_sha256"]})
    registration = {
        "run_id": RUN_ID,
        "registered_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "parent_run_id": PARENT_ID,
        "plan_snapshot": {"version": "v1.32", "path": PLAN, "sha256": PLAN_SHA},
        "snapshot": str(SNAPSHOT_REL),
        "parent_snapshot": str(PARENT_SNAPSHOT),
        "source_sha256": sources,
        "upstream_sha256": upstream,
        "parent_case": parent["case"],
        "limits": LIMITS,
        "procedure": "Correct archived-candidate lookup and independently replay the existing exact pose and all 119 mapping certificates; do not rerun the optimizer.",
        "claim_boundary": CLAIM_BOUNDARY,
    }

    RUN.mkdir()
    SNAPSHOT.mkdir(parents=True)
    for name, expected in {**sources, **upstream}.items():
        target = SNAPSHOT/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/name, target)
        if digest(target) != expected:
            raise ValueError(f"Supplementary snapshot mismatch: {name}")
    write(REG, registration)
    frozen_reg = SNAPSHOT/REG_REL
    shutil.copyfile(REG, frozen_reg)
    shutil.copyfile(REG, RUN/"registration.json")
    print(f"registered {RUN_ID} against immutable {PARENT_ID}; optimizer will not be rerun", flush=True)


def _stage(destination):
    from audit_essential_structure_pose_20261121_v2 import _stage as stage_parent

    registration = verify_registration(ROOT)
    stage_parent(destination)
    reg_hash = digest(REG)
    if digest(RUN/"registration.json") != reg_hash:
        raise ValueError("Supplementary registration copies differ")
    expected = {**registration["source_sha256"], **registration["upstream_sha256"], str(REG_REL): reg_hash}
    for name, value in expected.items():
        source = SNAPSHOT/name
        target = destination/name
        if digest(source) != value:
            raise ValueError(f"Supplementary frozen snapshot mismatch: {name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if digest(target) != value:
                raise ValueError(f"Supplementary file disagrees with parent snapshot: {name}")
        else:
            shutil.copyfile(source, target)
    verify_hashes(destination, expected)
    (destination/RUN_REL).mkdir()


def _supervise(staged):
    from dualstar.evaluation.process_supervisor import supervise

    bootstrap = ("import runpy,sys; sys.path[:0] = ['dualstar_assoc','reports']; "
                 "runpy.run_path('reports/replay_essential_structure_pose_recheck_20261121.py',run_name='__main__')")
    return supervise([sys.executable, "-I", "-B", "-c", bootstrap],
                     RUN/"verifier_monitor", wall_time_s=LIMITS["wall_seconds"],
                     max_rss_mib=LIMITS["sampled_rss_mib"], cwd=staged)


def verify():
    with tempfile.TemporaryDirectory(prefix="shuangxing-structure-pose-recheck-") as tmp:
        staged = Path(tmp)
        _stage(staged)
        result = _supervise(staged)
        write(RUN/"verifier_supervisor_receipt.json", result)
        if not result["worker_output_eligible_for_validation"]:
            raise RuntimeError(f"Independent verifier ineligible: {result['reason']}")
        independent = read(staged/RUN_REL/"independent_verification.json")
        write(RUN/"independent_verification.json", independent)
    verify_registration(ROOT)

    files = ("registration.json", "independent_verification.json", "verifier_supervisor_receipt.json",
             "verifier_monitor/stdout.log", "verifier_monitor/stderr.log", "verifier_monitor/terminal.json")
    manifest = {name: digest(RUN/name) for name in files}
    write(RUN/"artifact_manifest.json", {"files": manifest})
    if independent["status"] != "PASS":
        write(RUN/"verification.json", {"status": "HOLD", "checks": independent["checks"],
                                         "parent_verifier_failure_preserved": True})
        raise RuntimeError("Independent pose-refinement recheck did not pass")
    write(RUN/"verification.json", {
        "status": "PASS", "checks": independent["checks"], "clean_frozen_snapshot": True,
        "elapsed_s": result["elapsed_s"], "sampled_peak_rss_mib": result["sampled_peak_rss_mib"],
        "independent_verification_sha256": digest(RUN/"independent_verification.json"),
        "artifact_manifest_sha256": digest(RUN/"artifact_manifest.json"),
        "parent_verifier_failure_preserved": True,
    })
    print("supplementary exact pose-refinement recheck PASS", flush=True)


if __name__ == "__main__":
    {"prepare": prepare, "verify": verify}[sys.argv[1]]()
