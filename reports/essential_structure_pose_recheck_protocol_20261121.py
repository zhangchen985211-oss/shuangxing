"""Frozen protocol for independently rechecking the v2 pose-refinement result."""

from pathlib import Path

from essential_structure_pose_protocol_20261121_v2 import (
    PLAN, PLAN_SHA, ROOT, RUN_ID as PARENT_ID, RUN_REL as PARENT_RUN, REG_REL as PARENT_REG,
    digest, read, verify_hashes, verify_registration as verify_parent,
)


RUN_ID = "20261121_essential_structure_pose_verify_v1"
RUN_REL = Path("runs")/RUN_ID
SNAPSHOT_REL = Path("reports/reproducibility")/RUN_ID
REG_REL = Path("reports")/f"{RUN_ID}_registration.json"
CLAIM_BOUNDARY = "Independent recheck of one artificial fixed-mapping pose refinement; no Dev, calibration, test, or Pilot32 claim."
LIMITS = {"wall_seconds": 120, "sampled_rss_mib": 2048, "blas_openmp_threads": 1, "pose_refit_repeated": False}
SOURCES = (
    "reports/essential_structure_pose_recheck_protocol_20261121.py",
    "reports/replay_essential_structure_pose_recheck_20261121.py",
    "reports/audit_essential_structure_pose_recheck_20261121.py",
    "reports/test_essential_structure_pose_recheck_20261121.py",
    "reports/run_essential_structure_pose_recheck_20261121_screen.sh",
    "reports/本质矩阵结构界人工候选位姿精化复核修正规格_20261121.md",
)
PRODUCER_FILES = (
    "analysis.json", "registration.json", "producer_supervisor_receipt.json",
    "producer_monitor/stdout.log", "producer_monitor/stderr.log", "producer_monitor/terminal.json",
)
ANCHORS = {
    str(PARENT_REG): "3dd40da72967bb5d29816e9434bdc7f8740fb50e477fedc21d4150ee767bce7e",
    str(PARENT_RUN/"artifact_manifest.json"): "9a6c7ede1392d4ea87c6319c2de2bc5eb02b33e18307383193d64fa9f1d2b34e",
    str(PARENT_RUN/"verifier_supervisor_receipt.json"): "45f80a28990d046fede104afe78e44fc52dafc81f7fcc914c24b8738daa82752",
    str(PARENT_RUN/"verifier_monitor/terminal.json"): "708a876dc740e8951b581764cfcbed806fe6b640bb2e239ce7753562f64586ab",
    str(PARENT_RUN/"verifier_monitor/stderr.log"): "d02120ea99f903fae4575582413c64bcdbd0c707fac6bf22be98df26ecc52fe1",
}


def upstream_manifest(root):
    verify_hashes(root, ANCHORS)
    parent = root/PARENT_RUN
    manifest = read(parent/"artifact_manifest.json")["files"]
    if set(manifest) != set(PRODUCER_FILES) or manifest["registration.json"] != ANCHORS[str(PARENT_REG)]:
        raise ValueError("Parent producer artifact manifest differs from fixed registration")
    verify_hashes(parent, manifest)
    producer = read(parent/"producer_supervisor_receipt.json")
    failure = read(parent/"verifier_supervisor_receipt.json")
    if (producer["returncode"] != 0 or not producer["worker_output_eligible_for_validation"]
            or not producer["cleanup"]["complete"] or failure["returncode"] != 1
            or failure["reason"] != "worker_error" or failure["worker_output_eligible_for_validation"]
            or "KeyError: 'candidate'" not in (parent/"verifier_monitor/stderr.log").read_text(encoding="utf-8")):
        raise ValueError("Parent producer or failed verifier ineligible for a verification-only replay")
    return {**ANCHORS, **{str(PARENT_RUN/name): value for name, value in manifest.items()}}


def verify_registration(root):
    root = Path(root)
    registration = read(root/REG_REL)
    if (registration["run_id"] != RUN_ID
            or registration["parent_run_id"] != PARENT_ID
            or registration["plan_snapshot"] != {"version": "v1.32", "path": PLAN, "sha256": PLAN_SHA}
            or registration["limits"] != LIMITS or registration["claim_boundary"] != CLAIM_BOUNDARY
            or set(registration["source_sha256"]) != set(SOURCES)
            or registration["upstream_sha256"] != upstream_manifest(root)
            or registration["parent_case"] != verify_parent(root)["case"]):
        raise ValueError("Supplementary recheck registration differs from its fixed contract")
    verify_hashes(root, registration["source_sha256"])
    return registration
