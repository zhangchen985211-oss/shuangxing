"""Freeze artificial fixed-pose mapping proposals, replay them, then score coverage."""

import argparse
from dataclasses import asdict, replace
import fcntl
import json
import os
from pathlib import Path
import resource
import sys
from tempfile import NamedTemporaryFile
import time

from threadpoolctl import threadpool_info

from dualstar.baselines import g0_v4_pose_assignment as probe
from dualstar.baselines.g0_v4_k3_joint import ENDPOINTS
from test_v4_rank_cov import synthetic
from v4_candidate_artifacts import ROOT, check_hashes, digest, load, require

OUT = ROOT / "runs/20261124_v4_cu_pose_assignment_artificial_v3"
SCREEN = "shuangxing_v4_cu_pose_assignment_toy_20261124"
PYTHON = "/home/ps/anaconda3/envs/shuangxing/bin/python"
MEMORY = 2**31
SEEDS = tuple(range(64))
LIMIT_S = 60.
POSE_CHECKS = 4*probe.PROTECTED
SOURCES = (
    "dualstar_assoc/dualstar/baselines/g0_v4.py",
    "dualstar_assoc/dualstar/baselines/g0_v4_rank.py",
    "dualstar_assoc/dualstar/baselines/g0_v4_k3_joint.py",
    "dualstar_assoc/dualstar/baselines/g0_v4_pose_assignment.py",
    "dualstar_assoc/dualstar/geometry/essential.py",
    "dualstar_assoc/dualstar/geometry/objective_v2.py",
    "dualstar_assoc/dualstar/geometry/refinement.py",
    "dualstar_assoc/dualstar/io/v4_candidate.py",
    "dualstar_assoc/dualstar/search/assignment.py",
    "dualstar_assoc/tests/test_v4_pose_assignment.py",
    "dualstar_assoc/tests/test_v4_rank_cov.py",
    "scripts/audit_v4_cu_pose_assignment_artificial_20261124.py",
    "scripts/run_v4_pose_assignment_artificial_screen_20261124.sh",
    "scripts/v4_candidate_artifacts.py",
    "scripts/v4_k3_joint_artificial.py",
)


def _registration():
    return {"run_id": OUT.name, "scope": "reviewed_artificial_stress_only", "seeds": list(SEEDS),
            "source_sha256": {p: digest(ROOT / p) for p in SOURCES},
            "parent_control": "norm_r2", "width": probe.WIDTH, "protected_prefix": probe.PROTECTED,
            "pose_source": "four physical branches per rank-two DLT from each original top-16 mapping",
            "assignment": "endpoint squared whitened residuals, positive depth at both endpoints, exact binary64 edge-cost assignment, lexicographic ties",
            "new_proposal_order": "best fixed-pose cost, original proxy cost, lexicographic order",
            "fill_rule": "exclude the original top 32 from novel proposals; fill unused slots in original order",
            "depth_margin": probe.DEPTH_MARGIN, "pose_evaluations_per_case": POSE_CHECKS,
            "gate": {"min_rescues": 1, "max_regressions": 0, "max_execution_failures": 0},
            "screen": SCREEN, "environment_python": PYTHON, "native_threads": 1,
            "address_space_bytes": MEMORY, "per_case_deadline_s": LIMIT_S,
            "project_data_accessed": False, "formal_assets_accessed": False, "promotion_allowed": False,
            "failed_attempt_log_sha256": {
                "v1_fixture_metadata": digest(ROOT / "runs/logs/20261124_v4_cu_pose_assignment_artificial_screen.log"),
                "v2_json_normalization": digest(ROOT / "runs/logs/20261124_v4_cu_pose_assignment_artificial_v2_all_screen.log")},
            "attempt_note": "The v1 harness stopped on omitted endpoint metadata before scoring. The v2 run froze both lists, then stopped during replay equality because JSON arrays were compared with Python tuples. Neither attempt scored synthetic truth. This registration normalizes the JSON representation for exact replay."}


def _save_once(path, data):
    normalized = json.loads(json.dumps(data, sort_keys=True, allow_nan=False))
    if path.exists():
        require(load(path) == normalized, f"Existing artifact differs: {path}")
        return
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=OUT, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(normalized, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            tmp.replace(path)  # caller owns the run-directory lock
        finally:
            tmp.unlink(missing_ok=True)


def _lists(reg_sha):
    started = time.monotonic()
    slowest = 0.
    rows = []
    for seed in SEEDS:
        batch = replace(synthetic(seed)[0], exposures=ENDPOINTS)
        start = time.monotonic()
        result = probe.shortlists(batch, deadline=start+LIMIT_S)
        slowest = max(slowest, time.monotonic()-start)
        require(result.pose_evaluations == POSE_CHECKS and result.original[:16] == result.proposed[:16]
                and set(result.novel_proposals).isdisjoint(result.original), "Registered construction budget changed")
        rows.append({"seed": seed, **asdict(result)})
    print(f"candidates={len(rows)} wall_s={time.monotonic()-started:.6f} max_case_s={slowest:.6f} "
          f"peak_rss_kib={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}", flush=True)
    return {"registration_sha256": reg_sha, "rows": rows, "artificial_identity_used_to_generate_candidates": False}


def _score(reg_sha, list_sha, frozen):
    require(frozen["registration_sha256"] == reg_sha
            and tuple(r["seed"] for r in frozen["rows"]) == SEEDS, "Locked artificial roster differs")
    rows = []
    for row in frozen["rows"]:
        truth = list(synthetic(row["seed"])[1])
        old, new = row["original"], row["proposed"]
        rows.append({"seed": row["seed"], "original_covered": truth in old, "proposed_covered": truth in new,
                     "original_position": old.index(truth)+1 if truth in old else None,
                     "proposed_position": new.index(truth)+1 if truth in new else None,
                     "true_mapping_among_novel_proposals": truth in row["novel_proposals"],
                     "novel_proposals": len(row["novel_proposals"]), "feasible_pose_assignments": row["feasible_poses"],
                     "slots_replaced": sum(p not in old for p in new)})
    rescues = [r["seed"] for r in rows if r["proposed_covered"] and not r["original_covered"]]
    regressions = [r["seed"] for r in rows if r["original_covered"] and not r["proposed_covered"]]
    reasons = (["NO_RESCUES"] if not rescues else []) + (["PREVIOUSLY_COVERED_MAPPING_LOST"] if regressions else [])
    return {"status": "STOP_ARTIFICIAL_GATE" if reasons else "PASS_ARTIFICIAL_GATE", "stop_reasons": reasons,
            "registration_sha256": reg_sha, "shortlist_lock_sha256": list_sha, "seed_count": len(SEEDS),
            "original_covered": sum(r["original_covered"] for r in rows),
            "proposed_covered": sum(r["proposed_covered"] for r in rows), "execution_failures": 0,
            "rescues": rescues, "regressions": regressions, "rows": rows, "full_association_runs": 0,
            "project_development_data_accessed": False, "formal_assets_accessed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "predict", "replay", "score", "verify_score"))
    phase = parser.parse_args().phase
    require(sys.executable == PYTHON, "Use the existing shuangxing environment")
    if phase != "prepare":
        pools = threadpool_info()
        require(os.environ.get("STY", "").partition(".")[2] == SCREEN
                and pools and all(p["num_threads"] == 1 for p in pools)
                and resource.getrlimit(resource.RLIMIT_AS) == (MEMORY, MEMORY), "Unregistered resource settings")
    OUT.mkdir(mode=0o700, exist_ok=True)
    with (OUT / ".audit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        reg_path = OUT / "registration.json"
        reg = _registration()
        if phase == "prepare":
            _save_once(reg_path, reg)
            print(f"prepared={digest(reg_path)}", flush=True)
            return
        require(load(reg_path) == reg, "Frozen experiment registration differs")
        reg_sha = digest(reg_path)
        lists_path = OUT / "shortlists_frozen.json"
        replay_path = OUT / "shortlist_replay.json"
        analysis_path = OUT / "analysis.json"
        if phase == "predict":
            _save_once(lists_path, _lists(reg_sha))
            print(f"frozen={digest(lists_path)}", flush=True)
        else:
            replay = {"shortlist_lock_sha256": digest(lists_path), "registration_sha256": reg_sha,
                      "exact_replay": True, "replayed_cases": len(SEEDS)}
            if phase == "replay":
                _save_once(lists_path, _lists(reg_sha))
                _save_once(replay_path, replay)
            else:
                require(load(replay_path) == replay, "Separate-process shortlist replay missing")
                result = _score(reg_sha, replay["shortlist_lock_sha256"], load(lists_path))
                if phase == "score":
                    _save_once(analysis_path, result)
                else:
                    require(load(analysis_path) == result, "Score replay mismatch")
                    _save_once(OUT / "verification.json", {**replay, "score_replayed": True,
                               "analysis_sha256": digest(analysis_path), "shortlist_replay_sha256": digest(replay_path)})
                print({k: result[k] for k in ("status", "original_covered", "proposed_covered", "rescues", "regressions")}, flush=True)
        check_hashes(ROOT, reg["source_sha256"])


if __name__ == "__main__":
    os.umask(0o077)
    main()
