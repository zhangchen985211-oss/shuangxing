"""Read-only integrity audit for the public-only 2x2 C/UA engineering smoke."""

import argparse
import hashlib
import json
from pathlib import Path

from v4_candidate_artifacts import require

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/20261201_v4_c_ua_factorial_engineering_smoke_v4"
PARENT = ROOT / "runs/20261201_v4_c_ua_independent_replication_v4"
ORIGINAL_LOCKS = {
    "predictions/predictions_frozen.json": "10dac9d842cbf9b1bed67287a54a5114e85fd81087aad58af28516969588e835",
    "scoring/initial_evaluation.json": "913a28d650a29684cb5a5929c50d598566e5d6fc7a97569ed6e6e8deb1254737",
    "scoring/evaluation_replay.json": "98702975fc3d5d2d624bb0b8234e7263ff3f6c2ec063762ac265b9ceae95e15e",
    "scoring/summary.json": "aa3df5a3e92f3280331129e3cdb162fe213096c51f42a728c27e1dbbe13287a0",
}
ARMS = {"FC_SC": ("C", "C"), "FC_SU": ("C", "UA"),
        "FU_SC": ("UA", "C"), "FU_SU": ("UA", "UA")}
ROSTER = ("S8878", "S6762")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit():
    reg = load(RUN / "smoke_registration.json")
    summary = load(RUN / "smoke_result.json")
    require(reg["batch_id"] == summary["batch_id"] == "20261201_v4_c_ua_factorial_engineering_smoke_v4"
            and reg["truth_access"] is False and reg["scoring"] is False
            and summary["truth_opened"] is False and summary["scoring_performed"] is False
            and summary["formal_data_modified"] is False and summary["prediction_locks_modified"] is False
            and summary["decision"] == "ENGINEERING_SMOKE_PASS_NO_PERFORMANCE_CLAIM",
            "Smoke scope/decision record differs")
    require(set(reg["arms"]) == set(summary["results"][ROSTER[0]]) == set(ARMS)
            and set(summary["results"]) == set(ROSTER), "Smoke roster or 2x2 arm set differs")
    require(reg["release_authorized"] is False and reg["output_policy"] == "candidate_only",
            "Smoke release/output policy differs")

    for rel, expected in reg["app_source_sha256"].items():
        require(digest(RUN / "app" / rel) == expected == digest(ROOT / rel),
                f"Snapshot/live source pin differs: {rel}")
    require(digest(ROOT / "scripts/run_v4_c_ua_factorial_smoke_20261201.py")
            == reg["host_runner_sha256"], "Host smoke runner changed after registration")

    by_scene = {}
    for sid in ROSTER:
        scene_record = reg["inputs"][sid]
        for rel, expected in scene_record["files"].items():
            require(digest(ROOT / "data/v4_fresh_dev/20261126_v4_uf_stratified_v1/payload/anonymous_stage" / rel)
                    == expected, f"Fixed public input pin differs: {sid}/{rel}")
        array_hashes, tracking_hashes = set(), {"C": set(), "UA": set()}
        factors = {}
        for arm, (front, solver) in ARMS.items():
            folder = RUN / arm / sid
            terminal = load(folder / "terminal.json")
            result_path = folder / "payload/result.json"
            result = load(result_path)
            factors[arm] = {"frontend": front, "solver": solver,
                            "status": terminal["status"], "returncode": terminal["returncode"],
                            "admitted": result["admission"]["admitted"],
                            "admission_reasons": result["admission"].get("reasons", []),
                            "candidate_state": result["prediction"]["state"] if result["prediction"] else None,
                            "elapsed_s": result["elapsed_s"],
                            "worker_wall_s": terminal["worker_wall_s"],
                            "solver_s": result["phase_s"]["solver"],
                            "fit_attempts": result["frontend_receipt"]["fit_attempts"],
                            "fit_accepted": result["frontend_receipt"]["fit_accepted"]}
            require(terminal["status"] == "smoke_pass" and terminal["returncode"] == 0
                    and terminal["payload_sha256"] == digest(result_path),
                    f"Uncommitted/failed smoke task: {arm}/{sid}")
            require(result["kind"] == "v4_c_ua_factorial_public_engineering_smoke_v1"
                    and result["arm"] == arm and result["frontend_factor"] == front
                    and result["solver_factor"] == solver,
                    f"Worker factor receipt differs: {arm}/{sid}")
            require(result["truth_opened"] is False and result["scoring_performed"] is False,
                    f"Truth/scoring scope receipt differs: {arm}/{sid}")
            if not result["admission"]["admitted"]:
                require(result["prediction"] is None, f"Refused input emitted a candidate: {arm}/{sid}")
            else:
                require(result["prediction"] is not None
                        and result["prediction"]["confirmation_policy"] == "candidate_only",
                        f"Invalid candidate-only output: {arm}/{sid}")
            iso = result["isolation"]
            require(iso["backend"] == "bwrap_unshare_all" and all(iso["read_only"].values())
                    and all(iso["unavailable"].values())
                    and not any("private_truth" in mount or "evaluation_only" in mount
                                for mount, _ in iso["mounts"]),
                    f"Isolation receipt differs: {arm}/{sid}")
            resources = result["resources"]
            require(resources["address_space_limits"] == [2**31, 2**31]
                    and resources["file_size_limits"] == [64 * 2**20, 64 * 2**20]
                    and set(resources["library_threads"]) == {1}
                    and resources["opencv_threads"] == 1
                    and 0 < resources["worker_peak_rss_kib"] < 2**31 // 1024,
                    f"Resource receipt differs: {arm}/{sid}")
            require(0 < result["elapsed_s"] < 60 and 0 < terminal["worker_wall_s"] < 60,
                    f"Worker exceeded the registered smoke wall limit: {arm}/{sid}")
            require(result["job_sha256"] == reg["job_sha256"][arm]
                    and digest(RUN / f"{arm}_job.json") == reg["job_sha256"][arm]
                    and result["arrays"] == scene_record["arrays"],
                    f"Job/input identity differs: {arm}/{sid}")
            array_hashes.add(scene_record["arrays_sha256"])
            tracking_hashes[front].add(result["frontend_receipt"]["tracking_frames_sha256"])
            job = load(RUN / f"{arm}_job.json")
            require(job["factorial_smoke"] == {"frontend": front, "solver": solver},
                    f"Frozen job factor differs: {arm}")
            if result["admission"]["admitted"]:
                require(result["solver_receipt"]["solver"] == solver
                        and result["prediction"]["method"] == job["solver"]["method"],
                        f"Executed solver differs from frozen factor: {arm}/{sid}")
            else:
                require(result["solver_receipt"]["dispatch"] == "skipped_not_admitted"
                        and result["phase_s"]["solver"] < 1e-4,
                        f"Solver ran after front-end refusal: {arm}/{sid}")
        require(len(array_hashes) == 1 and all(len(values) == 1 for values in tracking_hashes.values()),
                f"Paired inputs differ within a front-end factor: {sid}")
        by_scene[sid] = factors

    prior_hashes = {rel: digest(PARENT / rel) for rel in ORIGINAL_LOCKS}
    require(prior_hashes == ORIGINAL_LOCKS, "Prior locked V4 experiment artifact changed")
    warning_count = sum(
        "Exception ignored on calling ctypes callback function" in (RUN / arm / sid / "worker.log").read_text(
            encoding="utf-8", errors="replace")
        for arm in ARMS for sid in ROSTER)
    return {
        "kind": "v4_c_ua_factorial_smoke_readonly_audit_v3",
        "batch_id": reg["batch_id"],
        "decision": "PASS_ENGINEERING_ONLY_NO_PERFORMANCE_CLAIM",
        "truth_opened": False, "scoring_performed": False,
        "sample_families": list(ROSTER), "tasks_verified": 8,
        "arms": {arm: {"frontend": front, "solver": solver} for arm, (front, solver) in ARMS.items()},
        "results": by_scene,
        "threadpoolctl_callback_warnings": warning_count,
        "prior_v4_locked_hashes_unchanged": prior_hashes,
        "factor_inputs_identical_within_frontend": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rendered = json.dumps(audit(), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.out is None:
        print(rendered, end="")
    else:
        with args.out.open("x", encoding="utf-8") as stream:
            stream.write(rendered)


if __name__ == "__main__":
    main()
