"""Read-only post-run audit of the versioned no-label dispatch-receipt smoke."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import run_v4_c_ua_factorial_dispatch_receipt_v2_20261201 as runner
from solver_dispatch_receipt_20261201 import canonical_fingerprint
from v4_candidate_artifacts import digest, load, require

ROOT = runner.ROOT
RUN = runner.RUN
FORBIDDEN = {"truth", "truth_files", "truth_mapping", "ground_truth", "evaluation",
             "evaluation_result", "label_access", "scoring_result"}
OLD_V4_LOCKS = {
    "runs/20261201_v4_c_ua_independent_replication_v4/predictions/predictions_frozen.json":
        "10dac9d842cbf9b1bed67287a54a5114e85fd81087aad58af28516969588e835",
    "runs/20261201_v4_c_ua_independent_replication_v4/scoring/evaluation_replay.json":
        "98702975fc3d5d2d624bb0b8234e7263ff3f6c2ec063762ac265b9ceae95e15e",
    "runs/20261201_v4_c_ua_independent_replication_v4/scoring/initial_evaluation.json":
        "913a28d650a29684cb5a5929c50d598566e5d6fc7a97569ed6e6e8deb1254737",
    "runs/20261201_v4_c_ua_independent_replication_v4/scoring/summary.json":
        "aa3df5a3e92f3280331129e3cdb162fe213096c51f42a728c27e1dbbe13287a0",
}


def _canonical_json_sha(value):
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    return sha256(payload).hexdigest()


def _receipt_integrity(receipt):
    require(isinstance(receipt, dict), "Dispatch receipt is not an object")
    require(receipt.get("kind") == "solver_dispatch_argument_receipt_v1", "Unexpected argument receipt kind")
    claimed = receipt.get("argument_set_sha256")
    unsigned = {key: value for key, value in receipt.items() if key != "argument_set_sha256"}
    require(claimed == _canonical_json_sha(unsigned), "Dispatch receipt content digest mismatch")
    return claimed


def _no_forbidden_keys(value, path="$", found=None):
    if found is None:
        found = []
    if isinstance(value, dict):
        for key, child in value.items():
            if key in FORBIDDEN:
                found.append(f"{path}.{key}")
            _no_forbidden_keys(child, f"{path}.{key}", found)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _no_forbidden_keys(child, f"{path}[{index}]", found)
    return found


def _audit_dispatch(result, arm, job):
    solver = runner.ARMS[arm][1]
    receipt = result["solver_receipt"]
    before, after = receipt.get("argument_receipt_before"), receipt.get("argument_receipt_after")
    require(receipt.get("argument_state_unchanged") is True and before == after,
            "Before/after dispatch receipts differ")
    arg_hash = _receipt_integrity(before)
    require(_receipt_integrity(after) == arg_hash and before.get("solver") == solver,
            "Dispatch solver identity differs")
    positional, keyword, context = before.get("positional_args"), before.get("keyword_args"), before.get("context")
    require(isinstance(positional, list) and isinstance(keyword, dict) and isinstance(context, dict),
            "Malformed normalized call arguments")
    require(len(positional) == (2 if solver == "C" else 4), "Wrong positional-argument count")
    require(positional[0].get("type") == "dataclass" and positional[0].get("arrays"),
            "Solver batch arrays are absent from the runtime receipt")
    require(context.get("tracking", {}).get("sha256") and context.get("camera", {}).get("sha256")
            and context.get("camera", {}).get("arrays"), "Tracking/camera context missing from receipt")
    require(context.get("solver_config", {}).get("sha256")
            == canonical_fingerprint(job["solver"])["sha256"], "Solver config context differs from job")
    require(before.get("deadline", {}).get("sha256"), "Deadline missing")
    binding = before.get("deadline_binding")
    if solver == "C":
        require(keyword.keys() == {"deadline", "subsets"}
                and binding == {"kind": "keyword", "key": "deadline"}
                and keyword["deadline"]["sha256"] == before["deadline"]["sha256"]
                and keyword["subsets"]["sha256"] == canonical_fingerprint(1)["sha256"]
                and positional[1]["sha256"] == canonical_fingerprint("norm_r2")["sha256"],
                "C call argument values/deadline binding differ")
        tracking_fp, camera_fp = context["tracking"]["sha256"], context["camera"]["sha256"]
    else:
        require(not keyword and binding == {"kind": "positional", "index": 3}
                and positional[1]["sha256"] == context["tracking"]["sha256"]
                and positional[2]["sha256"] == context["camera"]["sha256"]
                and positional[3]["sha256"] == before["deadline"]["sha256"],
                "UA call arguments/deadline binding differ")
        tracking_fp, camera_fp = positional[1]["sha256"], positional[2]["sha256"]
    return {
        "argument_set_sha256": arg_hash,
        "batch_sha256": positional[0]["sha256"],
        "tracking_sha256": tracking_fp,
        "camera_sha256": camera_fp,
        "deadline_sha256": before["deadline"]["sha256"],
        "solver_config_sha256": context["solver_config"]["sha256"],
    }


def audit():
    reg_path = RUN / "smoke_registration.json"
    result_path = RUN / "smoke_result.json"
    require(RUN.is_dir() and (RUN / "execution.lock").is_file(), "Missing registered execution artifacts")
    reg = load(reg_path)
    require(reg["batch_id"] == runner.ID and reg["release_authorized"] is False
            and reg["truth_access"] is False and reg["scoring"] is False,
            "Registration scope differs")
    require(digest(reg_path) == "c563d52e718be510b2e8ee025570f2c1ae40bdba15e7a3e4190c13c4e46127dd",
            "Registration digest differs")
    require(digest(result_path) == "b8db70e431b2477978b0cc69d2ea05124206553a7df933e5e75a9b87c3725b2f",
            "Smoke-result digest differs")
    require(digest(Path(runner.__file__).resolve()) == reg["host_runner_sha256"], "Host runner source changed")
    for rel, expected in reg["app_source_sha256"].items():
        require(digest(ROOT / rel) == expected and digest(RUN / "app" / rel) == expected,
                f"Source/snapshot pin differs: {rel}")
    for rel, expected in reg["test_source_sha256"].items():
        require(digest(ROOT / rel) == expected, f"Test source pin differs: {rel}")
    require(digest(runner.PUBLIC_MANIFEST) == reg["public_manifest_sha256"], "Public manifest changed")
    require(reg["base_smoke_audit_sha256"] == runner.BASE_SMOKE_AUDIT_SHA256,
            "Base engineering smoke audit pin differs")

    for rel, expected in OLD_V4_LOCKS.items():
        require(digest(ROOT / rel) == expected, f"Previously frozen V4 artifact changed: {rel}")
    for rel, expected in reg["inputs"][runner.ROSTER[0]]["files"].items():
        require(digest(runner.PUBLIC / rel) == expected, f"Public input hash differs: {rel}")
    for sid in runner.ROSTER[1:]:
        for rel, expected in reg["inputs"][sid]["files"].items():
            require(digest(runner.PUBLIC / rel) == expected, f"Public input hash differs: {rel}")

    output = load(result_path)
    require(output["kind"] == "v4_c_ua_factorial_dispatch_receipt_engineering_smoke_result_v1"
            and output["decision"] == "PASS_ENGINEERING_ONLY_NO_PERFORMANCE_CLAIM"
            and output["truth_opened"] is False and output["scoring_performed"] is False
            and output["formal_data_modified"] is False and output["prediction_locks_modified"] is False,
            "Smoke output scope or decision differs")
    forbidden = _no_forbidden_keys(output)
    require(not forbidden, "Forbidden label/evaluation fields: " + ", ".join(forbidden))

    expected_task_ids = {(sid, arm) for sid in runner.ROSTER for arm in runner.ARMS}
    observed_task_ids = set()
    solver_invocations = 0
    worker_walls = []
    summaries = output["results"]
    for sid in runner.ROSTER:
        require(set(summaries[sid]) == set(runner.ARMS), f"Arm roster differs: {sid}")
        for arm in runner.ARMS:
            observed_task_ids.add((sid, arm))
            scene = RUN / arm / sid
            terminal = load(scene / "terminal.json")
            payload = scene / "payload/result.json"
            require(terminal["status"] == "smoke_pass" and terminal["returncode"] == 0
                    and terminal["opaque_id"] == sid and terminal["arm"] == arm
                    and 0 < terminal["worker_wall_s"] < reg["resource_contract"]["wall_s"]
                    and terminal["payload_sha256"] == digest(payload), f"Task terminal/payload differs: {sid}/{arm}")
            worker_walls.append(terminal["worker_wall_s"])
            require((scene / "worker.stderr.log").stat().st_size == 0
                    and (scene / "worker.stdout.log").stat().st_size == 0,
                    f"Worker emitted stdout/stderr: {sid}/{arm}")
            result = load(payload)
            summary = summaries[sid][arm]
            frontend, solver = runner.ARMS[arm]
            require(result["kind"] == "v4_c_ua_factorial_dispatch_receipt_engineering_smoke_v1"
                    and result["opaque_id"] == sid and result["arm"] == arm
                    and result["frontend_factor"] == frontend and result["solver_factor"] == solver,
                    f"Worker result identity differs: {sid}/{arm}")
            require(result["truth_opened"] is False and result["scoring_performed"] is False
                    and not _no_forbidden_keys(result), f"Worker result contains forbidden scope: {sid}/{arm}")
            require(result["arrays"] == reg["inputs"][sid]["arrays"]
                    and result["job_sha256"] == reg["job_sha256"][arm], f"Input/job digest differs: {sid}/{arm}")
            resources = result["resources"]
            require(resources["address_space_limits"] == [2**31, 2**31]
                    and resources["file_size_limits"] == [reg["resource_contract"]["file_bytes"]] * 2
                    and set(resources["library_threads"]) == {1} and resources["opencv_threads"] == 1
                    and 0 < resources["worker_peak_rss_kib"] <= reg["resource_contract"]["memory_bytes"] // 1024,
                    f"Worker resource contract differs: {sid}/{arm}")
            tp = resources["threadpool_receipt"]
            require(tp["decision"] == "PASS_RUNTIME_THREADPOOL_CROSSCHECK" and tp["issues"] == []
                    and len(tp["direct_libraries"]) == 3 and len(tp["scanner_libraries"]) == 3,
                    f"Threadpool receipt failed: {sid}/{arm}")
            direct = {row["path"]: row for row in tp["direct_libraries"]}
            scanned = {row["path"]: row["num_threads"] for row in tp["scanner_libraries"]}
            require(set(direct) == set(scanned) and all(scanned[p] == 1
                    and direct[p]["getters"] and set(direct[p]["getters"].values()) == {1}
                    for p in direct), f"Threadpool inventory/count differs: {sid}/{arm}")
            require(resources["runtime"] == {
                "numpy": reg["runtime"]["numpy"], "python": reg["runtime"]["python"],
                "python_executable": "/runtime/bin/python", "threadpoolctl": reg["runtime"]["threadpoolctl"]},
                f"Worker runtime differs: {sid}/{arm}")

            admitted = result["admission"]["admitted"]
            require(summary["admitted"] == admitted and summary["threadpool_decision"] == tp["decision"],
                    f"Summary and payload differ: {sid}/{arm}")
            prediction = result["prediction"]
            require((prediction is None) is (not admitted), f"Admission/prediction handoff differs: {sid}/{arm}")
            require(summary["admission_sha256"] == canonical_fingerprint(result["admission"])["sha256"]
                    and summary["raw_batch_sha256"] == result["admission"].get("raw_batch_sha256"),
                    f"Admission summary digest differs: {sid}/{arm}")
            if admitted:
                solver_invocations += 1
                require(prediction["confirmation_policy"] == "candidate_only"
                        and prediction["state"] in ("candidate_only", "undetermined"),
                        f"Candidate-only policy differs: {sid}/{arm}")
                dispatch = _audit_dispatch(result, arm, load(RUN / f"{arm}_job.json"))
                require(summary["dispatch_hashes"] == dispatch, f"Dispatch summary digest differs: {sid}/{arm}")
            else:
                require(result["solver_receipt"]["dispatch"] == "skipped_not_admitted"
                        and summary["dispatch_hashes"] is None, f"Refused case reached solver: {sid}/{arm}")

    require(observed_task_ids == expected_task_ids and len(observed_task_ids) == 8,
            "Task roster incomplete")
    pairs = {"C": ("FC_SC", "FC_SU"), "UA": ("FU_SC", "FU_SU")}
    pair_audit = {}
    for sid in runner.ROSTER:
        pair_audit[sid] = {}
        for frontend, (left, right) in pairs.items():
            a, b = summaries[sid][left], summaries[sid][right]
            require(a["admitted"] == b["admitted"]
                    and a["admission_sha256"] == b["admission_sha256"]
                    and a["raw_batch_sha256"] == b["raw_batch_sha256"],
                    f"Paired solver upstream admission differs: {sid}/{frontend}")
            if not a["admitted"]:
                require(a["dispatch_hashes"] is None and b["dispatch_hashes"] is None,
                        f"Rejected pair unexpectedly contains dispatch receipts: {sid}/{frontend}")
                pair_audit[sid][frontend] = {"admitted": False, "solver_comparison_observable": False}
            else:
                ah, bh = a["dispatch_hashes"], b["dispatch_hashes"]
                require(all(ah[key] == bh[key] for key in ("batch_sha256", "tracking_sha256", "camera_sha256")),
                        f"Runtime solver-paired values differ: {sid}/{frontend}")
                require(ah["solver_config_sha256"] != bh["solver_config_sha256"],
                        f"Solver factor configs do not differ: {sid}/{frontend}")
                pair_audit[sid][frontend] = {
                    "admitted": True, "solver_comparison_observable": True,
                    "batch_sha256": ah["batch_sha256"],
                    "tracking_sha256": ah["tracking_sha256"],
                    "camera_sha256": ah["camera_sha256"],
                    "solver_configs_differ": True,
                }
    require(pair_audit == output["paired_runtime_dispatch_audit"], "Paired runtime audit differs")
    require(observed_task_ids == expected_task_ids, "Unexpected output roster")

    v1 = RUN.parent / "20261201_v4_c_ua_factorial_dispatch_receipt_smoke_v1"
    require(digest(v1 / "smoke_registration.json") == reg["supersedes_preserved_attempt"]["registration_sha256"]
            and digest(v1 / "FC_SC/S8878/terminal.json") == reg["supersedes_preserved_attempt"]["first_terminal_sha256"],
            "Earlier failed attempt was not preserved")
    return {
        "kind": "v4_c_ua_factorial_dispatch_receipt_smoke_readonly_audit_v1",
        "batch_id": reg["batch_id"],
        "decision": "PASS_ENGINEERING_ONLY_NO_PERFORMANCE_CLAIM",
        "registration_sha256": digest(reg_path),
        "smoke_result_sha256": digest(result_path),
        "tasks_verified": len(observed_task_ids),
        "solver_dispatches_verified": solver_invocations,
        "max_worker_wall_s": max(worker_walls),
        "truth_opened": False,
        "scoring_performed": False,
        "worker_solver_invoked_by_audit": False,
        "threadpool_warnings": 0,
        "paired_runtime_dispatch_audit": pair_audit,
        "previous_v4_frozen_artifacts_unchanged": OLD_V4_LOCKS,
        "preserved_v1_attempt": reg["supersedes_preserved_attempt"],
        "limitations": [
            "This is a two-family public engineering smoke, not a performance sample; no accuracy/recall claim is supported.",
            "The runtime receipt hashes argument values and array content without exposing private object values; it does not prove lack of transient mutation that is fully restored before the after-snapshot.",
            "Thread-pool inventory is recorded in each actual worker after imports and before data processing; it does not measure OS scheduler activity or libraries loaded later by an unforeseen lazy code path.",
            "S6762 under the UA frontend is refused by admission, so the UA-frontend solver contrast is unobservable for that family.",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write a new JSON audit receipt; never overwrites")
    args = parser.parse_args(argv)
    receipt = audit()
    rendered = json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.out is None:
        print(rendered, end="")
    else:
        with args.out.open("x", encoding="utf-8") as stream:
            stream.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
