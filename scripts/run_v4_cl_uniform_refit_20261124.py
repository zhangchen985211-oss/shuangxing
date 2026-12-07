"""Register, run, and verify the same-batch C/U uniform-refit pilot."""

from contextlib import contextmanager
import fcntl
import json
import math
import os
from pathlib import Path
import sys

import run_v4_fresh_dev_arms_20261123 as executor
import run_v4_fresh_dev_cl_20261124 as source_runner
import v4_cl_uniform_refit_worker as worker
from dualstar.baselines import g0_v4_uniform_refit as uniform
from v4_candidate_artifacts import digest, load, require, write


ROOT = Path(__file__).resolve().parents[1]
ID = "20261124_v4_cl_uniform_refit_pilot_v1"
SCREEN = "shuangxing_v4_cl_uniform_refit_pilot_20261124"
RUN = ROOT / "runs" / ID
REG = ROOT / "reports" / f"{ID}_registration.json"
SMOKE = ROOT / "runs" / "20261124_v4_cl_uniform_refit_smoke_v1"
LOCK = "predictions_frozen.json"
ORDER = "execution_order.jsonl"
STATES = ("candidate", "refused", "undetermined", "solver_timeout", "wall_timeout", "worker_error")
APP = tuple(dict.fromkeys((*executor.APP,
                           "dualstar_assoc/dualstar/baselines/g0_v4_uniform_refit.py",
                           "scripts/v4_cl_uniform_refit_worker.py")))
ARMS = ("C", "U")


@contextmanager
def _executor_configuration(run, app):
    old = {name: getattr(executor, name) for name in ("RUN", "APP", "WORKER", "DATA", "PUBLIC")}
    executor.RUN, executor.APP, executor.WORKER = run, app, "scripts/v4_cl_uniform_refit_worker.py"
    executor.DATA, executor.PUBLIC = source_runner.DATA, source_runner.PUBLIC
    try:
        yield
    finally:
        for name, value in old.items():
            setattr(executor, name, value)


def _source_hashes():
    paths = (*APP,
             "scripts/run_v4_cl_uniform_refit_20261124.py",
             "scripts/v4_cl_uniform_refit_pilot_scoring.py",
             "scripts/run_v4_cl_uniform_refit_scoring_20261124.py",
             "scripts/v4_cl_uniform_refit_pilot_screen_20261124.sh",
             "scripts/v4_cl_uniform_refit_pilot_scoring_screen_20261124.sh",
             "scripts/v4_cl_uniform_refit_smoke_screen_20261124.sh",
             "scripts/run_v4_fresh_dev_arms_20261123.py",
             "scripts/run_v4_1_dev_preflight.py",
             "scripts/run_v4_fresh_dev_cl_20261124.py",
             "scripts/run_v4_fresh_dev_arms_scoring_20261123.py",
             "dualstar_assoc/dualstar/evaluation/v4_candidate_metrics.py",
             "dualstar_assoc/tests/test_v4_cl_uniform_refit_pilot.py",
             "dualstar_assoc/tests/test_v4_cl_uniform_refit_pilot_scoring.py",
             "docs/审查附件/v4统一局部重拟合已用开发试点规格_v0.1.md")
    return {path: digest(ROOT / path) for path in dict.fromkeys(paths)}


def _pilot_jobs():
    baseline = worker.job_config("C")
    candidate = worker.job_config("U")
    require(baseline["exposures"] == candidate["exposures"]
            and baseline["tracking"] == candidate["tracking"]
            and baseline["admission"] == candidate["admission"],
            "C/U differ outside the registered solver")
    return {"C": baseline, "U": candidate}


def _source_registration():
    parent = load(source_runner.REG)
    require(source_runner._registration() == parent, "Parent C/L source registration differs")
    return parent


def _registration():
    parent = _source_registration()
    parent_lock = load(source_runner.RUN / LOCK)
    evaluation_lock = load(source_runner.RUN / "evaluation_lock.json")
    public_lock = load(source_runner.RUN / "public_frozen.json")
    jobs = _pilot_jobs()
    scenes = parent["scenes"]
    order = [{"opaque_id": row["opaque_id"],
              "arm_order": ["C", "U"] if row["index"] % 2 == 0 else ["U", "C"]}
             for row in scenes]
    require(parent_lock["registration_sha256"] == digest(source_runner.REG)
            and evaluation_lock["evaluation_sha256"] == digest(source_runner.RUN / "evaluation.json")
            and evaluation_lock["prediction_lock_sha256"] == digest(source_runner.RUN / LOCK)
            and evaluation_lock["public_eligibility_sha256"] == digest(source_runner.RUN / "three_epoch_eligibility.json")
            and parent_lock["public_frozen_sha256"] == digest(source_runner.RUN / "public_frozen.json")
            and public_lock["manifest_sha256"] == digest(source_runner.RUN / "public_manifest.json")
            and parent_lock["roster"] == parent["roster"] and len(parent["roster"]) == len(set(parent["roster"])) == 32
            and jobs["C"] == parent["jobs"]["C"], "Parent evaluation or C worker configuration differs")
    return {
        "kind": ID,
        "role": "posthoc_used_synthetic_dev_full_roster_pilot",
        "batch_id": parent["batch_id"],
        "parent_registration_sha256": digest(source_runner.REG),
        "parent_prediction_lock_sha256": digest(source_runner.RUN / LOCK),
        "parent_public_manifest_sha256": public_lock["manifest_sha256"],
        "frozen_evaluation_sha256": digest(source_runner.RUN / "evaluation.json"),
        "frozen_evaluation_lock_sha256": digest(source_runner.RUN / "evaluation_lock.json"),
        "public_eligibility_sha256": digest(source_runner.RUN / "three_epoch_eligibility.json"),
        "roster": parent["roster"],
        "scenes": scenes,
        "arms": {"C": parent["arms"]["C"], "U": uniform.configuration()},
        "jobs": jobs,
        "execution_order": order,
        "scoring": {
            "primary": "all_32_registered_scenes_two_epoch_locked_score",
            "conditional": "same_existing_26_scene_three_epoch_public_eligibility",
            "gate": {"minimum_net_scene_exact_gain": 1, "maximum_scene_losses": 0,
                     "maximum_fp_increase": 0, "maximum_new_timeout_numeric_or_process_failures": 0},
            "truth_source": "existing_locked_evaluation_only_after_complete_C_U_prediction_lock",
            "formal_test_access": False,
        },
        "wall_s": executor.WALL,
        "outer_s": executor.OUTER,
        "memory_bytes": executor.MEMORY,
        "file_bytes": executor.FILE_BYTES,
        "public_root": parent["public_root"],
        "public_manifest_sha256": parent["public_manifest_sha256"],
        "source_sha256": _source_hashes(),
        "runtime": source_runner._runtime(),
        "may_open_truth_archive": False,
        "may_read_raw_images_in_scoring": False,
        "may_score_before_prediction_lock": False,
        "release_authorized": False,
    }


def _manifest(registration):
    path = source_runner.RUN / "public_manifest.json"
    require(digest(path) == registration["parent_public_manifest_sha256"], "Parent public manifest changed")
    manifest = load(path)
    require(manifest["roster"] == registration["roster"], "Parent public manifest roster differs")
    return manifest


def _prepare():
    registration = _registration()
    if REG.exists():
        require(load(REG) == registration, "Uniform-refit pilot registration changed")
    else:
        require(not RUN.exists(), "Existing pilot directory without registration")
        write(REG, registration)
    print(f"UNIFORM_REFIT_PILOT_REGISTERED sha256={digest(REG)} roster={len(registration['roster'])}")


def _write_run_inputs(registration, run):
    run.mkdir(mode=0o700)
    write(run / "launch.json", {"screen": os.environ.get("STY"),
                                "host_namespaces": source_runner.namespace_ids(),
                                "registration_sha256": digest(REG)})
    for path in APP:
        destination = run / "app" / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((ROOT / path).read_bytes())
        destination.chmod(0o444)
        require(digest(destination) == registration["source_sha256"][path],
                f"Source snapshot differs: {path}")
    write(run / "public_manifest.json", _manifest(registration))
    for arm, config in registration["jobs"].items():
        write(run / f"{arm}_job.json", config)
    write(run / "public_frozen.json", {
        "registration_sha256": digest(REG),
        "manifest_sha256": digest(run / "public_manifest.json"),
        "parent_public_prediction_lock_sha256": digest(source_runner.RUN / LOCK),
    })


def _files(folder):
    return {path.relative_to(folder).as_posix(): digest(path)
            for path in folder.rglob("*") if path.is_file() or path.is_symlink()}


def _setup(registration, run):
    frozen = load(run / "public_frozen.json")
    launch = load(run / "launch.json")
    manifest = load(run / "public_manifest.json")
    require(frozen == {"registration_sha256": digest(REG),
                       "manifest_sha256": digest(run / "public_manifest.json"),
                       "parent_public_prediction_lock_sha256": registration["parent_prediction_lock_sha256"]}
            and launch["registration_sha256"] == digest(REG) and manifest == _manifest(registration),
            "Pilot source or public input setup differs")
    for path in APP:
        require(digest(run / "app" / path) == registration["source_sha256"][path],
                f"Frozen worker source changed: {path}")
    for arm in ARMS:
        require(load(run / f"{arm}_job.json") == registration["jobs"][arm], f"Job changed: {arm}")
    return manifest


def _terminal(folder, arm, sid):
    terminal = load(folder / "terminal.json")
    require(terminal["arm"] == arm and terminal["opaque_id"] == sid and terminal["status"] in STATES,
            f"Invalid pilot terminal: {arm}/{sid}")
    payload = {path.name: digest(path) for path in (folder / "payload").iterdir()}
    require(set(payload) <= {"result.json", "result.pending"} and payload == terminal["payload_sha256"],
            f"Terminal payload differs: {arm}/{sid}")
    commit_path = folder / "verified_commit.json"
    if commit_path.is_file():
        commit = load(commit_path)
        require(commit["result_sha256"] == payload.get("result.json")
                and terminal["status"] in (commit["disposition"], "wall_timeout"),
                f"Verified commit differs: {arm}/{sid}")
        if terminal["status"] != "wall_timeout":
            require(0 <= commit["wall_s"] <= terminal["verified_commit_wall_s"] < executor.WALL,
                    f"Verified commit missed the shared deadline: {arm}/{sid}")
    else:
        require(terminal["status"] in ("wall_timeout", "worker_error"), f"Missing commit: {arm}/{sid}")
    return terminal


def _checkpoint(run, ordinal, arm, sid):
    folder = run / arm / sid
    terminal = _terminal(folder, arm, sid)
    return {"ordinal": ordinal, "opaque_id": sid, "arm": arm, "terminal": terminal["status"],
            "artifacts_sha256": _files(folder)}


def _save_atomic(path, value):
    pending = path.with_suffix(path.suffix + ".pending")
    if path.exists():
        require(load(path) == value, f"Published artifact changed: {path.name}")
        return
    if pending.exists():
        try:
            if load(pending) == value:
                pending.rename(path)
                return
        except (OSError, ValueError):
            pass
        history = path.parent / "interrupted"
        history.mkdir(exist_ok=True)
        revision = sum(1 for item in history.iterdir() if item.name.startswith(pending.name + "."))
        pending.rename(history / f"{pending.name}.{revision}")
    write(pending, value)
    with pending.open("rb") as stream:
        os.fsync(stream.fileno())
    pending.rename(path)


def _recoverable_task(run, registration, manifest, ordinal, arm, sid):
    folder = run / arm / sid
    checkpoint = run / "checkpoints" / f"{ordinal:03}.json"
    pending = checkpoint.with_suffix(".json.pending")
    if checkpoint.exists():
        row = load(checkpoint)
        require(row == _checkpoint(run, ordinal, arm, sid), f"Committed task changed: {arm}/{sid}")
        return row
    if (folder / "terminal.json").is_file():
        # A finished old terminal may have landed just before the controller stopped.
        row = _checkpoint(run, ordinal, arm, sid)
    else:
        if folder.exists() or pending.exists():
            history = run / "interrupted"
            history.mkdir(exist_ok=True)
            revision = sum(1 for path in history.iterdir() if path.name.startswith(f"{ordinal:03}-"))
            archive = history / f"{ordinal:03}-{arm}-{sid}-{revision}"
            archive.mkdir()
            if folder.exists():
                folder.rename(archive / "task")
            if pending.exists():
                pending.rename(archive / "checkpoint.pending")
        _run_scene(arm, sid, registration, manifest, run)
        row = _checkpoint(run, ordinal, arm, sid)
    _save_atomic(checkpoint, row)
    return row


def _run_scene(arm, sid, registration, manifest, run):
    with _executor_configuration(run, APP):
        try:
            return executor._run_scene(arm, sid, run, manifest, registration)
        except ValueError:
            folder = run / arm / sid
            terminal_path = folder / "terminal.json"
            if not terminal_path.is_file():
                raise
            terminal = load(terminal_path)
            if terminal.get("status") != "receipt_invalid":
                raise
            original = folder / "terminal.receipt_invalid.json"
            require(not original.exists(), f"Receipt-invalid evidence already exists: {arm}/{sid}")
            terminal_path.rename(original)
            terminal["reported_status"] = terminal["status"]
            terminal["status"] = "worker_error"
            terminal["error"] = (terminal.get("error") or "Invalid worker receipt")[:1000]
            write(terminal_path, terminal)
            return terminal


def _publish_order(run, rows):
    path = run / ORDER
    pending = path.with_suffix(path.suffix + ".pending")
    expected = "".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rows).encode()

    def preserve_partial(candidate):
        if not candidate.exists():
            return
        current = candidate.read_bytes()
        require(expected.startswith(current), "Interrupted execution-order artifact is not a valid prefix")
        history = run / "interrupted"
        history.mkdir(exist_ok=True)
        revision = sum(1 for item in history.iterdir() if item.name.startswith(candidate.name + "."))
        candidate.rename(history / f"{candidate.name}.{revision}")

    if path.exists():
        current = path.read_bytes()
        if current != expected:
            preserve_partial(path)
        else:
            preserve_partial(pending)
            return
    if pending.exists():
        current = pending.read_bytes()
        if current == expected:
            pending.rename(path)
            return
        preserve_partial(pending)
    with pending.open("xb") as stream:
        stream.write(expected)
        stream.flush()
        os.fsync(stream.fileno())
    pending.rename(path)


def _lock_run(registration, run, order_rows):
    artifacts = {arm: {} for arm in ARMS}
    for row in order_rows:
        artifacts[row["arm"]][row["opaque_id"]] = row["artifacts_sha256"]
    shared = {}
    for sid in registration["roster"]:
        results = []
        for arm in ARMS:
            result_path = run / arm / sid / "payload/result.json"
            commit = run / arm / sid / "verified_commit.json"
            terminal = load(run / arm / sid / "terminal.json")
            if result_path.is_file() and commit.is_file() and terminal["status"] != "wall_timeout":
                results.append(load(result_path)["tracking"])
        require(len(results) < 2 or results[0] == results[1], f"C/U tracking differs for {sid}")
        shared[sid] = digest_value(results[0]) if len(results) == 2 else None
    lock = {"registration_sha256": digest(REG), "roster": registration["roster"],
            "arms": list(ARMS), "execution_order_sha256": digest(run / ORDER),
            "launch_sha256": digest(run / "launch.json"),
            "public_frozen_sha256": digest(run / "public_frozen.json"),
            "scene_artifacts": artifacts, "shared_tracking_sha256": shared,
            "terminal_rows": len(order_rows)}
    _save_atomic(run / LOCK, lock)
    return lock


def digest_value(value):
    import hashlib
    from dualstar.io.v4_candidate import canonical_json
    return hashlib.sha256(canonical_json(value)).hexdigest()


def _run():
    require(os.environ.get("STY", "").partition(".")[2] == SCREEN
            and sys.executable == "/home/ps/anaconda3/envs/shuangxing/bin/python",
            "Use the dedicated uniform-refit pilot screen and shuangxing environment")
    registration = load(REG)
    require(registration == _registration(), "Pilot registration changed")
    require(load(SMOKE / "summary.json")["source_sha256"] == registration["source_sha256"]
            and load(SMOKE / "summary.json")["passed"] is True,
            "Uniform-refit public worker smoke has not passed for these sources")
    with (RUN.parent / f".{ID}.execution.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (RUN / LOCK).is_file():
            _verify()
            return
        if not RUN.exists():
            _write_run_inputs(registration, RUN)
        manifest = _setup(registration, RUN)
        (RUN / "checkpoints").mkdir(exist_ok=True)
        rows = [_recoverable_task(RUN, registration, manifest, ordinal, arm, sid)
                for ordinal, (arm, sid) in enumerate(_tasks(registration), 1)]
        _publish_order(RUN, rows)
        lock = _lock_run(registration, RUN, rows)
    print(f"UNIFORM_REFIT_PILOT_PREDICTIONS_LOCKED families={len(registration['roster'])} "
          f"tasks={len(rows)} lock_sha256={digest(RUN / LOCK)} shared_frames={sum(lock['shared_tracking_sha256'][sid] is not None for sid in registration['roster'])}")


def _tasks(registration):
    return [(arm, row["opaque_id"]) for row in registration["execution_order"] for arm in row["arm_order"]]


def _original_result(sid, parent_lock):
    folder = source_runner.RUN / "C" / sid
    require(_files(folder) == parent_lock["scene_artifacts"]["C"][sid], f"Frozen parent task changed: {sid}")
    return load(folder / "payload/result.json")


def _verify(*, replay_public_worker=True):
    registration = load(REG)
    require(registration == _registration(), "Pilot registration, parent input, source or runtime changed")
    run = RUN
    lock = load(run / LOCK)
    require(lock["registration_sha256"] == digest(REG)
            and lock["execution_order_sha256"] == digest(run / ORDER)
            and lock["launch_sha256"] == digest(run / "launch.json")
            and lock["public_frozen_sha256"] == digest(run / "public_frozen.json"),
            "Pilot run lock binding differs")
    manifest = _setup(registration, run)
    expected_order = [_checkpoint(run, i, arm, sid) for i, (arm, sid) in enumerate(_tasks(registration), 1)]
    actual_order = [json.loads(line) for line in (run / ORDER).read_text().splitlines()]
    require(actual_order == expected_order and lock["terminal_rows"] == len(expected_order)
            and all(row == load(run / "checkpoints" / f"{row['ordinal']:03}.json") for row in expected_order),
            "Pilot execution order differs")
    require(set(lock["scene_artifacts"]) == set(ARMS)
            and lock["roster"] == registration["roster"], "Pilot lock roster differs")
    parent_lock = load(source_runner.RUN / LOCK)
    shared = {}
    receipts = {arm: {} for arm in ARMS}
    with _executor_configuration(run, APP):
        for arm in ARMS:
            require({path.name for path in (run / arm).iterdir()} == set(registration["roster"])
                    == set(lock["scene_artifacts"][arm]),
                    f"Terminal roster differs: {arm}")
            for sid in registration["roster"]:
                folder = run / arm / sid
                require(_files(folder) == lock["scene_artifacts"][arm][sid],
                        f"Locked result artifacts changed: {arm}/{sid}")
                terminal = _terminal(folder, arm, sid)
                result_path = folder / "payload/result.json"
                commit_path = folder / "verified_commit.json"
                result = None
                if commit_path.is_file() and terminal["status"] != "wall_timeout":
                    result = load(result_path)
                    if replay_public_worker:
                        state = executor._validate_result(run, sid, result, manifest["scenes"][sid], registration, arm)
                        require(terminal["status"] == state, f"Worker result verification differs: {arm}/{sid}")
                    original = _original_result(sid, parent_lock)
                    require(result["tracking"] == original["tracking"] and result["admission"] == original["admission"],
                            f"Pilot front end differs from frozen C for {arm}/{sid}")
                    if terminal["status"] != "worker_error" and (arm == "U" or terminal["status"] != "solver_timeout"):
                        _uniform_receipt(result["prediction"], original["prediction"], arm)
                receipts[arm][sid] = (terminal, result)
        for sid in registration["roster"]:
            values = [result["tracking"] for arm in ARMS for _, result in (receipts[arm][sid],) if result is not None]
            require(len(values) < 2 or values[0] == values[1], f"Locked C/U tracking differs: {sid}")
            shared[sid] = digest_value(values[0]) if len(values) == 2 else None
    require(shared == lock["shared_tracking_sha256"], "Locked shared tracking digest differs")
    print(f"UNIFORM_REFIT_PILOT_VERIFY passed tasks={len(expected_order)} "
          f"complete={sum(row['terminal'] in ('candidate', 'refused', 'undetermined') for row in expected_order)}")
    return registration, receipts


def _smoke():
    require(os.environ.get("STY", "").partition(".")[2] == "shuangxing_v4_cl_uniform_refit_smoke_20261124",
            "Use the dedicated public worker smoke screen")
    registration = load(REG)
    require(registration == _registration() and not SMOKE.exists(),
            "Missing, changed, or previously executed pilot smoke")
    _write_run_inputs(registration, SMOKE)
    manifest = load(SMOKE / "public_manifest.json")
    terminals = {}
    for sid in ("S5481", "S1500"):
        old = _original_result(sid, load(source_runner.RUN / LOCK))
        for arm in ARMS:
            term = _run_scene(arm, sid, registration, manifest, SMOKE)
            require(term["status"] == "candidate", f"Pilot public worker smoke failed: {arm}/{sid}")
            result = load(SMOKE / arm / sid / "payload/result.json")
            require(result["tracking"] == old["tracking"] and result["admission"] == old["admission"],
                    f"Pilot public worker smoke differs from the C front end: {arm}/{sid}")
            if arm == "C":
                require(result["prediction"]["predicted_mapping"] == old["prediction"]["predicted_mapping"],
                        f"Pilot baseline identity changed: {sid}")
            _uniform_receipt(result["prediction"], old["prediction"], arm)
            terminals[f"{arm}/{sid}"] = term
    write(SMOKE / "summary.json", {"scope": "previously_used_public_input_only", "truth_opened": False,
                                   "passed": True, "source_sha256": registration["source_sha256"],
                                   "terminals": terminals})
    print("UNIFORM_REFIT_PUBLIC_WORKER_SMOKE_PASSED families=2 tasks=4")


def _uniform_receipt(prediction, original, arm):
    if prediction is None:
        require(original is None, "Missing admitted pilot prediction")
        return
    require(original is not None and prediction["input_hash"] == original["input_hash"],
            "Pilot public input differs from original C")
    extra = prediction["diagnostics"].get("uniform_refit")
    if arm == "U" and extra is not None and extra["state"] == "baseline_timeout":
        require(prediction["diagnostics"]["timed_out"] and prediction["state"] == "undetermined"
                and not prediction["predicted_mapping"] and not extra["per_mapping"],
                "Partial baseline refit published a candidate")
        return
    require(_same_ordered_costs(prediction["diagnostics"]["ranked_beam"], original["diagnostics"]["ranked_beam"], "rank_J"),
            "Pilot public input or rank-32 candidates differ from original C")
    if arm == "C":
        same_j = (prediction["J"] == original["J"] if None in (prediction["J"], original["J"])
                  else math.isclose(prediction["J"], original["J"], rel_tol=1e-9, abs_tol=1e-7))
        require(prediction["predicted_mapping"] == original["predicted_mapping"]
                and same_j,
                "C replay differs from its frozen prediction")
        return
    require(extra is not None and _same_ordered_costs(extra["baseline_candidates"], original["diagnostics"]["candidates"], "J"),
            "Uniform refit changed the original C baseline fitting")
    if extra["state"] == "complete":
        require(extra["expected_starts"] == len(original["diagnostics"]["ranked_beam"]) * uniform.STARTS_PER_MAPPING
                and extra["extra_refinement_attempts"] == extra["expected_starts"]
                and [row["mapping_columns"] for row in extra["per_mapping"]]
                    == [row["mapping_columns"] for row in original["diagnostics"]["ranked_beam"]]
                and all(row["starts"] == uniform.STARTS_PER_MAPPING for row in extra["per_mapping"])
                and extra["extra_refinement_errors"] == sum(row["errors"] for row in extra["per_mapping"]),
                "Uniform local-start allocation differs")
        rows = prediction["diagnostics"]["candidates"]
        fits = {tuple(row["mapping_columns"]): row["J"] for row in rows}
        require(rows and len(fits) == len(rows) and list(fits.items()) == sorted(fits.items(), key=lambda item: (item[1], item[0]))
                and prediction["J"] == rows[0]["J"]
                and prediction["top2_gap"] == (rows[1]["J"] - rows[0]["J"] if len(rows) > 1 else None)
                and all(fits.get(tuple(row["mapping_columns"]), math.inf) <= row["J"] for row in extra["baseline_candidates"]),
                "Uniform refit did not preserve all baseline fits or chose an invalid winner")
    else:
        require(extra["state"] in ("no_baseline_pose", "deadline_exceeded")
                and prediction["state"] == "undetermined" and not prediction["predicted_mapping"],
                "Partial uniform refit published a candidate")


def _same_ordered_costs(left, right, name):
    return len(left) == len(right) and all(a["mapping_columns"] == b["mapping_columns"]
        and math.isclose(a[name], b[name], rel_tol=1e-9, abs_tol=1e-7) for a, b in zip(left, right))


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "run", "verify", "smoke"))
    step = parser.parse_args().step
    if step == "prepare":
        _prepare()
    elif step == "run":
        _run()
    elif step == "smoke":
        _smoke()
    else:
        _verify()


if __name__ == "__main__":
    os.umask(0o077)
    main()
