"""Run and lock the expanded C/L-only fresh-development comparison."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import sys

import run_v4_fresh_dev_arms_20261123 as four_arm_runner
import v4_fresh_dev_arm_worker as worker
import v4_fresh_dev_cl as cl
from v4_candidate_artifacts import digest, load, require, write
from v4_f0_worker import namespace_ids


ROOT = Path(__file__).resolve().parents[1]
BATCH = "20261124_v4_fresh_dev_cl_v1"
ID = "20261124_v4_fresh_dev_cl_arms_v1"
SCREEN = "shuangxing_v4_fresh_dev_cl_20261124"
DATA = ROOT / "data/v4_fresh_dev" / BATCH
PUBLIC = DATA / "payload/anonymous_stage"
RUN = ROOT / "runs" / ID
REG = ROOT / "reports" / f"{ID}_registration.json"
LOCK = "predictions_frozen.json"
EXECUTION_LOG = "execution_order.jsonl"
SMOKE_RUN = ROOT / "runs/20261124_v4_fresh_dev_cl_smoke_v1"
PREFLIGHT_LOG = ROOT / "runs/logs/20261124_v4_fresh_dev_cl_preflight_screen.log"
MEMORY = four_arm_runner.MEMORY
WALL = four_arm_runner.WALL
OUTER = four_arm_runner.OUTER
FILE_BYTES = four_arm_runner.FILE_BYTES
APP = four_arm_runner.APP


@contextmanager
def _expanded_paths():
    """Adapt the frozen helpers without leaving their module state modified."""
    old_data, old_public = four_arm_runner.DATA, four_arm_runner.PUBLIC
    four_arm_runner.DATA, four_arm_runner.PUBLIC = DATA, PUBLIC
    try:
        yield
    finally:
        four_arm_runner.DATA, four_arm_runner.PUBLIC = old_data, old_public


def _runtime():
    return four_arm_runner._runtime()


def _source_hashes():
    paths = (*APP,
             "scripts/v4_fresh_dev_cl.py",
             "scripts/run_v4_fresh_dev_cl_20261124.py",
             "scripts/run_v4_fresh_dev_cl_scoring_20261124.py",
             "scripts/v4_fresh_dev_arm_scoring.py",
             "scripts/v4_fresh_dev_arms.py",
             "scripts/v4_fresh_dev_arm_worker.py",
             "scripts/run_v4_fresh_dev_cl_screen_20261124.sh",
             "scripts/run_v4_fresh_dev_cl_scoring_screen_20261124.sh",
             "scripts/run_v4_fresh_dev_cl_regression_screen_20261124.sh",
             "scripts/run_v4_fresh_dev_cl_pipeline_20261124.sh",
             "scripts/run_v4_fresh_dev_batch_cl_20261124.py",
             "scripts/run_v4_fresh_dev_batch_cl_screen_20261124.sh",
             "scripts/run_v4_fresh_dev_arms_20261123.py",
             "scripts/run_v4_fresh_dev_arms_scoring_20261123.py",
             "scripts/run_v4_1_dev_preflight.py",
             "scripts/run_v4_1_full_dev.py",
             "dualstar_assoc/tests/test_v4_fresh_dev_cl.py",
             "dualstar_assoc/tests/test_v4_fresh_dev_cl_scoring.py",
             "docs/审查附件/v4留轨迹短名单扩大开发验证规格_v0.2.md",
             "dualstar_assoc/dualstar/evaluation/v4_candidate_metrics.py",
             "dualstar_assoc/dualstar/search/assignment.py",
             "scripts/v4_1_dev_evaluate.py",
             "scripts/v4_1_g1_entry_qa.py")
    return {path: digest(ROOT / path) for path in dict.fromkeys(paths)}


def _jobs():
    return {arm: worker.job_config(arm) for arm in cl.ARMS}


def _preflight_evidence(source_sha256):
    files = (SMOKE_RUN / "summary.json", PREFLIGHT_LOG, PREFLIGHT_LOG.with_suffix(".log.exit"))
    evidence = {path.relative_to(ROOT).as_posix(): digest(path) for path in files}
    smoke = load(files[0])
    require(files[2].read_text().strip() == "0"
            and smoke["truth_opened"] is False
            and smoke["source_sha256"] == source_sha256
            and set(smoke["terminals"]) == set(cl.ARMS),
            "C/L engineering preflight did not pass for the exact experiment sources")
    return evidence


def _registration():
    receipt_path = ROOT / "runs" / BATCH / "generation_receipt.json"
    receipt = load(receipt_path)
    generation_registration = load(ROOT / "runs" / BATCH / "registration.json")
    sources = _source_hashes()
    require(receipt["registration_sha256"] == digest(ROOT / "runs" / BATCH / "registration.json")
            and generation_registration["experiment_source_sha256"] == sources
            and generation_registration["experiment_arms"] == cl.arm_configurations()
            and generation_registration["experiment_jobs"] == _jobs()
            and generation_registration["experiment_scoring"] == cl.configuration()
            and generation_registration["engineering_preflight_sha256"] == _preflight_evidence(sources)
            and generation_registration["experiment_runtime"] == _runtime(),
            "C/L experiment changed after the generation registration")
    require(receipt["status"] == "FRESH_DEV_GENERATED_QA_VERIFIED_NOT_SCORED"
            and receipt["batch_id"] == BATCH and receipt["families"] == 32
            and receipt["frames"] == 3904 and receipt["dedup"]["known_families"] == 124
            and receipt["data_path"] == DATA.relative_to(ROOT).as_posix()
            and receipt["anonymous_root"] == PUBLIC.relative_to(ROOT).as_posix()
            and receipt["formal_payload_scores_or_key_mounted"] is False
            and receipt["solver_invoked"] is False and receipt["scoring_authorized"] is False
            and receipt["release_authorized"] is False,
            "Expanded fresh-development batch is not a verified unscored input")
    require(digest(DATA / "public_roster.json") == receipt["public_roster_sha256"]
            and digest(DATA / "anonymous_manifest.json") == receipt["anonymous_manifest_sha256"],
            "Expanded public generation metadata differs from its verified receipt")
    rows = load(DATA / "public_roster.json")
    expected = tuple((n, i, .3 if i < 8 else 3.0) for n in (6, 8) for i in range(16))
    require(len(rows) == 32
            and all(set(row) == {"opaque_id", "n", "index", "baseline_km"} for row in rows)
            and tuple((row["n"], row["index"], row["baseline_km"]) for row in rows) == expected,
            "Expanded fresh roster or strata changed")
    ids = [row["opaque_id"] for row in rows]
    require(len(ids) == len(set(ids))
            and all(re.fullmatch(r"S[0-9]{4}", sid) for sid in ids)
            and {path.name for path in PUBLIC.iterdir()} == set(ids)
            and all((PUBLIC / sid / "algorithm_input").is_dir() for sid in ids),
            "Expanded public roster is incomplete")
    order = cl.planned_execution_order(rows)
    require([row["arm_order"][0] for row in order]
            == generation_registration["contract"]["first_arms_in_slot_order"],
            "Execution order differs from the presampling registration")
    return {
        "kind": ID,
        "role": "fresh_dev_only",
        "batch_id": BATCH,
        "roster": ids,
        "scenes": rows,
        "arms": cl.arm_configurations(),
        "jobs": _jobs(),
        "execution_order": order,
        "scoring": cl.configuration(),
        "wall_s": WALL,
        "outer_s": OUTER,
        "memory_bytes": MEMORY,
        "file_bytes": FILE_BYTES,
        "public_root": DATA.relative_to(ROOT).as_posix(),
        "public_manifest_sha256": digest(DATA / "anonymous_manifest.json"),
        "generation_receipt_sha256": digest(receipt_path),
        "source_sha256": sources,
        "runtime": _runtime(),
        "may_open_truth": False,
        "may_score": False,
        "release_authorized": False,
    }


def _manifest(reg):
    with _expanded_paths():
        return four_arm_runner._manifest(reg)


def _prepare():
    require(not any(os.path.lexists(path) for path in (RUN, REG)),
            "C/L registration or run already exists")
    write(REG, _registration())
    print(f"C/L registration frozen: {REG.relative_to(ROOT)}")


def _append_execution(stream, scene_id, arm, ordinal):
    row = {"ordinal": ordinal, "opaque_id": scene_id, "arm": arm}
    stream.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def _run():
    require(os.environ.get("STY", "").partition(".")[2] == SCREEN
            and sys.executable == "/home/ps/anaconda3/envs/shuangxing/bin/python",
            "Use the dedicated C/L prediction screen and shuangxing environment")
    require(REG.is_file() and not RUN.exists(), "Missing C/L registration or existing run")
    reg = load(REG)
    require(_registration() == reg and reg["source_sha256"] == _source_hashes(),
            "Registered C/L sources, runtime, configuration, or inputs changed")
    RUN.mkdir(mode=0o700)
    write(RUN / "launch.json", {"screen": os.environ["STY"], "host_namespaces": namespace_ids(),
                                 "registration_sha256": digest(REG)})
    for path in APP:
        destination = RUN / "app" / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((ROOT / path).read_bytes())
        require(digest(destination) == reg["source_sha256"][path],
                "Worker source snapshot changed")
    write(RUN / "public_manifest.json", _manifest(reg))
    for arm in cl.ARMS:
        write(RUN / f"{arm}_job.json", reg["jobs"][arm])
    write(RUN / "public_frozen.json", {
        "registration_sha256": digest(REG),
        "manifest_sha256": digest(RUN / "public_manifest.json"),
    })
    manifest = load(RUN / "public_manifest.json")
    with _expanded_paths(), (RUN / EXECUTION_LOG).open("x", encoding="utf-8") as stream:
        ordinal = 0
        for order in reg["execution_order"]:
            sid = order["opaque_id"]
            for arm in order["arm_order"]:
                ordinal += 1
                terminal = four_arm_runner._run_scene(arm, sid, RUN, manifest, reg)
                require(terminal["status"] in cl.LOCK_TERMINAL_STATES, "Invalid C/L terminal")
                _append_execution(stream, sid, arm, ordinal)
    shared_tracking = {}
    for sid in reg["roster"]:
        tracks = []
        for arm in cl.ARMS:
            folder = RUN / arm / sid
            result = folder / "payload/result.json"
            commit = folder / "verified_commit.json"
            if commit.is_file() and result.is_file() and load(folder / "terminal.json")["status"] != "wall_timeout":
                tracks.append(load(result)["tracking"])
        if len(tracks) == len(cl.ARMS):
            require(all(track == tracks[0] for track in tracks[1:]),
                    f"C/L public tracking differs for {sid}")
            shared_tracking[sid] = cl.tracking_digest(tracks[0])
        else:
            shared_tracking[sid] = None
    scene_artifacts = {
        arm: {sid: {path.relative_to(RUN / arm / sid).as_posix(): digest(path)
                    for path in (RUN / arm / sid).rglob("*") if path.is_file()}
              for sid in reg["roster"]}
        for arm in cl.ARMS
    }
    lock = cl.prediction_lock(
        registration_sha256=digest(REG),
        roster=reg["roster"],
        scene_artifacts=scene_artifacts,
        shared_tracking_sha256=shared_tracking,
    )
    lock["execution_order_sha256"] = digest(RUN / EXECUTION_LOG)
    lock["launch_sha256"] = digest(RUN / "launch.json")
    lock["public_frozen_sha256"] = digest(RUN / "public_frozen.json")
    write(RUN / LOCK, lock)
    print(f"C_L_PREDICTIONS_LOCKED: {len(reg['roster'])} scenes x 2 arms; truth unopened")


def _expected_execution_rows(reg):
    rows = []
    ordinal = 0
    for order in reg["execution_order"]:
        for arm in order["arm_order"]:
            ordinal += 1
            rows.append({"ordinal": ordinal, "opaque_id": order["opaque_id"], "arm": arm})
    return rows


def _smoke():
    require(os.environ.get('STY', '').partition('.')[2] == 'shuangxing_v4_fresh_dev_cl_preflight_20261124',
            'Use the C/L engineering preflight screen')
    run = SMOKE_RUN
    require(not run.exists(), 'C/L smoke output already exists')
    run.mkdir(mode=0o700)
    public = ROOT / 'data/v4_1_full_dev/20261120_v4_1_full_dev_v1/public'
    sid = 'S7877'
    sequence = four_arm_runner.read_public_sequence(public, sid)
    manifest = {
        'files': {f'{sid}/algorithm_input/{name}': digest(public / sid / 'algorithm_input' / name)
                  for name in ('A.npz', 'B.npz', 'camera.json')},
        'scenes': {sid: {'arrays': four_arm_runner.public_arrays(sequence)}},
    }
    jobs = _jobs()
    reg = {'arms': cl.arm_configurations(), 'jobs': jobs, 'runtime': _runtime()}
    write(run / 'launch.json', {'host_namespaces': namespace_ids(),
                                 'input_scope': 'previously_consumed_dev_public_only'})
    for path in APP:
        destination = run / 'app' / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((ROOT / path).read_bytes())
    for arm in cl.ARMS:
        write(run / f'{arm}_job.json', jobs[arm])
    old_public = four_arm_runner.PUBLIC
    four_arm_runner.PUBLIC = public
    try:
        rows = {arm: four_arm_runner._run_scene(arm, sid, run, manifest, reg) for arm in cl.ARMS}
    finally:
        four_arm_runner.PUBLIC = old_public
    require(all(row['status'] in ('candidate', 'refused', 'undetermined') for row in rows.values()),
            'C/L engineering smoke failed or timed out')
    results = {arm: load(run / arm / sid / 'payload/result.json') for arm in cl.ARMS}
    require(results['C']['tracking'] == results['L']['tracking'], 'C/L engineering tracking differs')
    write(run / 'summary.json', {'input_scope': 'previously_consumed_dev_public_only',
                                 'truth_opened': False, 'terminals': rows,
                                 'source_sha256': _source_hashes()})
    print('C_L_PUBLIC_WORKER_SMOKE_PASSED: independent workers and public receipts verified', flush=True)


def _verify():
    reg = load(REG)
    lock = load(RUN / LOCK)
    cl.verify_prediction_lock(lock, registration_sha256=digest(REG), roster=reg["roster"])
    require(_registration() == reg and reg["source_sha256"] == _source_hashes(),
            "C/L registration replay differs")
    require(lock["execution_order_sha256"] == digest(RUN / EXECUTION_LOG)
            and lock["launch_sha256"] == digest(RUN / "launch.json")
            and lock["public_frozen_sha256"] == digest(RUN / "public_frozen.json"),
            "C/L execution or public-lock evidence changed")
    actual_rows = [json.loads(line) for line in (RUN / EXECUTION_LOG).read_text().splitlines()]
    require(actual_rows == _expected_execution_rows(reg),
            "Actual C/L execution order differs from the registered order")
    frozen = load(RUN / "public_frozen.json")
    manifest = load(RUN / "public_manifest.json")
    require(frozen["registration_sha256"] == digest(REG)
            and frozen["manifest_sha256"] == digest(RUN / "public_manifest.json")
            and _manifest(reg) == manifest,
            "C/L public input lock changed")
    for path in APP:
        require(digest(RUN / "app" / path) == reg["source_sha256"][path],
                "C/L worker source snapshot changed")
    for arm in cl.ARMS:
        require(load(RUN / f"{arm}_job.json") == reg["jobs"][arm], "C/L arm job changed")
        require({path.name for path in (RUN / arm).iterdir()} == set(reg["roster"]),
                "C/L terminal roster differs from registration")
        for sid in reg["roster"]:
            folder = RUN / arm / sid
            files = {path.relative_to(folder).as_posix(): digest(path)
                     for path in folder.rglob("*") if path.is_file()}
            require(files == lock["scene_artifacts"][arm][sid], "C/L scene artifact changed after lock")
            terminal = load(folder / "terminal.json")
            require(terminal["opaque_id"] == sid and terminal["arm"] == arm
                    and terminal["status"] in cl.LOCK_TERMINAL_STATES,
                    "Invalid C/L locked terminal")
            payload = folder / "payload"
            require({path.name: digest(path) for path in payload.iterdir() if path.is_file()}
                    == terminal["payload_sha256"], "C/L terminal payload hashes differ")
            commit_file, result_file = folder / "verified_commit.json", payload / "result.json"
            if commit_file.is_file():
                commit, result = load(commit_file), load(result_file)
                with _expanded_paths():
                    state = four_arm_runner._validate_result(RUN, sid, result, manifest["scenes"][sid], reg, arm)
                require(commit["result_sha256"] == digest(result_file)
                        and commit["disposition"] == state
                        and terminal["status"] in (state, "wall_timeout"),
                        "C/L worker commit is invalid")
            else:
                require(terminal["status"] in ("worker_error", "wall_timeout"),
                        "Missing C/L worker commit")
    shared_tracking = {}
    for sid in reg["roster"]:
        tracks = []
        for arm in cl.ARMS:
            folder = RUN / arm / sid
            if ((folder / "verified_commit.json").is_file()
                    and load(folder / "terminal.json")["status"] != "wall_timeout"):
                tracks.append(load(folder / "payload/result.json")["tracking"])
        if len(tracks) == len(cl.ARMS):
            require(all(track == tracks[0] for track in tracks[1:]),
                    f"C/L locked tracking differs for {sid}")
            shared_tracking[sid] = cl.tracking_digest(tracks[0])
        else:
            shared_tracking[sid] = None
    require(shared_tracking == lock["shared_tracking_sha256"],
            "C/L shared tracking lock differs")
    print("C/L prediction lock replay verified; truth remains unopened")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("prepare", "run", "verify", "smoke"))
    step = parser.parse_args().step
    if step == "prepare":
        _prepare()
    elif step == "run":
        _run()
    elif step == 'smoke':
        _smoke()
    else:
        _verify()


if __name__ == "__main__":
    os.umask(0o077)
    main()
