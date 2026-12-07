"""Freeze and run paired C/U predictions on only the new development batch."""

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import sys
from tempfile import mkdtemp

import run_v4_cl_uniform_refit_20261124 as pilot
import run_v4_fresh_dev_batch_cu_20261124 as generation
import v4_fresh_dev_cu as experiment
from v4_candidate_artifacts import digest, load, require
from v4_f0_worker import namespace_ids


ROOT = experiment.ROOT
BATCH, ID, SCREEN, ARMS = experiment.BATCH, experiment.PREDICTION_ID, experiment.SCREEN, experiment.ARMS
DATA = ROOT / "data/v4_fresh_dev" / BATCH
PUBLIC = DATA / "payload/anonymous_stage"
RUN = ROOT / "runs" / ID
REG = ROOT / "reports" / f"{ID}_registration.json"
GENERATION = ROOT / "runs" / BATCH
LOCK = "predictions_frozen.json"
ORDER = "execution_order.jsonl"
PYTHON = "/home/ps/anaconda3/envs/shuangxing/bin/python"
APP = pilot.APP
executor = pilot.executor
save = pilot._save_atomic


@contextmanager
def _public_executor(run, data, public):
    """Reuse the frozen isolated worker, with no old-batch input as a default."""
    old = {key: getattr(executor, key) for key in ("RUN", "APP", "WORKER", "DATA", "PUBLIC")}
    executor.RUN, executor.APP, executor.WORKER = run, APP, "scripts/v4_cl_uniform_refit_worker.py"
    executor.DATA, executor.PUBLIC = data, public
    try:
        yield
    finally:
        for key, value in old.items():
            setattr(executor, key, value)


def _layout(registration):
    return [{"ordinal": i, "opaque_id": sid, "arm": arm}
            for i, (arm, sid) in enumerate(pilot._tasks(registration), 1)]


def _base_registration(contract, scenes):
    return {"roster": [row["opaque_id"] for row in scenes], "scenes": scenes,
            "arms": contract["arms"], "jobs": contract["jobs"], "scoring": contract["experiment"],
            "runtime": contract["runtime"], "source_sha256": contract["source_sha256"],
            "experiment_contract_sha256": experiment.execution_contract_sha256(contract),
            "execution_order": [{"opaque_id": row["opaque_id"],
                                 "arm_order": ["C", "U"] if row["index"] % 2 == 0 else ["U", "C"]}
                                for row in scenes],
            **contract["resources"]}


def _registration():
    contract = experiment.execution_contract()
    evidence = experiment.preflight_evidence(contract)
    generation_reg, receipt_path = GENERATION / "registration.json", GENERATION / "generation_receipt.json"
    registered, receipt = load(generation_reg), load(receipt_path)
    require(not os.path.lexists(GENERATION / "stopped.json")
            and registered["contract"] == generation.contract()
            and registered["experiment_contract"] == contract
            and registered["engineering_preflight_sha256"] == evidence
            and registered["formal_payload_scores_or_key_mounted"] is False
            and registered["catalog_replay_receipt_sha256"] == experiment.CATALOG_SHA256
            and receipt["registration_sha256"] == digest(generation_reg)
            and receipt["status"] == generation.STATUS and receipt["batch_id"] == BATCH
            and receipt["families"] == 32 and receipt["frames"] == 3904
            and receipt["dedup"]["known_families"] == 156 and receipt["dedup"]["new_families"] == 32
            and receipt["data_path"] == DATA.relative_to(ROOT).as_posix()
            and receipt["anonymous_root"] == PUBLIC.relative_to(ROOT).as_posix()
            and receipt["formal_payload_scores_or_key_mounted"] is False
            and all(receipt[key] is False for key in generation.FLAGS),
            "C/U generation is incomplete or differs from the presampling contract")
    manifest_path, roster_path = DATA / "anonymous_manifest.json", DATA / "public_roster.json"
    manifest_hash, roster_hash = digest(manifest_path), digest(roster_path)
    require(manifest_hash == receipt["anonymous_manifest_sha256"] and roster_hash == receipt["public_roster_sha256"],
            "C/U public generation commitments changed")
    scenes = load(roster_path)
    require(len(scenes) == 32 and all(set(row) == {"opaque_id", "n", "index", "baseline_km"} for row in scenes)
            and [{k: row[k] for k in ("n", "index", "baseline_km")} for row in scenes]
            == registered["contract"]["slots"], "C/U public roster differs from the registered slots")
    registration = _base_registration(contract, scenes)
    roster = registration["roster"]
    require(len(set(roster)) == 32 and all(re.fullmatch(r"S[0-9]{4}", sid) for sid in roster)
            and PUBLIC.resolve() == PUBLIC and {p.name for p in PUBLIC.iterdir()} == set(roster)
            and [row["arm_order"][0] for row in registration["execution_order"]]
            == registered["contract"]["first_arms_in_slot_order"], "C/U roster or first-arm assignment differs")
    return {**registration, "kind": ID, "batch_id": BATCH, "role": "fresh_dev_only",
            "generation_registration_sha256": receipt["registration_sha256"],
            "generation_receipt_sha256": digest(receipt_path), "generation_qa_sha256": receipt["generation_qa_sha256"],
            "public_manifest_sha256": manifest_hash, "public_roster_sha256": roster_hash,
            "public_root": DATA.relative_to(ROOT).as_posix(), "may_open_truth": False,
            "may_score": False, "release_authorized": False}


def _input_key(registration):
    return (digest(REG) if registration["kind"] == ID else
            pilot.digest_value(registration))


def _snapshot(run, registration, manifest):
    """Publish setup atomically, so interruption cannot leave a partial active run."""
    require(not os.path.lexists(run), "C/U output already exists")
    stage = Path(mkdtemp(prefix=f".{run.name}.setup-", dir=run.parent))
    key = _input_key(registration)
    save(stage / "launch.json", {"screen": os.environ["STY"], "host_namespaces": namespace_ids(),
                                 "registration_sha256": key})
    for name in APP:
        dst = stage / "app" / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((ROOT / name).read_bytes())
        dst.chmod(0o444)
        require(digest(dst) == registration["source_sha256"][name], f"C/U worker source differs: {name}")
    for arm in ARMS:
        save(stage / f"{arm}_job.json", registration["jobs"][arm])
    save(stage / "public_manifest.json", manifest)
    save(stage / "public_frozen.json", {"registration_sha256": key,
                                       "manifest_sha256": digest(stage / "public_manifest.json")})
    stage.rename(run)


def _fresh_manifest(registration):
    require(digest(DATA / "anonymous_manifest.json") == registration["public_manifest_sha256"],
            "Registered public manifest changed")
    with _public_executor(RUN, DATA, PUBLIC):
        return executor._manifest(registration)


def _setup(run, registration, manifest):
    key = _input_key(registration)
    frozen = load(run / "public_frozen.json")
    require(frozen == {"registration_sha256": key, "manifest_sha256": digest(run / "public_manifest.json")}
            and load(run / "launch.json")["registration_sha256"] == key
            and load(run / "public_manifest.json") == manifest, "C/U public setup differs")
    require(pilot._files(run / "app") == {name: registration["source_sha256"][name] for name in APP},
            "C/U worker snapshot changed or contains extra files")
    for arm in ARMS:
        require(load(run / f"{arm}_job.json") == registration["jobs"][arm], "C/U job snapshot changed")


def _recover_task(run, registration, manifest, row):
    """Reuse a validated checkpoint or complete terminal; archive only unfinished attempts."""
    arm, sid, index = row["arm"], row["opaque_id"], row["ordinal"]
    checkpoint = run / "checkpoints" / f"{index:03}.json"
    pending = checkpoint.with_suffix(".json.pending")
    scene = run / arm / sid
    if checkpoint.is_file():
        require(load(checkpoint) == pilot._checkpoint(run, index, arm, sid),
                f"C/U committed checkpoint changed: {arm}/{sid}")
        return
    terminal = scene / "terminal.json"
    finished = terminal.is_file()
    if finished:
        try:
            load(terminal)
        except json.JSONDecodeError:
            # The executor writes a newline-terminated receipt. A truncated
            # write without a checkpoint is not a terminal, but keep the bytes.
            require(not terminal.read_bytes().endswith(b"\n"), f"Invalid C/U terminal: {arm}/{sid}")
            finished = False

    def archive(path, name):
        abandoned = run / "interrupted"
        abandoned.mkdir(exist_ok=True)
        archived = Path(mkdtemp(prefix=f"{index:03}-{arm}-{sid}-", dir=abandoned))
        path.rename(archived / name)

    if not finished:
        if scene.exists():
            archive(scene, "task")
        if pending.exists():
            archive(pending, "checkpoint.pending")
        executor._run_scene(arm, sid, run, manifest, registration)
    expected = pilot._checkpoint(run, index, arm, sid)
    if pending.exists():
        try:
            matches = load(pending) == expected
        except json.JSONDecodeError:
            matches = False
        if not matches:
            archive(pending, "checkpoint.pending")
    save(checkpoint, expected)


def _read_receipts(run, registration, manifest, *, replay_public_worker):
    receipts = {arm: {} for arm in ARMS}
    for arm in ARMS:
        for sid in registration["roster"]:
            folder = run / arm / sid
            terminal = pilot._terminal(folder, arm, sid)
            result = None
            if (folder / "verified_commit.json").is_file() and terminal["status"] != "wall_timeout":
                result = load(folder / "payload/result.json")
                if replay_public_worker:
                    require(executor._validate_result(run, sid, result, manifest["scenes"][sid], registration, arm)
                            == terminal["status"], f"C/U worker replay differs: {arm}/{sid}")
            receipts[arm][sid] = terminal, result
    return receipts


def _shared_receipts(receipts, roster):
    shared = {}
    for sid in roster:
        (c_terminal, c), (u_terminal, u) = (receipts[arm][sid] for arm in ARMS)
        shared[sid] = None
        if u is not None and u["prediction"] is not None:
            # U's saved pre-refit fits independently validate its same-shortlist/allocation contract.
            prediction = u["prediction"]
            diagnostics = prediction["diagnostics"]
            refit = diagnostics["uniform_refit"]
            local_base = {"input_hash": prediction["input_hash"], "diagnostics": {
                "ranked_beam": diagnostics["ranked_beam"], "candidates": refit["baseline_candidates"]}}
            pilot._uniform_receipt(prediction, local_base, "U")
        if c is None or u is None:
            continue
        require(c["tracking"] == u["tracking"] and c["admission"] == u["admission"],
                f"C/U front-end or admission differs: {sid}")
        shared[sid] = pilot.digest_value(c["tracking"])
        if c_terminal["status"] in ("candidate", "undetermined", "refused") and u_terminal["status"] != "worker_error":
            pilot._uniform_receipt(u["prediction"], c["prediction"], "U")
    return shared


def _lock_value(run, registration, layout, shared):
    artifacts = {arm: {} for arm in ARMS}
    for row in layout:
        ordinal, arm, sid = row["ordinal"], row["arm"], row["opaque_id"]
        current = pilot._checkpoint(run, ordinal, arm, sid)
        require(load(run / "checkpoints" / f"{ordinal:03}.json") == current,
                f"C/U checkpoint differs: {arm}/{sid}")
        artifacts[arm][sid] = current["artifacts_sha256"]
    return {"kind": "fresh_dev_cu_public_predictions_v1", "registration_sha256": _input_key(registration),
            "roster": registration["roster"], "arms": list(ARMS), "terminal_rows": len(layout),
            "launch_sha256": digest(run / "launch.json"), "public_frozen_sha256": digest(run / "public_frozen.json"),
            "execution_order_sha256": digest(run / ORDER), "scene_artifacts": artifacts,
            "shared_tracking_sha256": shared, "truth_opened": False}


def _prediction_guard():
    return (RUN.parent / f".{ID}.execution.lock").open("a")


def prepare():
    registration = _registration()
    if not REG.is_file():
        require(not os.path.lexists(RUN), "C/U run exists without the frozen registration")
    save(REG, registration)
    print(f"C_U_PREDICTION_REGISTERED families=32 sha256={digest(REG)}", flush=True)


def run():
    require(os.environ.get("STY", "").partition(".")[2] == SCREEN and sys.executable == PYTHON,
            "Use the dedicated C/U prediction screen and the shuangxing environment")
    with _prediction_guard() as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (RUN / LOCK).is_file():
            return verify()
        registration = load(REG)
        require(registration == _registration(), "C/U prediction registration changed")
        manifest = _fresh_manifest(registration)
        if not RUN.exists():
            _snapshot(RUN, registration, manifest)
        _setup(RUN, registration, manifest)
        (RUN / "checkpoints").mkdir(exist_ok=True)
        records = _layout(registration)
        with _public_executor(RUN, DATA, PUBLIC):
            for row in records:
                _recover_task(RUN, registration, manifest, row)
            receipts = _read_receipts(RUN, registration, manifest, replay_public_worker=False)
        shared = _shared_receipts(receipts, registration["roster"])
        pilot._publish_order(RUN, records)
        save(RUN / LOCK, _lock_value(RUN, registration, records, shared))
    print(f"C_U_PREDICTIONS_LOCKED families=32 tasks=64 sha256={digest(RUN / LOCK)}", flush=True)


def verify(*, replay_public_worker=True):
    registration = load(REG)
    require(registration == _registration(), "Registered C/U sources, setup or public generation changed")
    lock = load(RUN / LOCK)
    require(lock["registration_sha256"] == digest(REG) and lock["execution_order_sha256"] == digest(RUN / ORDER),
            "C/U prediction lock binding differs")
    layout = _layout(registration)
    require([json.loads(line) for line in (RUN / ORDER).read_text().splitlines()] == layout
            and all({path.name for path in (RUN / arm).iterdir()} == set(registration["roster"]) for arm in ARMS)
            and {path.name for path in (RUN / "checkpoints").iterdir()} == {f"{i:03}.json" for i in range(1, 65)},
            "C/U locked execution, checkpoints or terminal roster differs")
    manifest = _fresh_manifest(registration)
    _setup(RUN, registration, manifest)
    # Check the committed artifact hashes before reading payloads from them.
    require(lock == _lock_value(RUN, registration, layout, lock["shared_tracking_sha256"]),
            "C/U committed prediction receipts differ")
    with _public_executor(RUN, DATA, PUBLIC):
        receipts = _read_receipts(RUN, registration, manifest, replay_public_worker=replay_public_worker)
    require(lock["shared_tracking_sha256"] == _shared_receipts(receipts, registration["roster"]),
            "C/U locked shared input receipts differ")
    return registration, receipts


def _smoke_inputs(contract):
    parent = load(pilot.REG)
    # The runtime manifest binds arrays and window selection. The other
    # public_manifest_sha256 in the pilot registration binds the data store.
    old = pilot._manifest(parent)
    scenes = [row for row in parent["scenes"] if row["opaque_id"] in experiment.SMOKE_EXPECTED]
    registration = {**_base_registration(contract, scenes), "kind": "cu_public_implementation_smoke"}
    roster = registration["roster"]
    require(len(roster) == 2 and set(roster) == set(experiment.SMOKE_EXPECTED), "C/U smoke roster differs")
    manifest = {"roster": roster, "scenes": {sid: old["scenes"][sid] for sid in roster},
                "files": {path: value for path, value in old["files"].items() if path.split("/")[0] in roster}}
    return registration, manifest


def smoke():
    require(os.environ.get("STY", "").partition(".")[2] == experiment.PREFLIGHT_SCREEN and sys.executable == PYTHON,
            "C/U public smoke requires the dedicated engineering screen and shuangxing environment")
    registration, manifest = _smoke_inputs(experiment.execution_contract())
    roster = registration["roster"]
    root = experiment.SMOKE_SUMMARY.parent
    if root.exists():
        for path in sorted(root.iterdir()):
            require(path.name in {"launch.json", "public_frozen.json", "public_manifest.json", "C_job.json", "U_job.json",
                                  "app", "C", "U", "checkpoints", "interrupted", "summary.json", "summary.json.pending"},
                    "Unexpected C/U smoke artifact")
    else:
        _snapshot(root, registration, manifest)
    _setup(root, registration, manifest)
    (root / "checkpoints").mkdir(exist_ok=True)
    with _public_executor(root, pilot.source_runner.DATA, pilot.source_runner.PUBLIC):
        for item in _layout(registration):
            _recover_task(root, registration, manifest, item)
        receipts = _read_receipts(root, registration, manifest, replay_public_worker=True)
    shared = _shared_receipts(receipts, roster)
    require(all(value is not None for value in shared.values()), "C/U smoke must provide all public tracking receipts")
    terminals = {f"{arm}/{sid}": receipts[arm][sid][0] for arm in ARMS for sid in roster}
    require(all(terminal["status"] == experiment.SMOKE_EXPECTED[terminal["opaque_id"]]
                for terminal in terminals.values()), "C/U smoke must reproduce shared candidate and refusal")
    save(experiment.SMOKE_SUMMARY, {"passed": True, "truth_opened": False,
                                    "scope": "previously_used_public_input_only",
                                    "experiment_contract_sha256": registration["experiment_contract_sha256"],
                                    "terminals": terminals})
    print("C_U_PUBLIC_WORKER_SMOKE_VERIFIED families=2 tasks=4 (candidate and refusal in both arms)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "run", "verify", "smoke"))
    step = parser.parse_args().step
    require(sys.executable == PYTHON, "Use the shuangxing environment")
    if step == "verify":
        _, receipts = verify()
        print(f"C_U_PREDICTION_REPLAY_VERIFIED tasks={sum(map(len, receipts.values()))}; truth not opened", flush=True)
    else:
        {"prepare": prepare, "run": run, "smoke": smoke}[step]()


if __name__ == "__main__":
    os.umask(0o077)
    main()
