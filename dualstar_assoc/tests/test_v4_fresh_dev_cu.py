"""Regression tests for public C/U prediction binding and interrupted tasks."""

from copy import deepcopy

import pytest

import run_v4_fresh_dev_cu_20261124 as runner
from v4_candidate_artifacts import digest, load, write


def _write_timeout(run, arm, sid):
    scene = run / arm / sid
    (scene / "payload").mkdir(parents=True)
    (scene / "worker.log").write_text("synthetic worker timeout\n")
    write(scene / "terminal.json", {"arm": arm, "opaque_id": sid, "status": "wall_timeout", "payload_sha256": {}})


def test_prediction_uses_only_bound_public_paths_and_restores_executor(tmp_path):
    executor = runner.executor
    before = executor.DATA, executor.PUBLIC, executor.WORKER
    with pytest.raises(RuntimeError, match="interrupted"):
        with runner._public_executor(tmp_path, tmp_path, tmp_path / "public"):
            assert executor.DATA == tmp_path
            assert executor.PUBLIC == tmp_path / "public"
            assert executor.WORKER == "scripts/v4_cl_uniform_refit_worker.py"
            raise RuntimeError("interrupted")
    assert (executor.DATA, executor.PUBLIC, executor.WORKER) == before


def test_registration_binds_generation_receipt_and_counterbalanced_layout(tmp_path, monkeypatch):
    generation = tmp_path / "generation"
    data = tmp_path / "data"
    public = data / "payload/anonymous_stage"
    generation.mkdir()
    public.mkdir(parents=True)
    for name, value in {"ROOT": tmp_path, "GENERATION": generation, "DATA": data, "PUBLIC": public}.items():
        monkeypatch.setattr(runner, name, value)
    contract = {"arms": {"C": {}, "U": {}}, "jobs": {"C": {}, "U": {}},
                "experiment": {}, "runtime": {}, "source_sha256": {}, "resources": {}}
    evidence = {"summary_sha256": "fixture"}
    monkeypatch.setattr(runner.experiment, "execution_contract", lambda: contract)
    monkeypatch.setattr(runner.experiment, "preflight_evidence", lambda _: evidence)
    design = runner.generation.contract()
    scenes = [{"opaque_id": f"S{i:04d}", **slot} for i, slot in enumerate(design["slots"])]
    for row in scenes:
        (public / row["opaque_id"]).mkdir()
    gen_reg = generation / "registration.json"
    write(gen_reg, {"contract": design, "experiment_contract": contract, "engineering_preflight_sha256": evidence,
                    "catalog_replay_receipt_sha256": runner.experiment.CATALOG_SHA256,
                    "formal_payload_scores_or_key_mounted": False})
    write(data / "public_roster.json", scenes)
    write(data / "anonymous_manifest.json", {})
    write(generation / "generation_receipt.json", {
        "registration_sha256": digest(gen_reg), "status": runner.generation.STATUS, "batch_id": runner.BATCH,
        "families": 32, "frames": 3904, "dedup": {"known_families": 156, "new_families": 32},
        "data_path": "data", "anonymous_root": "data/payload/anonymous_stage",
        "formal_payload_scores_or_key_mounted": False,
        "public_roster_sha256": digest(data / "public_roster.json"),
        "anonymous_manifest_sha256": digest(data / "anonymous_manifest.json"),
        "generation_qa_sha256": "not_opened", **runner.generation.FLAGS,
    })
    reg = runner._registration()
    layout = runner._layout(reg)
    assert len(layout) == 64
    assert [row["arm"] for row in layout[::2]] == design["first_arms_in_slot_order"]
    assert reg["generation_receipt_sha256"] == digest(generation / "generation_receipt.json")
    assert not reg["may_open_truth"]
    (data / "public_roster.json").write_text("[]\n")
    with pytest.raises(ValueError, match="generation commitments changed"):
        runner._registration()


def test_smoke_binds_runtime_manifest_not_generation_manifest(tmp_path, monkeypatch):
    parent_reg = tmp_path / "pilot_registration.json"
    runtime_manifest = tmp_path / "public_manifest.json"
    smoke_ids = list(runner.experiment.SMOKE_EXPECTED)
    roster = [*smoke_ids, "S9999"]
    write(runtime_manifest, {"roster": roster, "scenes": dict.fromkeys(roster, {}),
                             "files": {f"{sid}/algorithm_input/A.npz": "fixture" for sid in roster}})
    write(parent_reg, {"roster": roster, "scenes": [{"opaque_id": sid, "index": i}
                                                  for i, sid in enumerate(roster)],
                       "parent_public_manifest_sha256": digest(runtime_manifest),
                       "public_manifest_sha256": "other_generation_manifest"})
    monkeypatch.setattr(runner.pilot, "REG", parent_reg)
    monkeypatch.setattr(runner.pilot.source_runner, "RUN", tmp_path)
    contract = {"arms": {}, "jobs": {}, "experiment": {}, "runtime": {}, "source_sha256": {}, "resources": {}}
    reg, manifest = runner._smoke_inputs(contract)
    assert reg["roster"] == manifest["roster"] == smoke_ids
    assert set(manifest["files"]) == {f"{sid}/algorithm_input/A.npz" for sid in smoke_ids}
    runtime_manifest.write_text("{}\n")
    with pytest.raises(ValueError, match="public manifest changed"):
        runner._smoke_inputs(contract)


def test_checkpoint_resume_reuses_existing_terminals_and_archives_partial_task(tmp_path, monkeypatch):
    (tmp_path / "checkpoints").mkdir()
    completed = {"ordinal": 1, "opaque_id": "S0001", "arm": "C"}
    unfinished = {"ordinal": 2, "opaque_id": "S0001", "arm": "U"}
    _write_timeout(tmp_path, "C", "S0001")  # interruption before checkpoint commit
    (tmp_path / "checkpoints/001.json.pending").write_text('{"incomplete":')
    dirty = tmp_path / "U/S0001"
    dirty.mkdir(parents=True)
    (dirty / "worker.log").write_text("unfinished\n")
    (dirty / "terminal.json").write_text('{"opaque_id":')
    seen = []

    def run_scene(arm, sid, run, manifest, registration):
        seen.append((arm, sid))
        _write_timeout(run, arm, sid)

    monkeypatch.setattr(runner.executor, "_run_scene", run_scene)
    runner._recover_task(tmp_path, {}, {}, completed)
    runner._recover_task(tmp_path, {}, {}, unfinished)
    runner._recover_task(tmp_path, {}, {}, unfinished)
    assert seen == [("U", "S0001")]
    assert [p.read_text() for p in (tmp_path / "interrupted").glob("*/task/worker.log")] == ["unfinished\n"]
    assert [p.read_text() for p in (tmp_path / "interrupted").glob("*/checkpoint.pending")] == ['{"incomplete":']
    assert set(p.name for p in (tmp_path / "checkpoints").iterdir()) == {"001.json", "002.json"}
    for index in (1, 2):
        assert load(tmp_path / "checkpoints" / f"{index:03}.json")["terminal"] == "wall_timeout"
    (tmp_path / "U/S0001/worker.log").write_text("changed\n")
    with pytest.raises(ValueError, match="checkpoint changed"):
        runner._recover_task(tmp_path, {}, {}, unfinished)


def test_shared_frontend_mismatch_fails_closed():
    data = {arm: {"S0001": ({"status": "refused"}, {"tracking": {"id": 1},
                                                  "admission": {"admitted": False}, "prediction": None})}
            for arm in runner.ARMS}
    assert runner._shared_receipts(data, ["S0001"])["S0001"] is not None
    corrupted = deepcopy(data)
    corrupted["U"]["S0001"][1]["admission"]["admitted"] = True
    with pytest.raises(ValueError, match="front-end or admission differs"):
        runner._shared_receipts(corrupted, ["S0001"])
    data["U"]["S0001"] = {"status": "wall_timeout"}, None
    assert runner._shared_receipts(data, ["S0001"]) == {"S0001": None}
