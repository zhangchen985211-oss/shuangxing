from hashlib import sha256
import importlib
from pathlib import Path
import shutil

import numpy as np
import pytest

from dualstar.io.v4_candidate import canonical_json
from test_v4_candidate import candidate_input, raw_view
from test_v4_tracklets import SID, SOURCE_SHA


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    return tuple(importlib.import_module(name) for name in
                 ("run_v4_candidate_train", "evaluate_v4_candidate_train", "v4_candidate_artifacts"))


def _job(runner, view):
    return {"selected_raw_view_sha256": sha256(canonical_json(view)).hexdigest(),
            "tracking_sha256": SOURCE_SHA, "configuration": runner.raw_configuration(),
            "runtime_versions": runner.runtime_versions()}


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="requires bwrap")
def test_v4_candidate_real_worker_only_mounts_one_public_view(tmp_path, modules):
    runner, _, art = modules
    host = runner.namespace_ids()
    for n_b, expected in ((5, True), (6, False)):
        view = raw_view(candidate_input(n_b=n_b))
        scene = tmp_path / str(n_b) / SID
        job = _job(runner, view)
        term = runner.run_one(SID, scene, view, job, host)
        assert term["status"] == "complete", (scene / "worker.log").read_text()
        assert term["isolation_verified"] and term["admitted"] is expected
        admission = art.load(scene / "payload/admission.json")
        assert all(admission["isolation"]["unavailable"].values()) and admission["opencv_threads"] == 1
        assert (scene / "payload/prediction.json").is_file() is expected
        assert "design_n" not in (scene / "job.json").read_text()


def test_interrupted_worker_keeps_frozen_placeholder_and_corruption_denies_truth(tmp_path, modules, monkeypatch):
    runner, evaluator, art = modules
    view = raw_view()
    scene = tmp_path / "scenes" / SID
    job = _job(runner, view)
    monkeypatch.setattr(runner, "_command", lambda *_: ["/usr/bin/false"])
    term = runner.run_one(SID, scene, view, job, runner.namespace_ids())
    assert term["status"] == "worker_error" and term["admitted"] is None and term["association_state"] is None
    reg, parent = tmp_path / "reg.json", tmp_path / "parent.json"
    art.write(parent, {"roster": {SID: 6}})
    art.write(reg, {"roster": [SID], "artifact_sha256": {}, "inputs": {SID: job}})
    art.write(tmp_path / art.LOCK_NAME, {"registration_sha256": art.digest(reg), "roster": [SID],
                                       "scene_artifacts": {SID: {n: art.digest(scene / n) for n in art.RECEIPT_FILES[:4]}}})
    art.verify_frozen(reg, tmp_path)
    (scene / "terminal.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(evaluator, "TRACKING_REG", parent)
    monkeypatch.setattr(evaluator, "_truth", lambda *_: pytest.fail("Evaluator opened truth before verifying frozen artifacts"))
    output = evaluator.evaluate(reg, tmp_path)
    assert output["status"] == "invalid" and "hash mismatch" in output["detail"]
    assert not output["truth_access_started"] and output["sequence_denominator"] == 1
    assert output["sequences"] == [{"opaque_id": SID, "scene_exact": None}]


def test_truth_loader_checks_original_file_integrity(tmp_path, modules, monkeypatch):
    _, evaluator, art = modules
    monkeypatch.setattr(evaluator, "DATASET", tmp_path)
    sequence = tmp_path / SID
    (sequence / "evaluation_only").mkdir(parents=True)
    files = {}
    for side in ("A", "B"):
        name = f"evaluation_only/{side}_truth.npz"
        path = sequence / name
        np.savez(path, time_s=[44., 76.], target_id=[1], visible_geometry=[[True], [True]], uv_px=[[[0., 1.]], [[0., 1.]]],
                 expected_e_on_sensor=[[20.], [20.]], nearest_visible_px=[[np.inf], [np.inf]])
        files[name] = {"bytes": path.stat().st_size, "sha256": art.digest(path)}
    art.write(sequence / "complete.json", {"sequence_id": SID, "files": files})
    cameras, hashes = evaluator._truth(SID)
    assert cameras["A"].historical == (frozenset({1}),) * 2 and len(hashes) == 3
    path.write_bytes(b"mismatch")
    with pytest.raises(ValueError, match="Truth artifact changed"):
        evaluator._truth(SID)


@pytest.mark.parametrize("bad", ["prediction_tamper", "without_admission", "confirmation"])
def test_prediction_integrity_preflight_keeps_roster(tmp_path, modules, monkeypatch, bad):
    _, evaluator, art = modules
    scene = tmp_path / "scenes" / SID
    (scene / "payload").mkdir(parents=True)
    (scene / "worker.log").touch()
    art.write(scene / "raw_view.json", {})
    art.write(scene / "job.json", {})
    art.write(scene / "terminal.json", {"status": "complete"})
    art.write(scene / "payload/admission.json", {"decision": {"admitted": bad != "without_admission"}})
    prediction = scene / "payload/prediction.json"
    art.write(prediction, {"confirmation_policy": "candidate_only",
                           "state": "confirmed_match" if bad == "confirmation" else "candidate_only"})
    reg, parent = tmp_path / "reg.json", tmp_path / "parent.json"
    art.write(parent, {"roster": {SID: 6}})
    art.write(reg, {"roster": [SID], "artifact_sha256": {},
                    "inputs": {SID: {"selected_raw_view_sha256": art.digest(scene / "raw_view.json")}}})
    art.write(tmp_path / art.LOCK_NAME, {"registration_sha256": art.digest(reg), "roster": [SID],
                                       "scene_artifacts": {SID: {n: art.digest(scene / n) for n in art.RECEIPT_FILES[:6]}}})
    if bad == "prediction_tamper":
        prediction.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(evaluator, "TRACKING_REG", parent)
    monkeypatch.setattr(evaluator, "_truth", lambda *_: pytest.fail("`_truth` called on broken predictions"))
    output = evaluator.evaluate(reg, tmp_path)
    assert output["status"] == "invalid" and not output["truth_access_started"]
    assert output["sequence_denominator"] == len(output["sequences"]) == 1
