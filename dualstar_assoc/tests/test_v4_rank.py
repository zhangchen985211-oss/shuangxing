import importlib
from pathlib import Path
import shutil
import time

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dualstar.baselines import g0_v4, g0_v4_rank
from dualstar.geometry.essential import essential_from_pose
from dualstar.io.v4_candidate import canonical_json
from test_v4_candidate import admit, candidate_input, raw_view
from test_v4_tracklets import SID, SOURCE_SHA


@pytest.fixture
def pipeline(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    return tuple(importlib.import_module(name) for name in
                 ("run_v4_rank_train", "evaluate_v4_rank_train", "v4_candidate_artifacts"))


def test_normalization_and_matrix_direction():
    xyz = np.random.default_rng(1997).uniform([-.07, .03, 1.], [.1, .2, 2.], size=(14, 3))
    R = Rotation.from_rotvec([.03, -.12, .04]).as_matrix()
    t = np.array([.04, -.017, .018])
    a, ta = g0_v4_rank._normalize(xyz / np.linalg.norm(xyz, axis=1, keepdims=True))
    xyz_b = xyz @ R.T + t
    b, tb = g0_v4_rank._normalize(xyz_b / np.linalg.norm(xyz_b, axis=1, keepdims=True))
    for points in (a, b):
        np.testing.assert_allclose(points[:, :2].mean(axis=0), 0, atol=2e-15)
        assert np.linalg.norm(points[:, :2], axis=1).mean() == pytest.approx(np.sqrt(2))
    matrix = g0_v4_rank._rank2_matrix(a, ta, b, tb)
    truth = essential_from_pose(R, t)
    scaled = matrix * (np.sum(matrix * truth) / np.sum(matrix * matrix))
    np.testing.assert_allclose(scaled, truth, rtol=1e-10, atol=1e-10)


def test_linear_control_matches_frozen_implementation(pipeline):
    _, evaluator, _ = pipeline
    batch, decision = admit(raw_view())
    assert decision["admitted"]
    reference = g0_v4.solve_g0_v4(batch)
    actual = g0_v4_rank.solve(batch, "linear")
    assert reference["diagnostics"]["last_phase"] == actual["diagnostics"]["last_phase"] == "complete"
    assert evaluator._linear_replay(reference, actual)
    assert len(actual["diagnostics"]["ranked_beam"]) == g0_v4.BEAM_WIDTH


@pytest.mark.parametrize("arm", ["norm_e", "norm_r2"])
def test_sorting_only_changes_beam_order(arm, monkeypatch):
    batch, _ = admit(raw_view())
    ranking = sorted(g0_v4_rank._rankings(batch, arm, time.monotonic() + 60))
    assert len(ranking) == 120
    taken = []

    def fit(current, mapping, cost, stop, subsets, diagnostic):
        assert current is batch and subsets == 1
        taken.append((cost, mapping))
        return None

    monkeypatch.setattr(g0_v4_rank, "_fit_mapping", fit)
    pred = g0_v4_rank.solve(batch, arm)
    d = pred["diagnostics"]
    assert taken == ranking[:g0_v4.BEAM_WIDTH]
    assert d["mappings_completed"] == g0_v4.BEAM_WIDTH
    assert not d["candidates"] and pred["pose"] is None and pred["J"] is None and pred["predicted_mapping"] == []
    assert pred["state"] == "undetermined"


def test_expired_ranking_deadline_keeps_no_partial_beam():
    batch, _ = admit(raw_view())
    pred = g0_v4_rank.solve(batch, "norm_r2", deadline=time.monotonic())
    d = pred["diagnostics"]
    assert pred["state"] == "undetermined" and pred["reason_codes"] == ["SOLVER_TIMEOUT", "NO_FEASIBLE_CANDIDATE"]
    assert d["last_phase"] == "ranking" and d["mappings_ranked"] == d["mappings_started"] == 0 and not d["ranked_beam"]


def _job(runner, raw, arm):
    from hashlib import sha256
    return {"selected_raw_view_sha256": sha256(raw).hexdigest(), "tracking_sha256": SOURCE_SHA,
            **runner.arm_configuration(arm, 1), "runtime_versions": runner.runtime_versions()}


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="requires bwrap")
@pytest.mark.parametrize("arm,n_b", [("norm_r2", 5), ("norm_e", 6)])
def test_rank_worker_real_isolation_and_posed_witnesses(arm, n_b, tmp_path, pipeline):
    runner, evaluator, art = pipeline
    view = raw_view(candidate_input(n_b=n_b))
    raw = canonical_json(view)
    scene = tmp_path / SID
    job = _job(runner, raw, arm)
    term = runner.run_one(SID, scene, raw, job, runner.namespace_ids())
    assert term["status"] == "complete", (scene / "worker.log").read_text()
    assert term["isolation_verified"] and term["admitted"] is (n_b == 5)
    prediction = scene / "payload/prediction.json"
    assert prediction.exists() is (n_b == 5)
    if prediction.exists():
        batch, _ = admit(view)
        beam, fits = evaluator._check_prediction(art.load(prediction), batch, job["configuration"]["solver"])
        assert len(beam) == 32 and fits


def test_failed_worker_freezes_placeholder_and_lock_corruption_precedes_labels(tmp_path, pipeline, monkeypatch):
    runner, evaluator, art = pipeline
    run, reg = tmp_path / "run", tmp_path / "registration.json"
    raw = canonical_json(raw_view())
    job = _job(runner, raw, "norm_e")
    arm = "norm_e"
    host = runner.namespace_ids()
    monkeypatch.setattr(runner, "_command", lambda *_: ["/usr/bin/false"])
    scene = run / arm / "scenes" / SID
    term = runner.run_one(SID, scene, raw, job, host)
    assert term["status"] == "worker_error" and term["admitted"] is None and not term["isolation_verified"]
    inputs = {SID: {k: job[k] for k in ("selected_raw_view_sha256", "tracking_sha256")}}
    art.write(reg, {"kind": runner.KIND, "roster": [SID], "artifact_sha256": {}, "inputs": inputs,
                    "runtime_versions": job["runtime_versions"], "arms": {arm: runner.arm_configuration(arm, 1)}})
    reg_sha = art.digest(reg)
    art.write(run / "launch.json", {"registration_sha256": reg_sha, "host_namespaces": host})
    arm_lock = run / arm / art.LOCK_NAME
    art.write(arm_lock, {"registration_sha256": reg_sha, "arm": arm, "roster": [SID],
                         "scene_artifacts": {SID: {n: art.digest(scene / n) for n in art.RECEIPT_FILES[:4]}}})
    art.write(run / art.LOCK_NAME, {"registration_sha256": reg_sha, "launch_sha256": art.digest(run / "launch.json"),
                                   "arm_locks": {arm: art.digest(arm_lock)}})
    runner.verify_stage(reg, run)
    (scene / "terminal.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(evaluator, "_preflight", lambda *_: pytest.fail("Evaluator proceeded with a broken arm lock"))
    with pytest.raises(ValueError, match="hash mismatch"):
        evaluator.evaluate("rank", reg, run)


def test_seed_rule_and_prefix(pipeline):
    runner, evaluator, _ = pipeline

    def summary(in_beam, won, fp):
        return {"correct_in_beam": in_beam, "correct_anonymous_mapping": won, "edges": {"FP": fp},
                "worker_failures": 0, "solver_timeouts": 0}

    arms = {a: summary(1, 0, 15) for a in g0_v4_rank.ARMS}
    assert evaluator._seed_gate(arms, True, runner.SEED_RULE)["selected_arm"] is None
    arms["norm_e"] = summary(4, 1, 8)
    arms["norm_r2"] = summary(4, 1, 7)
    assert evaluator._seed_gate(arms, True, runner.SEED_RULE)["selected_arm"] == "norm_r2"
    assert evaluator._seed_gate(arms, False, runner.SEED_RULE)["selected_arm"] is None
    batch, _ = admit(raw_view())
    obs = batch.observations(tuple(range(len(batch.ids_a))))
    sub = []
    for n in (1, 4):
        _, diag = g0_v4_rank.pose_seeds(obs, input_hash=batch.input_hash, global_seed=g0_v4.SEED,
                                        seed_family=g0_v4.METHOD, five_point_subsets=n)
        sub.append([row["subset"] for row in diag["virtual_cameras"]])
    assert len(sub[1]) == 4 and sub[0] == sub[1][:1]
