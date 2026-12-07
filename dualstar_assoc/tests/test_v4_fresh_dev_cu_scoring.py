"""Mock-only tests for the independent C/U scoring boundary."""

import importlib
import json
from pathlib import Path
import sys
import types

import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))


def _contract():
    return {
        "protocol": {"stage_reason_order": [
            ["input_or_time", ["INPUT_INVALID", "NO_COMPLETE_PAIRING", "TIME_OFF_TARGET"]],
            ["front_end", ["NO_COMPLETE_TRACKS", "MISSING_OBSERVATION"]],
            ["admission", ["N_UNSUPPORTED"]],
            ["solver", ["WORKER_ERROR", "SOLVER_TIMEOUT", "NO_FEASIBLE_CANDIDATE"]],
        ]},
        "version": "v4-fresh-development-cu-v1",
        "screening_gate": {
            "minimum_exact_scene_gain": 1,
            "maximum_scene_losses": 0,
            "maximum_fp_difference": 0,
            "maximum_new_timeout_numeric_or_process_failures": 0,
        },
        "primary_k2": {
            "arms": ["C", "U"],
            "scene_denominator": "all_registered_families",
            "selected_exposures": [
                {"target_s": 44.0, "frame_a": 22, "frame_b": 22,
                 "time_a_s": 44.0, "time_b_s": 44.0},
                {"target_s": 76.0, "frame_a": 38, "frame_b": 38,
                 "time_a_s": 76.0, "time_b_s": 76.0},
            ],
        },
        "conditional_k3": {"selected_exposures": []},
    }


def _install_modules(monkeypatch):
    runner = types.ModuleType("run_v4_fresh_dev_cu_20261124")
    runner.BATCH = "20261124_v4_fresh_dev_cu_v1"
    runner.LOCK = "predictions_frozen.json"
    runner.SCREEN = "shuangxing_v4_fresh_dev_cu_20261124"
    runner.ROOT = Path("/tmp/cu-test-root")
    runner.DATA = runner.ROOT / "data"
    runner.PUBLIC = runner.DATA / "payload" / "anonymous_stage"
    runner.RUN = runner.ROOT / "run"
    runner.REG = runner.ROOT / "registration.json"
    runner.verify = lambda **kwargs: (_ for _ in ()).throw(AssertionError("verify not installed"))

    cl = types.ModuleType("v4_fresh_dev_cu")
    cl.ARMS = ("C", "U")
    cl.LOCK_TERMINAL_STATES = (
        "candidate", "refused", "undetermined", "solver_timeout", "wall_timeout", "worker_error")
    cl.configuration = _contract
    cl.verify_prediction_lock = lambda lock, **kwargs: None
    cl.three_epoch_eligibility = lambda *args, **kwargs: (False, "missing_middle_observations")
    cl.paired_uncertainty = lambda rows: {"families": len(rows["C"]),
                                                   "bootstrap": {"count": len(rows["C"])},
                                                   "exact_sign_test": {}}

    monkeypatch.setitem(sys.modules, runner.__name__, runner)
    monkeypatch.setitem(sys.modules, cl.__name__, cl)
    sys.modules.pop("run_v4_fresh_dev_cu_scoring_20261124", None)
    scorer = importlib.import_module("run_v4_fresh_dev_cu_scoring_20261124")
    monkeypatch.setattr(scorer, "_camera", lambda path: object())
    monkeypatch.setattr(scorer, "_admit", lambda *args: (None, {"admitted": False}))
    return scorer, runner, cl


def _row(sid, exact, fp=0, *, terminal="candidate", diagnostics=None):
    return {
        "opaque_id": sid,
        "terminal": terminal,
        "diagnostics": diagnostics or {},
        "score": {"scene_exact": exact, "edges": {"FP": fp}},
    }


def test_no_prediction_lock_rejects_before_private_read(tmp_path, monkeypatch):
    scorer, runner, cl = _install_modules(monkeypatch)
    runner.ROOT = tmp_path
    runner.RUN = tmp_path / "run"
    runner.REG = tmp_path / "registration.json"
    runner.RUN.mkdir()
    reg = {
        "arms": {"C": {}, "U": {}}, "jobs": {"C": {}, "U": {}},
        "roster": [f"S{i:04d}" for i in range(32)],
        "scenes": [{"opaque_id": f"S{i:04d}", "n": 6 if i < 16 else 8,
                    "baseline_km": .3 if i % 2 == 0 else 3., "index": i}
                   for i in range(32)],
        "scoring": cl.configuration(),
    }
    from v4_candidate_artifacts import write
    write(runner.REG, reg)
    private_reads = []
    original_read = scorer._read_generation
    monkeypatch.setattr(scorer, "_read_generation",
                        lambda *args, **kwargs: (private_reads.append((args, kwargs)),
                                                original_read(*args, **kwargs))[1])
    with pytest.raises((ValueError, FileNotFoundError)):
        scorer.evaluate()
    assert private_reads == []


def test_primary_direction_and_empty_conditional_do_not_change_gate(monkeypatch):
    scorer, _, cl = _install_modules(monkeypatch)
    rows = {"C": [], "U": []}
    for i in range(32):
        rows["C"].append(_row(f"S{i:04d}", i == 0))
        rows["U"].append(_row(f"S{i:04d}", i in (0, 1)))
    result = scorer._primary_comparison(rows, cl.configuration())
    assert result["gained"] == ["S0001"]
    assert result["lost"] == []
    assert result["scene_exact_difference"] == 1
    assert result["passed"] is True
    assert scorer._descriptive_comparison({"C": [], "U": []})["passed"] is None


def test_contact_set_must_contain_generation_and_all_32_scene_records(tmp_path, monkeypatch):
    scorer, runner, _ = _install_modules(monkeypatch)
    runner.RUN = tmp_path / "run"
    root = runner.RUN / "label_access" / "score"
    root.mkdir(parents=True)
    (root / "000_generation_qa.json").write_text("{}\n", encoding="utf-8")
    reg = {"roster": [f"S{i:04d}" for i in range(32)]}
    with pytest.raises(ValueError, match="contacts are incomplete"):
        scorer._contact_hashes(reg, "score")


def test_failure_stage_uses_uniform_refit_budget_without_reading_truth(monkeypatch):
    scorer, _, cl = _install_modules(monkeypatch)
    terminal = {"status": "undetermined"}
    result = {
        "admission": {"admitted": True},
        "prediction": {"diagnostics": {"uniform_refit": {"state": "deadline_exceeded"},
                                          "timed_out": True}},
    }
    score = {"window": "defined", "scene_exact": False}
    outcome = scorer.failure_stage(score, terminal, result, object(), cl.configuration(), admitted=None)
    assert outcome["stage"] == "solver"
    assert outcome["failure_class"] == "timeout"


def test_score_entry_rejects_existing_evaluation_artifact(tmp_path, monkeypatch):
    scorer, runner, _ = _install_modules(monkeypatch)
    runner.RUN = tmp_path / "run"
    runner.RUN.mkdir()
    (runner.RUN / scorer.EVALUATION).write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="already started"):
        scorer.evaluate()
