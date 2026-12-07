from __future__ import annotations

from copy import deepcopy
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from dualstar.evaluation.exact_candidate_replay import propose_quaternion, replay_candidate
from dualstar.examples import create_artificial_example


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("audit_tca_quality", ROOT / "scripts/audit_tca_quality.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def _parents(tmp_path):
    # All four opaque IDs below refer to copies of a generated artificial scene.
    # This fixture never reads project research data.
    create_artificial_example(tmp_path / "example")
    public = tmp_path / "example/public/solver_input/artificial_permuted.jsonl"
    known = audit.read_json(tmp_path / "example/eval/known_pose.json")
    exact = replay_candidate(public, known["predicted_mapping"], propose_quaternion(known["R"]), known["t"])
    args = SimpleNamespace(coverage_registration=tmp_path / "coverage_registration.json",
                           candidate_registration=tmp_path / "candidate_registration.json",
                           coverage_run=tmp_path / "coverage", candidate_run=tmp_path / "candidates",
                           registration=tmp_path / "quality_registration.json", output=tmp_path / "quality")
    result_hashes, coverage_hashes, summaries, selected, candidates = {}, {}, {}, {}, {}
    for scene in audit.SCENES:
        path = args.candidate_run / f"{scene}.json"
        candidate = {"scene_id": scene, "candidate_sha256": "c" * 64,
                     "input_sha256": audit.sha256_file(public), "incumbent_version": 1, "exact": exact}
        audit.write_json(path, candidate)
        result_hashes[scene] = audit.sha256_file(path)
        ledger = args.coverage_run / f"{scene}_frontier.jsonl"
        ledger.parent.mkdir(parents=True, exist_ok=True)
        ledger.write_text("{}\n")
        summary = {"input_sha256": audit.sha256_file(public), "frontier_ledger": ledger.name,
                   "frontier_ledger_sha256": audit.sha256_file(ledger),
                   "candidate_exact_upper": exact["J_interval"]["upper"],
                   "minimum_current_leaf_competition_lower_integer": 0,
                   "competition_gap_lower_exact": {"numerator": "-1", "denominator": "1"}, **audit.FLAGS}
        audit.write_json(args.coverage_run / f"{scene}.json", summary)
        summaries[scene] = summary
        coverage_hashes[scene] = audit.sha256_file(args.coverage_run / f"{scene}.json")
        selected[scene] = {"public_input": str(public), "input_sha256": audit.sha256_file(public),
                           "candidate_result_relative": path.name, "candidate_result_sha256": result_hashes[scene],
                           "expected_incumbent_mapping_columns": exact["mapping_columns"], "expected_incumbent_version": 1}
        candidates[scene] = {"candidate_sha256": candidate["candidate_sha256"]}
    candidate_reg = {"status": "registered_before_execution", "output": str(args.candidate_run),
                     "input_sha256": {scene: audit.sha256_file(public) for scene in audit.SCENES},
                     "selected_candidates": candidates, **audit.FLAGS}
    audit.write_json(args.candidate_registration, candidate_reg)
    audit.write_json(args.candidate_run / "audit.json", {
        "status": "passed", "registration_sha256": audit.sha256_file(args.candidate_registration),
        "results_sha256": result_hashes, **audit.FLAGS})
    audit.write_json(args.coverage_registration, {
        "status": "registered_before_execution", "output": str(args.coverage_run),
        "candidate_registration_sha256": audit.sha256_file(args.candidate_registration),
        "candidate_audit_sha256": audit.sha256_file(args.candidate_run / "audit.json"),
        "candidate_run_id": args.candidate_run.name, "selected_inputs": selected, **audit.FLAGS})
    audit.write_json(args.coverage_run / "audit.json", {
        "status": "passed", "registration_sha256": audit.sha256_file(args.coverage_registration),
        "candidate_registration_sha256": audit.sha256_file(args.candidate_registration),
        "results_sha256": coverage_hashes, "scenes": summaries, **audit.FLAGS})
    return args


def test_registered_artificial_quality_replay_preserves_exact_candidate_and_unset_gates(tmp_path):
    args = _parents(tmp_path)
    reg = audit.prepare_registration(args)
    assert not args.output.exists()
    result = audit.run_audit(args)
    assert result["status"] == "passed" and result["rank_five_proved_count"] == 4
    assert result["candidate_replays_exactly_match_parent"]
    assert result["ray_pair_replays"] == 40 and not result["quality_thresholds_frozen"]
    assert result["registration_sha256"] == audit.sha256_file(args.registration)
    for scene in audit.SCENES:
        report = audit.read_json(args.output / f"{scene}.json")
        assert report["quality"]["quality_policy"]["status"] == "QUALITY_THRESHOLDS_UNFROZEN"
        assert report["quality"]["pose_raw_binary64"] == reg["selected_inputs"][scene]["exact_pose"]
        assert audit.sha256_file(args.output / f"{scene}.json") == result["results_sha256"][scene]
        assert not any(report[key] for key in audit.FLAGS)


@pytest.mark.parametrize("change", ["threshold", "pose", "sources", "test_source", "output"])
def test_changed_registration_rejected_before_replay_or_output(tmp_path, change):
    args = _parents(tmp_path)
    reg = deepcopy(audit.prepare_registration(args))
    if change == "threshold":
        reg["configuration"]["quality_thresholds"]["max_depth_condition"] = 1000.
    elif change == "pose":
        reg["selected_inputs"][audit.SCENES[0]]["exact_pose"]["q_bar"][0] = .1
    elif change == "sources":
        reg["source_hash"] = "0" * 64
    elif change == "test_source":
        reg["test_source_files"][audit.TEST_PATHS[0]] = "0" * 64
    else:
        reg["output"] = "elsewhere"
    audit.write_json(args.registration, reg)
    with pytest.raises(ValueError, match="Quality registration differs"):
        audit.run_audit(args)
    assert not args.output.exists()


def test_changed_parent_ledger_rejected_before_quality_registration(tmp_path):
    args = _parents(tmp_path)
    (args.coverage_run / f"{audit.SCENES[0]}_frontier.jsonl").write_text("changed\n")
    with pytest.raises(ValueError, match="Frozen public input, candidate or coverage evidence differs"):
        audit.prepare_registration(args)
    assert not args.registration.exists()


def test_candidate_mismatch_fails_audit_without_confirmation(tmp_path, monkeypatch):
    args = _parents(tmp_path)
    audit.prepare_registration(args)
    original = audit.replay_quality
    def wrong_candidate(*a, **kwargs):
        result = original(*a, **kwargs)
        result["candidate_replay"]["pose_raw_binary64"]["q_bar"][0] = .1
        return result
    monkeypatch.setattr(audit, "replay_quality", wrong_candidate)
    with pytest.raises(ValueError, match="changed its frozen candidate"):
        audit.run_audit(args)
    failure = audit.read_json(args.output / "audit.json")
    assert failure["status"] == "failed" and not failure["confirmed_match"]
