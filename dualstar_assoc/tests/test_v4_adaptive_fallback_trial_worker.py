from copy import deepcopy
from types import SimpleNamespace

from scripts import v4_adaptive_fallback_trial_worker as worker
from dualstar.baselines import g0_v4_adaptive_baseline_fallback as fallback


adaptive_worker = worker.adaptive_worker


def test_uaf_job_keeps_the_adaptive_control_and_adds_only_fallback_policy():
    ua = worker.job_config("UA")
    uac = worker.job_config("UAC")
    uaf = worker.job_config("UAF")

    assert uaf["arm"] == "UAF"
    assert {key: value for key, value in uaf.items() if key in ("frontend", "tracking", "admission")} == {
        key: value for key, value in uac.items() if key in ("frontend", "tracking", "admission")
    }
    assert uaf["solver"]["method"] == worker.METHOD
    assert uaf["solver"]["local_selection"] == fallback.VERSION
    assert uaf["solver"]["partial_continuation_policy"] == (
        "retain_precontinuation_positive_depth_row_when_replay_converges_infeasible"
    )
    assert uaf["solver"]["continuation_enabled"] is True
    assert ua["solver"]["continuation_enabled"] is False
    assert uac["solver"]["partial_continuation_policy"] != uaf["solver"]["partial_continuation_policy"]


def test_uaf_runs_the_registered_fallback_on_the_same_baseline_and_keeps_timeout(monkeypatch):
    baseline = {"input_hash": "input-1", "diagnostics": {"candidates": []}}
    result = {
        "input_hash": "input-1",
        "reason_codes": ["CONTINUATION_BUDGET_EXHAUSTED"],
        "diagnostics": {"continuation_candidate_coverage_complete": True,
                        "continuation_traces": [], "continuation_fallback_mappings": []},
    }
    batch = SimpleNamespace(input_hash="input-1")
    seen = {}

    monkeypatch.setattr(adaptive_worker.affine, "solve_affine", lambda *args: baseline)
    monkeypatch.setattr(adaptive_worker.adaptive, "continue_result", lambda value, *args, **kwargs: result)

    def apply_policy(actual_result, actual_baseline, actual_batch):
        seen.update(result=actual_result, baseline=actual_baseline, batch=actual_batch)
        return deepcopy(actual_result)

    monkeypatch.setattr(fallback, "retain_infeasible_replay_baselines", apply_policy)

    output, extra = worker.solve_fallback(batch, object(), object(), deadline=100.0)

    assert extra is None
    assert seen == {"result": result, "baseline": baseline, "batch": batch}
    assert output["method"] == worker.METHOD
    assert output["reason_codes"] == ["CONTINUATION_BUDGET_EXHAUSTED"]
    assert output["diagnostics"]["adaptive_method"] == fallback.VERSION
    assert output["diagnostics"]["continuation_infeasible_replay_mappings"] == []


def test_ua_and_uac_routes_remain_delegated_to_existing_worker(monkeypatch):
    calls = []

    def solve_baseline(*args):
        calls.append("UA")
        return {"arm": "UA"}, None

    def solve_adaptive(*args):
        calls.append("UAC")
        return {"arm": "UAC"}, None

    monkeypatch.setattr(adaptive_worker, "solve_baseline", solve_baseline)
    monkeypatch.setattr(adaptive_worker, "solve_adaptive", solve_adaptive)
    assert worker.solve_arm("UA", None, None, None, 1)[0] == {"arm": "UA"}
    assert worker.solve_arm("UAC", None, None, None, 1)[0] == {"arm": "UAC"}
    assert calls == ["UA", "UAC"]
