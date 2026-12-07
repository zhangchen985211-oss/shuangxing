"""Artificial-only tests for bounded pose-aware shortlist selection."""

from itertools import permutations
import math
import shutil
import time
from types import SimpleNamespace

import numpy as np
import pytest

from dualstar.baselines import g0_v4_pose_rerank as method
from evaluate_v4_rank_train import _check_prediction
from test_v4_rank_cov import synthetic


def test_selector_preserves_prefix_and_selects_only_from_original_pool():
    n = 6
    lex = list(permutations(range(n)))
    costs = [float(i) for i in range(math.factorial(n))]
    coarse = method._coarse_pool(costs, n)
    assert len(coarse) == method.POOL_WIDTH
    # Prefer the tail of the original coarse pool to exercise the alternate signal.
    values = list(reversed(range(method.POOL_WIDTH - method.PROTECTED_WIDTH)))
    selected = method._selected_order_with_values(costs, n, values)
    protected = [mapping for _, mapping in coarse[:method.PROTECTED_WIDTH]]
    assert selected[:method.PROTECTED_WIDTH] == protected
    assert len(selected) == method.BEAM_WIDTH and len(set(selected)) == method.BEAM_WIDTH
    assert set(selected) <= {mapping for _, mapping in coarse}
    assert selected[method.PROTECTED_WIDTH:] == [mapping for _, mapping in coarse[-16:]][::-1]
    assert all(mapping in lex for mapping in selected)


def test_probe_failure_falls_back_to_original_order_and_trace_replays():
    n = 6
    costs = [float(i) for i in range(math.factorial(n))]
    coarse = method._coarse_pool(costs, n)
    values = [None] * (len(coarse) - method.PROTECTED_WIDTH)
    selected = method._selected_order_with_values(costs, n, values)
    assert selected == [mapping for _, mapping in coarse[:method.BEAM_WIDTH]]
    original_ranks = method._original_rank_map(costs, n)
    diag = {
        "probe_costs": values,
        "mappings_probed": len(values),
        "residual_evaluations": len(values) * method.PROBE_EVALS_PER_MAPPING,
        "ranked_beam": [
            {"mapping_columns": list(p), "rank_J": cost, "original_rank": original_ranks[p]}
            for cost, p in coarse if p in selected
        ],
    }
    assert method.validate_trace(n, costs, diag)
    assert not method.validate_trace(n, costs[:-1], diag)
    bad = dict(diag, probe_costs=[float("nan"), *values[1:]])
    assert not method.validate_trace(n, costs, bad)


def test_original_control_and_variant_keep_identical_costs_and_fitter():
    batch, _ = synthetic(0)
    control, control_costs = method.solve(batch, method.CONTROL, deadline=time.monotonic() + 30.)
    variant, variant_costs = method.solve(batch, method.VARIANT, deadline=time.monotonic() + 30.)
    assert len(control_costs) == len(variant_costs) == math.factorial(len(batch.ids_a))
    assert control_costs == variant_costs
    import run_v4_pose_rerank_dev as runner
    assert runner._same_control(control, method.control_path.solve(batch, method.CONTROL)[0])
    assert method.validate_trace(len(batch.ids_a), variant_costs, variant["diagnostics"])
    _check_prediction(control, batch, method.configuration(method.CONTROL))
    _check_prediction(variant, batch, method.configuration(method.VARIANT))
    assert variant["diagnostics"]["mappings_probed"] == 112
    assert variant["diagnostics"]["residual_evaluations"] == 112 * method.PROBE_EVALS_PER_MAPPING
    control_fits = {tuple(r["mapping_columns"]): r for r in control["diagnostics"]["candidates"]}
    variant_fits = {tuple(r["mapping_columns"]): r for r in variant["diagnostics"]["candidates"]}
    assert all(control_fits[p] == variant_fits[p] for p in control_fits.keys() & variant_fits.keys())


def test_probe_budget_is_exact_and_probe_poses_do_not_change_final_fit():
    batch, correct = synthetic(1)
    original = [cost for cost, _ in method.base._rankings(batch, method.CONTROL, time.monotonic() + 10.)]
    coarse = method._coarse_pool(original, len(correct))
    counters = {"mappings_probed": 0, "residual_evaluations": 0}
    values = method._make_probes(batch, coarse, time.monotonic() + 10., counters)
    assert len(values) == method.POOL_WIDTH - method.PROTECTED_WIDTH
    assert counters == {"mappings_probed": 112, "residual_evaluations": 112 * 14}
    assert all(value is None or np.isfinite(value) and value >= 0 for value in values)


def test_expired_deadline_is_not_a_candidate():
    batch, _ = synthetic(0)
    pred, costs = method.solve(batch, method.VARIANT, deadline=time.monotonic())
    assert costs == []
    assert pred["state"] == "undetermined"
    assert pred["reason_codes"] == ["SOLVER_TIMEOUT", "NO_FEASIBLE_CANDIDATE"]
    assert pred["diagnostics"]["ranked_beam"] == []


def test_unadmitted_non_candidate_input_is_rejected():
    with pytest.raises(ValueError, match="admitted K=2"):
        method.solve(object(), method.VARIANT)


def test_worker_runs_with_frozen_inputs_and_isolated_mounts(tmp_path, monkeypatch):
    import run_v4_pose_rerank_dev as runner
    from test_v4_candidate import admit, raw_view

    if shutil.which('bwrap') is None:
        pytest.skip('requires bwrap')
    monkeypatch.setattr(runner, 'RUN', tmp_path)
    for rel in runner.APP:
        path = tmp_path / 'app' / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(runner.ROOT / rel, path)
    batch, _ = admit(raw_view())
    case = SimpleNamespace(key='v4_train_control/' + batch.scene_id, sid=batch.scene_id, batch=batch)
    host = runner.namespace_ids()
    runner.run_arm(case, method.VARIANT, host)
    term, result = runner.read_arm(case, method.VARIANT, host)[0]
    assert term['status'] == 'candidate', (runner.arm_folder(case, method.VARIANT) / 'worker.log').read_text()
    assert result['isolation']['unavailable']['/eval']


def test_scoring_never_reads_labels_without_lock(tmp_path, monkeypatch):
    import run_v4_pose_rerank_dev as runner

    monkeypatch.setattr(runner, 'RUN', tmp_path)
    monkeypatch.setattr(runner, 'labels_for', lambda *_: pytest.fail('unlocked label read'))
    with pytest.raises((FileNotFoundError, ValueError)):
        runner.evaluate([])
