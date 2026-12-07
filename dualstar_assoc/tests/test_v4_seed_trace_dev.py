"""Artificial-only checks for parity and completeness of the fixed-candidate trace."""

from copy import deepcopy
import shutil
from types import SimpleNamespace

import pytest

from dualstar.baselines import g0_v4_rank as baseline
from dualstar.baselines import g0_v4_seed_trace as trace
from test_v4_rank_cov import synthetic


def test_trace_preserves_baseline_prediction_and_full_ranking():
    import run_v4_seed_trace_dev as runner

    batch, _ = synthetic(0)
    expected = baseline.solve(batch, 'norm_r2')
    actual, costs, traces = trace.solve(batch)
    expected_costs = [float(cost) for cost, _ in baseline._rankings(batch, 'norm_r2', float('inf'))]
    assert runner._same_control(expected, actual)
    assert costs == expected_costs
    assert len(traces) == actual['diagnostics']['mappings_completed'] == baseline.v1.BEAM_WIDTH
    assert runner.validate_trace(actual, traces)['attempts'] == actual['diagnostics']['refinement_attempts']


def test_trace_exposes_seed_order_and_optimizer_endpoints():
    batch, _ = synthetic(1)
    prediction, _, traces = trace.solve(batch)
    for record, metadata in zip(traces, prediction['diagnostics']['mapping_seeds'], strict=True):
        assert record['mapping_columns'] == metadata['mapping_columns']
        assert len(record['seeds']) == metadata['seed_count']
        selected = [seed for seed in record['seeds'] if seed['refinement'] is not None]
        assert len(selected) <= baseline.v1.REFINE_SEEDS
        for seed in selected:
            result = seed['refinement']
            assert result['state'] in {'finished', 'numeric_error'}
            if result['state'] == 'finished':
                assert result['endpoint']['nfev'] <= baseline.v1.MAX_NFEV
    import run_v4_seed_trace_dev as runner

    changed = deepcopy(traces)
    changed[0]['seeds'][0]['pool_rank'] = -1
    with pytest.raises(ValueError, match='Seed pool order changed'):
        runner.validate_trace(prediction, changed)


def test_expired_deadline_is_not_a_candidate():
    batch, _ = synthetic(0)
    prediction, costs, traces = trace.solve(batch, deadline=0.)
    assert costs == []
    assert traces == []
    assert prediction['diagnostics']['timed_out']
    assert prediction['state'] == 'undetermined'


def test_unadmitted_input_is_rejected():
    with pytest.raises(ValueError, match='admitted K=2'):
        trace.solve(object())


def test_isolated_worker_emits_a_trace_that_passes_host_validation(tmp_path, monkeypatch):
    import run_v4_seed_trace_dev as runner
    from test_v4_candidate import admit, raw_view

    if shutil.which('bwrap') is None:
        pytest.skip('requires bwrap')
    monkeypatch.setattr(runner, 'RUN', tmp_path)
    for rel in runner.APP:
        path = tmp_path / 'app' / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(runner.ROOT / rel, path)
    batch, _ = admit(raw_view())
    case = SimpleNamespace(cohort='v4_train_control', key=f'v4_train_control/{batch.scene_id}', sid=batch.scene_id,
                           design_n=len(batch.ids_a), batch=batch, pred=baseline.solve(batch, 'norm_r2'), frozen_ids={})
    costs = [float(value) for value, _ in baseline._rankings(batch, 'norm_r2', float('inf'))]
    host = runner.namespace_ids()
    runner.run_case(case, host, costs)
    (terminal, result), _ = runner.read_case(case, host, costs)
    assert terminal['status'] == 'candidate'
    assert result['trace_version'] == trace.VERSION
    assert len(result['mapping_traces']) == baseline.v1.BEAM_WIDTH


def test_scoring_does_not_read_labels_without_a_valid_lock(tmp_path, monkeypatch):
    import run_v4_seed_trace_dev as runner

    monkeypatch.setattr(runner, 'RUN', tmp_path)
    monkeypatch.setattr(runner, 'labels_for', lambda *_: pytest.fail('unlocked label read'))
    with pytest.raises((FileNotFoundError, ValueError)):
        runner.evaluate([])

