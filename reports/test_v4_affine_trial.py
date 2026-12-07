"""Fixed-budget orchestration tests; no project data or labels needed."""

from itertools import permutations
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import v4_affine_trial_worker as w


def test_jobs_change_only_shortlist():
    control, variant = (w.job_config(a) for a in w.ARMS)
    assert {**variant, 'arm': 'UF', 'solver': control['solver']} == control
    assert {k: v for k, v in variant['solver'].items() if k not in ('method', 'affine_selection')} == {
        k: v for k, v in control['solver'].items() if k != 'method'}
    assert variant['solver']['beam_width'] == 32 and variant['solver']['additional_starts_per_mapping'] == 22


def test_selection_preserves_cost_and_exact_budget():
    ranked = [(i / 2, p) for i, p in enumerate(permutations(range(6)), 1)]
    receipt = {'support': {'supported': [
        {'mapping': list(ranked[35][1]), 'score': 1.},
        {'mapping': list(ranked[50][1]), 'score': .5},
        {'mapping': list(ranked[5][1]), 'score': .2}]}}
    batch = SimpleNamespace(ids_a=range(6), scene_id='fixture', input_hash='fixture_hash')
    fit_calls = []
    deadline = time.monotonic() + 60.

    def fit(source, mapping, cost, stop, subsets, diag):
        assert (source, stop, subsets) == (batch, deadline, 1)
        fit_calls.append((cost, mapping))
        return {'J': cost}

    with patch.object(w.rank, '_rankings', return_value=reversed(ranked)), patch.object(w.rank, '_fit_mapping', fit):
        pred = w._rank_with_affine(batch, 'norm_r2', subsets=1, deadline=deadline, receipt=receipt)
    expect = [*range(1, 25), 51, 36, *range(25, 31)]
    diag = pred['diagnostics']
    assert receipt['selection'] == 'replaced' and receipt['selected_original_ranks'] == expect
    assert fit_calls == [ranked[i-1] for i in expect]
    assert diag['mappings_ranked'] == 720 and diag['mappings_completed'] == len(diag['candidates']) == 32
    assert diag['ranked_beam'] == w._beam_rows(fit_calls) and receipt['original_beam'] == w._beam_rows(ranked[:32])


def test_unavailable_uses_original_solver_and_deadline():
    batch = object(); deadline = time.monotonic() + 1.
    base = w.rank.solve

    def control(b, *, deadline):
        assert w.rank.solve is base and b is batch and deadline > time.monotonic()
        return {'diagnostics': {'timed_out': False}}

    with patch.object(w, 'support', return_value=({'state': 'incomplete_17_frames', 'supported': []}, .01)), \
            patch.object(w.uniform, 'solve', side_effect=control) as mock:
        pred = w.solve_affine(batch, None, None, deadline)
    mock.assert_called_once_with(batch, deadline=deadline)
    audit = pred['diagnostics']['affine_shortlist']
    assert audit['selection'] == 'fallback_original_32' and audit['selected_original_ranks'] == list(w.ORIGINAL)


def test_no_partial_beam_on_rank_timeout():
    batch = SimpleNamespace(ids_a=range(6), scene_id='fixture', input_hash='fixture_hash')
    receipt = {'support': {'supported': []}, 'selection': 'rank_incomplete'}

    def truncated(*args):
        yield 1., tuple(range(6))
        raise w.g0.DeadlineExceeded

    with patch.object(w.rank, '_rankings', truncated):
        diag = w._rank_with_affine(batch, 'norm_r2', subsets=1, deadline=0., receipt=receipt)['diagnostics']
    assert diag['timed_out'] and diag['mappings_ranked'] == 1 and not diag['ranked_beam']
    assert receipt['selection'] == 'rank_incomplete'
