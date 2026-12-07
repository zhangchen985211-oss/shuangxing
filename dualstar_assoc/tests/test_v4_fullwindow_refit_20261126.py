"""Full-window integration contracts on in-memory scenes and receipts."""

from collections import Counter
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import run_v4_fullwindow_refit_20261126 as run
import v4_fullwindow_refit_generation_20261126 as gen
import v4_fullwindow_refit_scoring_20261126 as scoring
import v4_fullwindow_refit_worker_20261126 as worker


def test_registered_single_variable_and_balanced_design():
    contract = run.execution_contract()
    u, uf = (contract['jobs'][a] for a in worker.ARMS)
    assert u['tracking'] == uf['tracking'] and u['admission'] == uf['admission']
    assert u['exposures'] == uf['exposures'] and u['solver'] == uf['solver']
    assert uf['frontend_doublefit']['frames_each_camera'] == list(range(22, 39))
    assert contract['families'] == 32 and gen.KNOWN == gen.prior.KNOWN + 32 == 300
    scenes = [{**r, 'opaque_id': f'S{k:04d}'} for k, r in enumerate(gen.contract()['slots'])]
    order = run.layout(scenes)
    assert len(order) == 64 and [r['ordinal'] for r in order] == list(range(1, 65))
    assert Counter((s['n'], s['baseline_km'], r['arm']) for s, r in zip(scenes, order[::2], strict=True)) == {
        (n, b, a): 4 for n in (6, 8) for b in (.3, 3.) for a in worker.ARMS}
    assert [tuple(r['arm'] for r in order[i:i+2]) for i in range(0, 64, 2)] == list(
        map(tuple, gen.contract()['arms_in_slot_order']))
    command = gen._command(Path('/fake_snapshot'), 'smoke')
    assert command[-3:] == [f'/frozen/{gen.APP}', '--worker', 'smoke']
    assert not any('/private/' in arg or 'provenance' in arg for arg in command)


def _window():
    frames = [{'camera': c, 'frame': f, 'timestamp_s': t, 'peaks': []} for c, f, t in worker.FRAME_ROSTER]
    cam = SimpleNamespace(images=np.zeros((39, 12, 12), dtype=np.uint16))
    return SimpleNamespace(camera=SimpleNamespace(intrinsics=np.eye(3)), a=cam, b=cam), frames


def test_complete_fit_keeps_source_and_visits_original_frames_once(monkeypatch):
    sequence, frames = _window()
    frozen = deepcopy(frames)
    calls = []

    def fit(image, peaks, inv_k, model):
        calls.append(peaks)
        return peaks, []

    monkeypatch.setattr(worker, 'refit_frame', fit)
    modified, receipts = worker.fit_frames(sequence, frames, None, 1., clock=lambda: 0.)
    assert frames == frozen == modified and len(calls) == len(receipts) == 34
    assert all(a is b['peaks'] for a, b in zip(calls, frames, strict=True))
    assert all(r['baseline_peaks_sha256'] == worker.digest_json([]) for r in receipts)


@pytest.mark.parametrize('arm', worker.ARMS)
def test_frame_timing_is_removed_once_by_the_shared_worker(monkeypatch, arm):
    sequence, frames = _window()
    base = worker.base
    receipts = []
    monkeypatch.setattr(worker.sys, 'argv', ['worker', 'S0000', '1', arm])
    monkeypatch.setattr(worker.time, 'monotonic', lambda: .1)
    monkeypatch.setattr(worker, 'digest', lambda _: worker.FIT_SHA)
    monkeypatch.setattr(worker, '_fit_from_frozen_source', lambda _: lambda: None)
    monkeypatch.setattr(worker, 'fit_frames',
                        lambda seq, original, model, deadline: ([dict(f) for f in original], receipts))
    monkeypatch.setattr(base.frontend, 'localize_continuous',
                        lambda *args: ({**frame, 'f0_elapsed_s': 0.1} for frame in frames))
    saved = []
    monkeypatch.setattr(base, 'write', lambda _, result: saved.append(result))

    def consume():
        rows = list(base.frontend.localize_continuous(sequence, None, None))
        for row in rows:
            assert row.pop('f0_elapsed_s') == 0.1  # required by the frozen base worker
        base.write(None, {'tracking': {'frames': rows}, 'phase_s': {}})

    monkeypatch.setattr(base, 'main', consume)
    worker.main()

    assert saved[0]['tracking']['frames'] == frames
    fit = saved[0]['frontend_refit']
    if arm == 'UF':
        assert fit == {'baseline_frames': frames, 'frames': receipts}
    else:
        assert fit is None


def test_expired_fit_never_returns_partial_window(monkeypatch):
    sequence, frames = _window()
    frozen = deepcopy(frames)
    calls = []

    def fit(image, peaks, inv_k, model):
        calls.append(peaks)
        return [], []

    monkeypatch.setattr(worker, 'refit_frame', fit)
    ticks = iter((0., .1, 1.))
    with pytest.raises(TimeoutError, match='scene deadline'):
        worker.fit_frames(sequence, frames, None, 1., clock=lambda: next(ticks))
    assert frames == frozen and len(calls) == 2
    with pytest.raises(ValueError, match='fit roster'):
        worker.fit_frames(sequence, frames[1:], None, 1.)


def _compare_fixture():
    u, uf, bindings = [], [], {}
    for i, (n, _, b) in enumerate(gen.SLOTS):
        sid = f'S{i:04d}'
        r = {'opaque_id': sid, 'n': n, 'baseline_km': b, 'terminal': 'refused', 'admitted': False,
             'score': {'scene_exact': False, 'edges': {'TP': 0, 'FP': 0, 'FN': n},
                       'losses': {'front_end': n, 'admission': 0, 'association_misses': 0, 'extra_edges': 0}},
             'mapping_scope': 'not_admitted', 'fate': 'refused', 'tracking_sha256': f'before_{i}',
             'complete_shortlist': False, 'covers_truth': False, 'refinement_errors': 0,
             'commit_wall_s': 4., 'worker_wall_s': 4.1, 'worker_peak_rss_kib': 100,
             'slots_replaced': None, 'phase_s': {'solver': 0., 'doublefit': 0.},
             'fit_attempts': 0, 'accepted_splits': 0}
        u.append(r)
        uf.append({**r, 'tracking_sha256': f'after_{i}', 'fit_attempts': 1,
                   'phase_s': {'solver': 0., 'doublefit': .5}})
        bindings[sid] = r['tracking_sha256']
    uf[0].update(terminal='candidate', admitted=True, mapping_scope='full_common_set', fate='selected',
                 complete_shortlist=True, covers_truth=True, accepted_splits=1,
                 score={'scene_exact': True, 'edges': {'TP': uf[0]['n'], 'FP': 0, 'FN': 0},
                        'losses': dict.fromkeys(('front_end', 'admission', 'association_misses', 'extra_edges'), 0)})
    gate = {'minimum_exact_scene_gain': 1, 'maximum_scene_losses': 0, 'maximum_fp_increase': 0,
            'maximum_new_runtime_or_numeric_failures': 0, 'commit_wall_limit_s': 60.}
    return {'U': u, 'UF': uf}, bindings, gate


def test_gate_allows_genuine_scene_gain_with_changed_admission_and_full_denominator():
    rows, bindings, gate = _compare_fixture()
    prior = deepcopy(rows)
    tables, paired = scoring.reduce_scores(rows, bindings, gate)
    assert rows == prior
    assert paired['decision'] == 'PASS_FULLWINDOW_DEV_ONLY'
    assert paired['contrasts']['U_to_UF']['gained'] == paired['contrasts']['U_to_UF']['admission_gained'] == ['S0000']
    assert tables['UF']['scene_exact_rate'] == 1/32 and tables['UF']['terminal_counts']['refused'] == 31
    assert tables['UF']['accepted_splits'] == 1 and tables['U']['families'] == tables['UF']['families'] == 32


@pytest.mark.parametrize(('failure', 'reason'), [
    ('timeout', 'resource_or_paired_receipt_gate_failed'),
    ('missing', 'resource_or_paired_receipt_gate_failed'),
    ('error', 'new_runtime_or_numeric_failure'),
    ('fp', 'false_positive_increase'),
    ('loss', 'previously_exact_scene_lost'),
    ('no_gain', 'insufficient_exact_scene_gain'),
])
def test_stop_gates_are_retained_even_with_improved_admission(failure, reason):
    rows, bindings, gate = _compare_fixture()
    if failure == 'timeout':
        rows['UF'][1].update(terminal='wall_timeout', commit_wall_s=None)
    elif failure == 'missing':
        bindings['S0001'] = None
    elif failure == 'error':
        rows['UF'][0]['refinement_errors'] = 1
    elif failure == 'fp':
        rows['UF'][1]['score'] = deepcopy(rows['UF'][1]['score'])
        rows['UF'][1]['score']['edges']['FP'] = 1
    elif failure == 'loss':
        rows['U'][1].update(score=rows['UF'][0]['score'])
    elif failure == 'no_gain':
        rows['UF'][0]['score'] = deepcopy(rows['U'][0]['score'])
    _, paired = scoring.reduce_scores(rows, bindings, gate)
    assert paired['decision'] == 'STOP_FULLWINDOW_REFIT'
    assert reason in paired['contrasts']['U_to_UF']['stop_reasons']


def test_missing_or_duplicate_terminal_is_not_an_excluded_scene():
    rows, bindings, gate = _compare_fixture()
    rows['UF'][-1] = rows['UF'][0]
    with pytest.raises(ValueError, match='Incomplete or duplicated'):
        scoring.reduce_scores(rows, bindings, gate)
