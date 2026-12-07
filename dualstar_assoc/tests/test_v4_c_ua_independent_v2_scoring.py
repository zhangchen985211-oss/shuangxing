"""Checks for the independent new-roster C/raw-UA development gate."""

from collections import Counter

import pytest

import run_v4_c_ua_independent_replication_v2_20261130 as trial
import run_v4_c_ua_independent_replication_scoring_v2_20261130 as scoring


def test_paired_order_is_counterbalanced():
    scenes = [{'opaque_id': f'S{i:04}', 'n': n, 'index': j, 'baseline_km': b}
              for i, (n, j, b) in enumerate(trial.SLOTS)]
    with trial.staged_runner():
        tasks = trial.previous.layout(scenes)
    counts = Counter()
    for scene, left, right in zip(scenes, tasks[::2], tasks[1::2], strict=True):
        assert left['opaque_id'] == right['opaque_id'] == scene['opaque_id']
        assert {left['arm'], right['arm']} == set(trial.ARMS)
        assert right['ordinal'] == left['ordinal'] + 1
        counts[scene['n'], scene['baseline_km'], left['arm']] += 1
    assert counts == {(n, b, a): 4 for n in (6, 8) for b in (.3, 3.) for a in trial.ARMS}


def test_public_pair_allows_changing_postfit_tracks_and_admission():
    sid = 'S0021'
    frames = [{'peaks': [1, 2]}]
    c = {'arrays': {'A': 1, 'B': 2}, 'tracking': {'frames': frames}, 'admission': {'admitted': False}}
    ua = {'arrays': dict(c['arrays']), 'tracking': {'frames': [{'peaks': [1, 2, 3]}]},
          'admission': {'admitted': True}, 'frontend_refit': {'baseline_frames': frames}}
    receipts = {'C': {sid: (None, c)}, 'UA': {sid: (None, ua)}}
    assert trial.paired_receipts(receipts, [sid])[sid]
    ua['frontend_refit']['baseline_frames'] = ua['tracking']['frames']
    with pytest.raises(ValueError, match='prefit detection differs'):
        trial.paired_receipts(receipts, [sid])


@pytest.fixture
def scored():
    cells = [{'opaque_id': f'S{i:04}', 'n': n, 'index': j, 'baseline_km': b}
             for i, (n, j, b) in enumerate(trial.SLOTS)]
    gate = {'minimum_exact_scene_gain': 2, 'maximum_scene_losses': 0, 'minimum_net_tp_gain': 1,
            'maximum_fp_increase': 0, 'scenes_allowed_to_increase_fp': 0,
            'maximum_new_runtime_or_numeric_failures': 0, 'same_tracking_and_admission_required': False,
            'same_public_input_and_prefit_detection_required': True,
            'commit_wall_limit_s': 60., 'affine_wall_limit_s': 2., 'decisions': {'pass': 'retain', 'fail': 'stop'}}
    rows = {arm: [] for arm in trial.ARMS}
    for i, cell in enumerate(cells):
        for arm in trial.ARMS:
            sid, n = cell['opaque_id'], cell['n']
            refused = i == 0 and arm == 'C'
            exact = i == 1 or i in (0, 16) and arm == 'UA'
            tp = 0 if refused else n if exact else n - 2
            rows[arm].append({**cell, 'terminal': 'refused' if refused else 'candidate',
                              'score': {'scene_exact': exact, 'edges': {'TP': tp, 'FP': 0, 'FN': n - tp}, 'losses': None},
                              'admitted': not refused, 'public_prefit_sha256': sid,
                              'tracking_sha256': arm, 'admission_sha256': str(not refused),
                              'mapping_scope': 'no_solver_batch' if refused else 'full_common_set',
                              'fate': 'refused' if refused else 'selected' if exact else 'outside_shortlist',
                              'complete_shortlist': not refused, 'covers_truth': exact,
                              'refinement_errors': 0, 'candidate_append_state': None, 'slots_replaced': None,
                              'phase_s': None, 'worker_peak_rss_kib': None,
                              'commit_wall_s': 1., 'worker_wall_s': 1., 'affine_wall_s': None, 'affine_input_state': None})
    return rows, {cell['opaque_id']: cell['opaque_id'] for cell in cells}, gate, cells


def test_end_to_end_gate_includes_refused_scenes_and_audits_changes(scored):
    arms, paired = scoring.reduce_scores(*scored)
    assert arms['C']['families'] == arms['UA']['families'] == 32
    assert paired['decision'] == 'retain'
    change = paired['contrasts']['C_to_UA']
    assert change['newly_admitted'] == ['S0000']
    assert change['net_exact_gain'] == 2 and change['tp_difference'] == 8
    assert change['complete_paired_shortlist_denominator'] == 31


def test_gate_stops_for_local_false_positive_increase(scored):
    rows, _, _, _ = scored
    rows['C'][2]['score']['edges']['FP'] = 1
    rows['UA'][3]['score']['edges']['FP'] = 1
    _, paired = scoring.reduce_scores(*scored)
    assert paired['decision'] == 'stop'
    change = paired['contrasts']['C_to_UA']
    assert change['fp_difference'] == 0
    assert change['stop_reasons'] == ['per_scene_false_positive_increase']


def test_gate_stops_at_budget_equality(scored):
    rows, _, _, _ = scored
    rows['UA'][0]['commit_wall_s'] = 60.
    rows['UA'][1]['affine_wall_s'] = 2.
    _, paired = scoring.reduce_scores(*scored)
    change = paired['contrasts']['C_to_UA']
    assert paired['decision'] == 'stop'
    assert change['resource_exceptions']['UA'] == {
        'S0000': ['no_in_budget_verified_commit'], 'S0001': ['affine_stage_budget']}


def test_gate_checks_both_scored_anchors(scored):
    rows, _, _, _ = scored
    rows['UA'][0]['public_prefit_sha256'] = 'unpaired'
    with pytest.raises(ValueError, match='Unpaired scored public inputs'):
        scoring.reduce_scores(*scored)
