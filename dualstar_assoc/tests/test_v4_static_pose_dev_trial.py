import copy

import pytest

import run_v4_static_pose_dev_20261126 as run
import score_v4_static_pose_dev_20261126 as score


GATE = {'minimum_exact_scene_gain': 1, 'maximum_scene_losses': 0, 'maximum_fp_increase': 0,
        'maximum_new_runtime_or_numeric_failures': 0, 'same_tracking_and_admission_required': True}


def test_slot_layout_is_balanced_and_interleaved():
    scenes = [{'opaque_id': f'S{i:04}', 'n': n, 'index': j, 'baseline_km': b}
              for i, (n, j, b) in enumerate(run.gen.SLOTS, 1)]
    order = run.layout({'scenes': scenes})
    assert len(order) == 32 and [x['ordinal'] for x in order] == list(range(1, 33))
    for n in (6, 8):
        for b in (.3, 3.):
            cell_ids = {r['opaque_id'] for r in scenes if (r['n'], r['baseline_km']) == (n, b)}
            assert len(cell_ids) == 4
            assert [r['arm'] for r in order[::2] if r['opaque_id'] in cell_ids] == ['C', 'S', 'C', 'S']


def _rows():
    c = [{'opaque_id': f'S{i:04}', 'score': {'scene_exact': i == 1, 'edges': {'FP': 0}},
          'terminal': 'candidate', 'refinement_errors': 0, 'mapping_scope': 'full_common_set',
          'covers_truth': i == 1, 'complete_shortlist': True} for i in range(16)]
    return {'C': c, 'S': copy.deepcopy(c)}, {r['opaque_id']: True for r in c}


def test_coverage_gain_without_exact_gain_must_stop():
    rows, shared = _rows()
    rows['S'][2]['covers_truth'] = True
    result = score.compare(rows, shared, gate=GATE)
    assert result['true_mapping_in_pool'] == {'C': 1, 'S': 2}
    assert result['stop_reasons'] == ['insufficient_exact_scene_gain']
    assert result['decision'] == 'STOP_STATIC_POSE_VARIANT'


@pytest.mark.parametrize('defect,reason', [
    ('loss', 'previously_exact_scene_lost'), ('fp', 'false_positive_increase'),
    ('refinement', 'new_runtime_or_numeric_failure'), ('timeout', 'new_runtime_or_numeric_failure'),
    ('tracking', 'missing_shared_input_receipt'), (None, None),
])
def test_a_gain_does_not_mask_other_gate_conditions(defect, reason):
    rows, shared = _rows()
    s = rows['S']
    for i in (2, 3):
        s[i]['score']['scene_exact'] = s[i]['covers_truth'] = True
    if defect == 'loss':
        s[1]['score']['scene_exact'] = False
    if defect == 'fp':
        s[4]['score']['edges']['FP'] = 1
    if defect == 'refinement':
        s[4]['refinement_errors'] = 1
    if defect == 'timeout':
        s[4]['terminal'] = 'solver_timeout'
    if defect == 'tracking':
        shared[s[4]['opaque_id']] = None
    result = score.compare(rows, shared, gate=GATE)
    assert result['stop_reasons'] == ([reason] if reason else [])
    assert (result['decision'] == 'PASS_FOR_LARGER_INDEPENDENT_DEVELOPMENT_ONLY') == (reason is None)


def test_truth_columns_compare_against_serialized_list_content():
    import itertools

    mappings = list(itertools.islice(itertools.permutations(range(5)), 33))
    ranked = [{'mapping_columns': list(x)} for x in mappings[:32]]
    d = {'ranked_beam': ranked, 'candidates': ranked[:2], 'mappings_completed': 32, 'feasible_mappings': 2}
    expected = ['selected', 'feasible_not_selected', 'in_shortlist_no_saved_feasible_pose', 'outside_shortlist']
    for i, state in zip((0, 1, 2, 32), expected, strict=True):
        assert score._fate('candidate', {'diagnostics': d}, mappings[i], 'full_common_set') == state
