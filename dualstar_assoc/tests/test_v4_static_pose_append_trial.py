from collections import Counter
from copy import deepcopy
from itertools import permutations

import pytest

import run_v4_static_pose_append_20261126 as trial


def test_layout_freezes_96_tasks_and_balances_primary_pair_per_cell():
    scenes = [{'opaque_id': f'S{k:04}', 'index': i, 'n': n, 'baseline_km': b}
              for k, (n, i, b) in enumerate(trial.SLOTS)]
    layout = trial.layout(scenes)
    assert [r['ordinal'] for r in layout] == list(range(1, 97))
    for n in (6, 8):
        for b in (.3, 3.):
            ids = [r['opaque_id'] for r in scenes if (r['n'], r['baseline_km']) == (n, b)]
            orders = [tuple(r['arm'] for r in layout if r['opaque_id'] == sid) for sid in ids]
            assert Counter(order.index('U') < order.index('M') for order in orders) == {True: 4, False: 4}
            assert set(orders) == set(permutations(trial.ARMS))
    assert [[x['arm'] for x in layout[i:i+3]] for i in range(0, len(layout), 3)] == (
        trial.generation.contract()['arms_in_slot_order'])


def test_public_m_validator_rejects_lost_original_or_partial_append():
    keys = [list(p) for p in list(permutations(range(5)))[:33]]
    beam = [{'mapping_columns': key, 'rank_J': float(i)} for i, key in enumerate(keys)]
    baseline = {'mapping_columns': keys[0], 'J': 3., 'q': 1., 'pose': {'incumbent': 'pose'}}
    novel = {'mapping_columns': keys[32], 'J': 2., 'q': 1., 'pose': {'novel': 'pose'}}
    allstarts = [{'mapping_columns': k, 'starts': 22, 'errors': 0} for k in keys[:32]]
    solution = {'input_hash': 'synthetic', 'state': 'candidate_only', 'J': 2., 'q': 1., 'pose': novel['pose'],
                'top2_gap': 1., 'diagnostics': {'candidate_append': {'state': 'complete',
                    'proposed': beam[32:], 'committed': beam[32:], 'exception_type': None,
                    'per_mapping': [{'mapping_columns': keys[32], 'starts': 22, 'errors': 0}],
                    'baseline_fits': {'refinement_errors': 0}, 'pose_branches': 256, 'mappings_expanded': 64,
                    'feasible_poses': 128, 'base_winner_columns': keys[0]},
                    'ranked_beam': beam, 'candidates': [novel, baseline], 'started': True, 'feasible_mappings': 2,
                    'mappings_completed': 33, 'mappings_started': 33,
                    'uniform_refit': {'state': 'complete', 'baseline_candidates': [baseline], 'per_mapping': allstarts,
                                      'expected_starts': 704, 'extra_refinement_attempts': 704,
                                      'extra_refinement_errors': 0}}}
    assert trial._u_pool_from_m(solution) == (beam[:32], [baseline])
    corrupt = deepcopy(solution)
    corrupt['diagnostics']['candidate_append']['per_mapping'][0]['starts'] = 21
    with pytest.raises(ValueError, match='incomplete fits'):
        trial._u_pool_from_m(corrupt)
    corrupt = deepcopy(solution)
    corrupt['diagnostics']['candidate_append']['base_winner_columns'] = keys[1]
    with pytest.raises(ValueError, match='lost its original U winner'):
        trial._u_pool_from_m(corrupt)
