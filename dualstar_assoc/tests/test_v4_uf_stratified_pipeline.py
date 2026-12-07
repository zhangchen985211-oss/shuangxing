"""No fresh rows or private scene labels are needed for these checks."""

from collections import Counter
from copy import deepcopy

import numpy as np
import pytest

import run_v4_uf_stratified_20261126 as trial
import v4_uf_stratified_batch_20261126 as batch


def _distance_example(distance, *, invisible=False):
    uv = np.zeros((17, 2, 2))
    uv[:, 1, 0] = 8.
    uv[-1, 1, 0] = distance
    vis = np.ones((17, 2), dtype=bool)
    vis[-1, 1] = not invisible
    near = np.full((17, 2), 8.)
    near[-1, :] = np.inf if invisible else distance
    return uv, vis, near


@pytest.mark.parametrize('distance,invisible,frames', [(4., False, []), (3.999, False, [38]), (0., True, [])])
def test_strict_window_near_boundary_and_visibility(distance, invisible, frames):
    assert batch.FRAMES == tuple(range(22, 39)) and batch.TIMES == tuple(range(44, 77, 2))
    assert batch.side_geometry(*_distance_example(distance, invisible=invisible))['near_frames'] == frames


def test_no_neighbor_is_null_and_tampered_distance_is_rejected():
    uv, vis, near = _distance_example(0.)
    vis[:, 1] = False
    uv[:, 1] = np.nan
    near[:, :] = np.inf
    assert batch.side_geometry(uv, vis, near) == {'near_frames': [], 'minimum_px': None}
    near[0, 0] = 0.
    with pytest.raises(ValueError, match='distances differ'):
        batch.side_geometry(uv, vis, near)


def test_fixed_quota_uses_first_eligible_and_never_replaces_a_short_stratum():
    data = [(k, (k, i)) for k, q in batch.QUOTAS.items() for i in range(q + 1)]
    fixed, seen, end = batch.select_cell(iter(data))
    assert fixed == {k: [(k, i) for i in range(q)] for k, q in batch.QUOTAS.items()}
    assert sum(seen.values()) == end == len(data) - 1
    with pytest.raises(ValueError, match='OBSERVATION_QUOTA_SHORT'):
        batch.select_cell(iter((k, data) for k, data in data if k != 'A_only'))


def _lineage():
    rng = np.random.default_rng(1)
    groups = {g: [g]*q for g, q in batch.QUOTAS.items()}
    order = [g for _ in batch.CELLS for g in batch.balanced_order(groups, rng)]
    return [{'opaque_id': f'S{k:04}', 'n': n, 'index': i, 'baseline_km': b, 'observation_group': g,
             'observation_sides': {s: {'near_frames': [22] if g in ('both', f'{s}_only') else []} for s in ('A', 'B')}}
            for k, ((n, i, b), g) in enumerate(zip(batch.SLOTS, order, strict=True))]


def test_disjoint_four_cells_equal_side_and_work_order_and_public_schema():
    rows = _lineage()
    assert batch.check_strata(rows)['arm_order_balanced_within_each_group']
    assert Counter(r['observation_group'] for r in rows) == {'both': 16, 'A_only': 8, 'B_only': 8, 'none': 16}
    assert {frozenset(r) for r in batch.cu.renderer._public_roster(rows)} == {
        frozenset(('opaque_id', 'n', 'index', 'baseline_km'))}
    bad = deepcopy(rows)
    bad[0]['observation_group'] = 'invalid'
    with pytest.raises(ValueError, match='stratum label'):
        batch.check_strata(bad)


def _scored_fixture():
    rows = {a: [] for a in trial.ARMS}
    lineage = _lineage()
    gate = {'minimum_exact_scene_gain': 1, 'maximum_scene_losses': 0, 'maximum_fp_increase': 0,
            'maximum_new_runtime_or_numeric_failures': 0, 'commit_wall_limit_s': 60.}
    bindings = {}
    for scene in lineage:
        n, sid = scene['n'], scene['opaque_id']
        r = {k: scene[k] for k in ('opaque_id', 'n', 'index', 'baseline_km')}
        r.update(terminal='refused', admitted=False, score={'scene_exact': False, 'edges': {'TP': 0, 'FP': 0, 'FN': n},
                 'losses': {'front_end': n, 'admission': 0, 'association_misses': 0, 'extra_edges': 0}},
                 mapping_scope='not_admitted', fate='refused', tracking_sha256=f'before_{sid}',
                 complete_shortlist=False, covers_truth=False, refinement_errors=0, commit_wall_s=4.,
                 worker_wall_s=4.1, phase_s={'solver': 0., 'doublefit': 0.}, worker_peak_rss_kib=100,
                 slots_replaced=None, fit_attempts=0, accepted_splits=0, complete_track_counts=[n-1, n],
                 admission_reasons=['TRACK_COUNT_MISMATCH'], accepted_splits_by_camera={'A': 0, 'B': 0})
        rows['U'].append(r)
        rows['UF'].append({**deepcopy(r), 'tracking_sha256': f'after_{sid}'})
        bindings[sid] = r['tracking_sha256']
    return rows, bindings, gate, lineage


def test_keeps_all_denominators_and_distinguishes_single_side_gain_from_geometry():
    rows, bindings, gate, lineage = _scored_fixture()
    i = next(i for i, r in enumerate(lineage) if r['observation_group'] == 'both')
    n = lineage[i]['n']
    rows['U'][i].update(admitted=True, terminal='candidate', mapping_scope='full_common_set', fate='outside_shortlist',
                        complete_shortlist=True, complete_track_counts=[n-1, n-1])
    rows['UF'][i].update(complete_track_counts=[n-1, n], accepted_splits_by_camera={'A': 0, 'B': 1}, accepted_splits=1)
    j = next(j for j, r in enumerate(lineage) if r['observation_group'] == 'single' or r['observation_group'] == 'B_only')
    row = rows['UF'][j]
    row.update(terminal='candidate', admitted=True, mapping_scope='full_common_set', fate='selected',
               complete_shortlist=True, covers_truth=True, accepted_splits=1, complete_track_counts=[row['n']]*2,
               score={'scene_exact': True, 'edges': {'TP': row['n'], 'FP': 0, 'FN': 0},
                      'losses': dict.fromkeys(('front_end', 'admission', 'association_misses', 'extra_edges'), 0)})
    before = deepcopy(rows)
    arms, paired = trial.reduce_scored(rows, bindings, gate, lineage)
    assert rows == before
    assert paired['decision'] == trial.PASS
    assert arms['UF']['families'] == arms['U']['families'] == 48
    strata = paired['observation_strata']
    assert strata['by_group']['single']['net_exact_gain'] == 1 and strata['by_group']['single']['families'] == 16
    event, = strata['one_side_track_gain_and_count_refusal'].values()
    assert (event['geometry_group'], event['track_gain_camera']) == ('both', 'B')
    assert strata['by_group']['both']['one_side_track_gain_and_count_refusal'] == [lineage[i]['opaque_id']]
    rows['UF'][1]['commit_wall_s'] = 60.
    assert trial.reduce_scored(rows, bindings, gate, lineage)[1]['decision'] == trial.STOP
