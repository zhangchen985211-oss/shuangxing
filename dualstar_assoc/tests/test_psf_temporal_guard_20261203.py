"""Window selection invariants and fresh abstract-fixture geometry checks."""

from copy import deepcopy
import time

import numpy as np
import pytest

from dualstar.io.v4_reader import PublicCamera
from dualstar.io.v4_tracklets import _measurement
from v4_psf_temporal_guard_20261203 import compare_streams, select_stream, validate_streams
import v4_psf_temporal_fixtures_20261203 as fixtures


def tracking(paths):
    return {'tracks': [{'track_id': i+20, 'stable': stable, 'observations': refs}
                       for i, (stable, refs) in enumerate(paths)], 'events': []}


def test_rolls_back_entire_window_if_one_original_complete_path_is_lost():
    before = tracking([(True, [[0, 0], [1, 1], [2, 0]])])
    after = tracking([(True, [[0, 0], [1, 1]]), (False, [[2, 0]])])
    source, receipt = select_stream(before, after, [0, 2])
    assert source == 'baseline' and receipt['rolled_back']
    assert receipt['lost_baseline_reference_paths'] == [[[0, 0], [2, 0]]]


def test_endpoint_guard_allows_internal_changes_and_new_paths_without_identity_claim():
    before = tracking([(True, [[0, 0], [1, 1], [2, 0]])])
    after = tracking([(True, [[0, 0], [1, 0], [2, 0]]), (True, [[0, 1], [1, 1], [2, 1]])])
    source, receipt = select_stream(before, after, [0, 2])
    assert source == 'refined' and not receipt['rolled_back']
    assert receipt['guard_has_baseline_constraints']
    assert not receipt['identity_labels_used']


def test_empty_baseline_is_explicitly_vacuous_and_does_not_certify_new_identity():
    source, receipt = select_stream(tracking([]), tracking([(True, [[0, 0], [2, 0]])]), [0, 2])
    assert source == 'refined' and not receipt['guard_has_baseline_constraints']


def test_true_unavailable_endpoint_cannot_be_replaced_by_internal_refs():
    before = tracking([(True, [[0, 0], [1, 0], [2, 0]])])
    after = tracking([(True, [[0, 0], [1, 0]])])
    assert select_stream(before, after, [0, 2])[0] == 'baseline'


def test_duplicate_observation_is_rejected():
    bad = tracking([(True, [[0, 0], [2, 0]]), (False, [[0, 0]])])
    with pytest.raises(ValueError, match='multiple'):
        select_stream(bad, tracking([]), [0, 2])


def test_case_selection_uses_exact_existing_stream_and_leaves_inputs_unchanged():
    public, _ = fixtures.render({'id': 'unit_only', 'group': 'supported_to_fallback', 'seed': 981203})
    saved = deepcopy(public)
    predictions = compare_streams(public['baseline_frames'], public['refined_frames'], [0, 16])
    assert public == saved
    chosen = predictions['guarded']['source']
    assert predictions['guarded']['tracking'] == predictions[chosen]['tracking']
    assert chosen in ('baseline', 'refined')
    with pytest.raises(TimeoutError):
        compare_streams(public['baseline_frames'], public['refined_frames'], [0, 16], deadline=time.monotonic()-1)


@pytest.mark.parametrize('mutation', ['count', 'score', 'timestamp', 'missing_exposure'])
def test_unsafe_stream_changes_are_rejected(mutation):
    public, _ = fixtures.render({'id': 'unit_only', 'group': 'single_unchanged', 'seed': 981204})
    old, new = public['baseline_frames'], public['refined_frames']
    if mutation == 'count':
        new[0]['peaks'].pop()
    elif mutation == 'score':
        new[0]['peaks'][0]['score'] += 1
    elif mutation == 'timestamp':
        new[0]['timestamp_s'] += .1
    selected = [0, 18] if mutation == 'missing_exposure' else [0, 16]
    with pytest.raises(ValueError):
        validate_streams(old, new, selected)


def test_fixture_random_streams_are_local_and_all_modified_measurements_pass_strict_geometry():
    case = {'id': 'unit_only', 'group': 'endpoint_component_permutation', 'seed': 981205}
    np.random.seed(918)
    state = np.random.get_state()
    first = fixtures.render(case)
    second = fixtures.render(case)
    assert first == second
    after = np.random.get_state()
    assert state[0] == after[0] and np.array_equal(state[1], after[1]) and state[2:] == after[2:]
    public, labels = first
    camera = PublicCamera(fixtures.K, 128, 128, .02)
    for arm in ('baseline', 'refined'):
        for frame in public[f'{arm}_frames']:
            for peak in frame['peaks']:
                _measurement(peak, camera, fixtures.INVERSE)
    assert labels['origins']['baseline'][-1] != labels['origins']['refined'][-1]
    assert len(fixtures.plan()) == len({x['seed'] for x in fixtures.plan()}) == 128
