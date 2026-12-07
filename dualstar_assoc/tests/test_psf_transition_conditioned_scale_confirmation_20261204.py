"""Fresh namespace and public boundary checks for covariance confirmation."""

from collections import Counter
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
import v4_psf_transition_conditioned_scale_confirmation_fixtures_20261204 as fixtures


def test_confirmation_uses_a_new_namespace_and_all_registered_groups():
    cases = fixtures.plan()
    assert len(cases) == 128
    assert len({case['id'] for case in cases}) == 128
    assert len({case['seed'] for case in cases}) == 128
    assert cases[0]['id'] == 'F0001' and cases[-1]['id'] == 'F0128'
    assert Counter(case['group'] for case in cases) == Counter(
        {group: 8 for group in fixtures.mechanism.GROUPS})
    assert fixtures.configuration()['namespace'] == 2026120493
    assert fixtures.configuration()['confirmation_of'] == (
        'scales_0.25_0.5_1.0_fixed_from_prior_screen')


def test_confirmation_seed_namespace_is_disjoint_from_all_previous_cohorts():
    previous = set()
    for namespace, count in ((2026120371, 128), (2026120383, 128),
                             (2026120491, 128), (2026120492, 128)):
        previous.update(namespace * 1_000_000 + index for index in range(count))
    assert previous.isdisjoint(case['seed'] for case in fixtures.plan())


def test_confirmation_fixture_is_repeatable_and_labels_stay_private():
    case = fixtures.plan()[16]
    first_public, first_labels = fixtures.render(case)
    second_public, second_labels = fixtures.render(case)
    assert first_public == second_public
    assert first_labels == second_labels
    assert set(first_public) == {'id', 'group', 'selected_frames',
                                 'baseline_frames', 'refined_frames',
                                 'measurement_sources'}
    assert np.isfinite(first_public['refined_frames'][0]
                       ['peaks'][0]['location']['u'])
