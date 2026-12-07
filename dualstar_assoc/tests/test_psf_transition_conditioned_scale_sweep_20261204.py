"""Fresh-cohort and public-boundary checks for the transition study."""

from collections import Counter
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
import v4_psf_transition_conditioned_scale_fixtures_20261204 as fixtures


def test_plan_is_fresh_unique_and_does_not_overlap_prior_namespaces():
    cases = fixtures.plan()
    assert len(cases) == 128
    assert len({case['id'] for case in cases}) == len(cases)
    assert len({case['seed'] for case in cases}) == len(cases)
    assert cases[0]['id'] == 'E0001' and cases[-1]['id'] == 'E0128'
    assert all(2026120492 * 1_000_000 <= case['seed'] < 2026120493 * 1_000_000 for case in cases)
    old_seeds = {2026120371 * 1_000_000 + i for i in range(128)}
    old_seeds |= {2026120383 * 1_000_000 + i for i in range(128)}
    old_seeds |= {2026120491 * 1_000_000 + i for i in range(128)}
    assert old_seeds.isdisjoint(case['seed'] for case in cases)
    assert Counter(case['group'] for case in cases) == Counter({group: 8 for group in fixtures.mechanism.GROUPS})
    assert fixtures.configuration()['stream'] == 'independent_new_seed_namespace_no_overlap_with_previous_synthetic_cohorts'


def test_render_exposes_public_source_status_without_private_inputs():
    case = fixtures.plan()[16]
    public, labels = fixtures.render(case)
    assert set(public) == {'id', 'group', 'selected_frames', 'baseline_frames',
                            'refined_frames', 'measurement_sources'}
    assert public['id'] == 'E0017'
    assert len(public['measurement_sources']) == len(public['refined_frames']) == 17
    assert all(set(source) >= {'frame', 'pair_fit_supported'}
               for source in public['measurement_sources'])
    assert labels['origins']
    assert np.isfinite(np.asarray(public['refined_frames'][0]['peaks'][0]['location']['u']))


def test_render_is_repeatable_and_does_not_mutate_case_descriptor():
    import copy
    case = fixtures.plan()[16]
    before = copy.deepcopy(case)
    first = fixtures.render(case)
    second = fixtures.render(case)
    assert first == second
    assert case == before


def test_new_cohort_has_all_predeclared_support_patterns():
    counts = Counter(case['group'] for case in fixtures.plan())
    assert counts['supported_to_fallback'] == 8
    assert counts['fallback_to_supported'] == 8
    assert counts['supported_fallback_supported'] == 8
    assert counts['alternating_support'] == 8
    assert counts['irregular_timestamps'] == 8
