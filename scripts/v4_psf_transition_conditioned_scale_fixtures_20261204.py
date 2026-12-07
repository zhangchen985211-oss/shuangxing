"""Fresh abstract source-switch sequences for the transition-conditioned study."""

import v4_psf_temporal_fixtures_20261203 as mechanism


NAMESPACE = 2026120492


def configuration():
    return {**mechanism.configuration(), 'namespace': NAMESPACE,
            'stream': 'independent_new_seed_namespace_no_overlap_with_previous_synthetic_cohorts',
            'case_ids': 'E0001_to_E0128'}


def plan():
    return [{'id': f'E{i+1:04d}', 'group': group, 'trial': trial,
             'seed': NAMESPACE * 1_000_000 + i}
            for i, (group, trial) in enumerate(
                (group, trial) for group in mechanism.GROUPS for trial in range(8))]


def render(case):
    if case not in plan():
        raise ValueError('Case is outside the new frozen namespace')
    return mechanism.render(case)
