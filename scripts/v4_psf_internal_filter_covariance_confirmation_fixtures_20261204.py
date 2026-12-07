"""Fresh seed cohort for the fixed internal-covariance confirmation."""

import v4_psf_temporal_fixtures_20261203 as mechanism


NAMESPACE = 2026120498


def configuration():
    return {
        **mechanism.configuration(),
        'namespace': NAMESPACE,
        'stream': 'independent_new_seed_namespace_for_filter_only_covariance_confirmation',
        'case_ids': 'L0001_to_L0128',
    }


def plan():
    return [
        {'id': f'L{i + 1:04d}', 'group': group, 'trial': trial,
         'seed': NAMESPACE * 1_000_000 + i}
        for i, (group, trial) in enumerate(
            (group, trial) for group in mechanism.GROUPS for trial in range(8))
    ]


def render(case):
    if case not in plan():
        raise ValueError('Case is outside the internal-covariance confirmation namespace')
    return mechanism.render(case)
