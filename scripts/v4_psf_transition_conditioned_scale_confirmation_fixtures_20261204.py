"""Fresh seeded cohort for confirming the frozen covariance scale response."""

import v4_psf_temporal_fixtures_20261203 as mechanism


NAMESPACE = 2026120493


def configuration():
    return {
        **mechanism.configuration(),
        'namespace': NAMESPACE,
        'stream': 'independent_confirmation_seed_namespace_after_scale_sensitivity_screen',
        'case_ids': 'F0001_to_F0128',
        'confirmation_of': 'scales_0.25_0.5_1.0_fixed_from_prior_screen',
    }


def plan():
    return [
        {'id': f'F{i + 1:04d}', 'group': group, 'trial': trial,
         'seed': NAMESPACE * 1_000_000 + i}
        for i, (group, trial) in enumerate(
            (group, trial) for group in mechanism.GROUPS for trial in range(8))
    ]


def render(case):
    if case not in plan():
        raise ValueError('Case is outside the independent confirmation namespace')
    return mechanism.render(case)
