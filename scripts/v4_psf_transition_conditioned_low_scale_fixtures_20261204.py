"""New synthetic seed cohort for lower-scale calibration tradeoffs."""

import v4_psf_temporal_fixtures_20261203 as mechanism


NAMESPACE = 2026120494


def configuration():
    return {
        **mechanism.configuration(),
        'namespace': NAMESPACE,
        'stream': 'independent_new_seed_namespace_for_low_scale_tradeoff_screen',
        'case_ids': 'G0001_to_G0128',
    }


def plan():
    return [
        {'id': f'G{i + 1:04d}', 'group': group, 'trial': trial,
         'seed': NAMESPACE * 1_000_000 + i}
        for i, (group, trial) in enumerate(
            (group, trial) for group in mechanism.GROUPS for trial in range(8))
    ]


def render(case):
    if case not in plan():
        raise ValueError('Case is outside the low-scale fresh namespace')
    return mechanism.render(case)
