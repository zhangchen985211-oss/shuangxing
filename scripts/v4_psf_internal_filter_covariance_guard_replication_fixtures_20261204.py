"""Second fresh synthetic cohort for the frozen ambiguity guard."""

import v4_psf_temporal_fixtures_20261203 as mechanism


NAMESPACE = 2026120502


def configuration():
    return {
        **mechanism.configuration(),
        'namespace': NAMESPACE,
        'stream': 'second_independent_new_seed_namespace_for_internal_covariance_ambiguity_guard',
        'case_ids': 'N0001_to_N0128',
    }


def plan():
    return [
        {'id': f'N{i + 1:04d}', 'group': group, 'trial': trial,
         'seed': NAMESPACE * 1_000_000 + i}
        for i, (group, trial) in enumerate(
            (group, trial) for group in mechanism.GROUPS for trial in range(8))
    ]


def render(case):
    if case not in plan():
        raise ValueError('Case is outside the ambiguity-guard replication namespace')
    return mechanism.render(case)
