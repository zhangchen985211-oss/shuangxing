"""Fresh synthetic seed cohort for an association-gate-only diagnostic."""

import v4_psf_temporal_fixtures_20261203 as mechanism


NAMESPACE = 2026120495


def configuration():
    return {
        **mechanism.configuration(),
        'namespace': NAMESPACE,
        'stream': 'independent_new_seed_namespace_for_association_gate_screen',
        'case_ids': 'H0001_to_H0128',
    }


def plan():
    return [
        {'id': f'H{i + 1:04d}', 'group': group, 'trial': trial,
         'seed': NAMESPACE * 1_000_000 + i}
        for i, (group, trial) in enumerate(
            (group, trial) for group in mechanism.GROUPS for trial in range(8))
    ]


def render(case):
    if case not in plan():
        raise ValueError('Case is outside the new association-gate namespace')
    return mechanism.render(case)
