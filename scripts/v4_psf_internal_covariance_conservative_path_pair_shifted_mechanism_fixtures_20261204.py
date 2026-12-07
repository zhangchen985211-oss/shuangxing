"""Fresh heavy-tailed supported-refit cohort for the conservative guard."""

from copy import deepcopy

import numpy as np

import v4_psf_temporal_fixtures_20261203 as mechanism
from dualstar.f0 import _bearing


NAMESPACE = 2026120506


def configuration():
    return {
        **mechanism.configuration(),
        'namespace': NAMESPACE,
        'stream': 'held_out_heavy_tailed_supported_refit_error_mechanism_conservative_guard_confirmation',
        'case_ids': 'Q0001_to_Q0128',
        'distribution_shift': {
            'refined_supported_pair_error': 'independent_student_t_df3_pixel_perturbation',
            'scale_px': 0.06,
            'applied_to': 'refined_pair_identity_1_or_2_on_supported_frames',
            'reported_covariance': 'unchanged_pixel_covariance; tangent fields recomputed from same covariance',
        },
    }


def plan():
    return [
        {'id': f'Q{i + 1:04d}', 'group': group, 'trial': trial,
         'seed': NAMESPACE * 1_000_000 + i}
        for i, (group, trial) in enumerate(
            (group, trial) for group in mechanism.GROUPS for trial in range(8))
    ]


def _perturb(peak, delta):
    output = deepcopy(peak)
    location = output['location']
    covariance = np.asarray(location['covariance_px2'], dtype=float)
    point = np.array([float(location['u']), float(location['v'])]) + delta
    bearing, basis, tangent = _bearing(
        float(point[0]), float(point[1]), covariance, mechanism.INVERSE)
    location.update({
        'u': float(point[0]), 'v': float(point[1]),
        'bearing': bearing.tolist(), 'tangent_basis': basis.tolist(),
        'covariance_tangent_rad2': (.5 * tangent + .5 * tangent.T).tolist(),
    })
    return output


def render(case):
    if case not in plan():
        raise ValueError('Case is outside the conservative shifted-mechanism namespace')
    public, labels = mechanism.render(case)
    rng = np.random.Generator(np.random.PCG64(
        np.random.SeedSequence([case['seed'], 7001])))
    supported = [row['pair_fit_supported'] for row in public['measurement_sources']]
    for index, frame in enumerate(public['refined_frames']):
        if not supported[index]:
            continue
        for slot, identity in enumerate(labels['origins']['refined'][index]):
            if identity not in (1, 2):
                continue
            delta = rng.standard_t(df=3, size=2) * 0.06
            frame['peaks'][slot] = _perturb(frame['peaks'][slot], delta)
    public['mechanism_variant'] = 'held_out_heavy_tailed_supported_refit_error_v2_conservative_guard'
    labels['mechanism_variant'] = public['mechanism_variant']
    return public, labels
