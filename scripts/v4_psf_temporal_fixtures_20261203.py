"""New abstract timestamped 2-D observation sequences; no project-data reads.

These fixtures impose supported/fallback provenance and bias mechanisms;
they do not render pixels or claim to reproduce actual PSF acceptance rates.
Both streams contain the same slots, but have independently recorded origins
where components change slots. Only public measurements enter prediction.
Random streams for geometry, noise and slot order are separate and local.
"""

from copy import deepcopy
import math

import numpy as np

from dualstar.f0 import _bearing


NAMESPACE = 2026120371
GROUPS = ('unchanged_normal', 'all_supported', 'supported_to_fallback', 'fallback_to_supported',
          'supported_fallback_supported', 'alternating_support', 'irregular_timestamps',
          'internal_missing', 'missing_first_endpoint', 'missing_last_endpoint',
          'crossing', 'transient_clutter', 'triple_unchanged', 'single_unchanged',
          'identity_replacement_control', 'endpoint_component_permutation')
K = np.array([[1450., 0., 63.5], [0., 1450., 63.5], [0., 0., 1.]])
INVERSE = np.linalg.inv(K)


def configuration():
    return {'name': 'abstract_measurement_source_switch_sequences_v1', 'namespace': NAMESPACE,
            'cases_per_group': 8, 'groups': list(GROUPS), 'frames': 17, 'cadence_s': 2.,
            'camera': {'K': K.tolist(), 'width': 128, 'height': 128, 'exposure_s': .02},
            'ordinary_targets': 6, 'point_matching_radius_px': .35,
            'geometry': 'random_pair_direction_phase_motion_and_pair_separation_2.5_to_3.5_px',
            'fallback_error': 'paired_weak_source_bias_0.85_to_1.75_px_toward_companion',
            'old_pair_reported_sigma_px': [.20, .30], 'old_pair_random_sigma_px': .025,
            'supported_reported_and_random_sigma_px': .035,
            'unrefined_isolated_reported_and_random_sigma_px': .04,
            'unsupported_errors': 'biased_mechanism_stress; not_Gaussian_calibrated',
            'identities': 'separate_private_origin_tables_for_each_stream',
            'support': 'imposed_public_provenance_not_a_new_image_fit_or_project_acceptance_rate',
            'thresholds_tuned_on_this_batch': False}


def plan():
    return [{'id': f'T{i*8+j+1:04d}', 'group': group, 'trial': j,
             'seed': NAMESPACE*1_000_000+i*8+j} for i, group in enumerate(GROUPS) for j in range(8)]


def _rng(seed, domain):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, domain])))


def _peak(xy, covariance, seed, rms):
    xy = np.asarray(xy, dtype=float)
    b, basis, tangent = _bearing(*xy, covariance, INVERSE)
    tangent = .5*tangent+.5*tangent.T
    return {'status': 'ok', 'score': 20., 'seed_u': int(round(seed[0])), 'seed_v': int(round(seed[1])),
            'flags': {'edge': False, 'saturated': False, 'merged': False},
            'location': {'u': float(xy[0]), 'v': float(xy[1]), 'bearing': b.tolist(),
                         'tangent_basis': basis.tolist(), 'covariance_px2': covariance.tolist(),
                         'covariance_tangent_rad2': tangent.tolist(), 'residual_rms_adu': rms}}


def _supported(group, index):
    if group in ('unchanged_normal', 'triple_unchanged', 'single_unchanged', 'identity_replacement_control'):
        return False
    if group in ('all_supported', 'internal_missing', 'missing_first_endpoint', 'missing_last_endpoint',
                 'transient_clutter', 'crossing', 'endpoint_component_permutation'):
        return True
    if group in ('supported_to_fallback', 'irregular_timestamps'):
        return index < 8
    if group == 'fallback_to_supported':
        return index >= 8
    if group == 'supported_fallback_supported':
        return index < 6 or index >= 11
    if group == 'alternating_support':
        return index % 2 == 0
    raise ValueError('Unknown fixture group')


def render(case):
    group, seed = case['group'], case['seed']
    if group not in GROUPS:
        raise ValueError('Unknown fixture group')
    geometry, noise, slots = (_rng(seed, i) for i in range(3))
    angle = geometry.uniform(0., 2*math.pi)
    direction = np.array([math.cos(angle), math.sin(angle)])
    normal = np.array([-direction[1], direction[0]])
    separation = float(geometry.uniform(2.5, 3.5))
    bias = float(geometry.uniform(.85, min(1.75, .65*separation)))
    center = np.array([43., 45.]) + geometry.uniform(-.4, .4, 2)
    velocity = geometry.uniform(-.035, .035, 2)
    old_sigma = float(geometry.uniform(.20, .30))
    offsets = [np.array(p) for p in ((15., 17.), (107., 23.), (21., 104.), (107., 106.))]
    if group == 'irregular_timestamps':
        times = np.r_[0., np.cumsum(geometry.uniform(1.2, 2.8, 16))]
    else:
        times = np.arange(17)*2.
    frames = {'baseline': [], 'refined': []}
    origins = {'baseline': [], 'refined': []}
    truth, modes = [], []
    for index, timestamp in enumerate(times):
        moving_center = center+velocity*timestamp
        signed_sep = 4.8-.3*timestamp if group == 'crossing' else separation
        points = {1: moving_center-.5*signed_sep*direction,
                  2: moving_center+.5*signed_sep*direction}
        points.update({j+3: p+velocity*timestamp*.4 for j, p in enumerate(offsets)})
        if group == 'triple_unchanged':
            points[7] = moving_center+normal*2.4
        if group == 'single_unchanged':
            points = {1: moving_center}
        truth.append({'frame': index, 'points': [
            {'identity': identity+(100 if group == 'identity_replacement_control' and index >= 8 else 0),
             'xy': p.tolist()} for identity, p in sorted(points.items())]})
        supported = _supported(group, index)
        rows = []
        for identity, xy in sorted(points.items()):
            if identity == 2 and ((group == 'internal_missing' and index == 8)
                    or (group == 'missing_first_endpoint' and index == 0)
                    or (group == 'missing_last_endpoint' and index == 16)):
                continue
            origin = identity+(100 if group == 'identity_replacement_control' and index >= 8 else 0)
            biased_pair = identity in (1, 2) and group not in ('unchanged_normal', 'single_unchanged',
                                                            'triple_unchanged', 'identity_replacement_control')
            if biased_pair:
                offset = -.03*bias*direction if identity == 1 else -bias*direction
                legacy_xy = xy+offset+noise.normal(0., .025, 2)
                covariance = np.eye(2)*old_sigma**2
            else:
                legacy_xy = xy+noise.normal(0., .04, 2)
                covariance = np.eye(2)*.04**2
            old = _peak(legacy_xy, covariance, xy, 6.)
            if supported and biased_pair:
                corrected_xy = xy+noise.normal(0., .035, 2)
                new = {**deepcopy(old), 'location': _peak(corrected_xy, np.eye(2)*.035**2, xy, 3.)['location']}
            else:
                new = deepcopy(old)
            rows.append([identity, old, new, origin, origin])
        if group == 'transient_clutter' and index in (8, 9):
            xy = points[2]+direction*.55
            clutter = _peak(xy, np.eye(2)*.08**2, xy, 5.)
            rows.append([None, clutter, deepcopy(clutter), None, None])
        if group == 'endpoint_component_permutation' and index == 16:
            i, j = [k for k, row in enumerate(rows) if row[0] in (1, 2)]
            rows[i][2]['location'], rows[j][2]['location'] = rows[j][2]['location'], rows[i][2]['location']
            rows[i][4], rows[j][4] = rows[j][4], rows[i][4]
        order = slots.permutation(len(rows))
        for arm, column, label_column in (('baseline', 1, 3), ('refined', 2, 4)):
            frames[arm].append({'frame': index, 'timestamp_s': float(timestamp),
                                'peaks': [deepcopy(rows[i][column]) for i in order]})
            origins[arm].append([rows[i][label_column] for i in order])
        modes.append({'frame': index, 'pair_fit_supported': supported,
                      'reason': None if supported else 'abstract_fallback_or_nonpair'})
    first_ids = {p['identity'] for p in truth[0]['points']}
    last_ids = {p['identity'] for p in truth[-1]['points']}
    public = {'id': case['id'], 'group': group, 'selected_frames': [0, 16],
              'baseline_frames': frames['baseline'], 'refined_frames': frames['refined'],
              'measurement_sources': modes}
    labels = {'truth_frames': truth, 'origins': origins, 'required_identities': sorted(first_ids & last_ids)}
    return public, labels
