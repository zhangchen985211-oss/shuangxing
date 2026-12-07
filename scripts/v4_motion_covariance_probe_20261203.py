"""Experimental process-covariance comparison on frozen 2-D fixtures.

The original tracker and association rules are loaded into private module
instances. Only the process covariance of the experimental instance changes.
This module is not connected to the project's prediction pipeline.
"""

from dataclasses import asdict
from hashlib import sha256
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np

from dualstar import f0_tracking as frozen
from dualstar.geometry.essential import tangent_basis


ROOT = Path(__file__).resolve().parents[1]
REFERENCE_DT_S = 2.0
ARMS = ('original_discrete_acceleration', 'continuous_white_acceleration')


def canonical(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()


def file_sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def process_covariance(dt, sigma, model, reference_dt=REFERENCE_DT_S):
    if not (math.isfinite(dt) and dt > 0 and math.isfinite(sigma) and sigma > 0
            and math.isfinite(reference_dt) and reference_dt > 0):
        raise ValueError('Positive finite time and process scale required')
    eye = np.eye(2)
    if model == ARMS[0]:
        acceleration = np.vstack((dt ** 2 / 2 * eye, dt * eye)) * sigma
        return acceleration @ acceleration.T
    if model != ARMS[1]:
        raise ValueError('Unknown process covariance model')
    # q has units rad^2 / s^3. At the fixed reference cadence the two
    # models have equal velocity-increment variance; position variance is
    # 4/3 of the original. At other cadences the time scaling also differs.
    spectral_density = sigma ** 2 * reference_dt
    return spectral_density * np.block([[dt ** 3 / 3 * eye, dt ** 2 / 2 * eye],
                                        [dt ** 2 / 2 * eye, dt * eye]])


def private_tracker(model):
    if model not in ARMS:
        raise ValueError('Unknown tracker model')
    name = f'_motion_covariance_fixture_{model}'
    spec = importlib.util.spec_from_file_location(name, frozen.__file__)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclass resolves its own module here.
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(name, None)
    if model == ARMS[1]:
        class WhiteAccelerationTrack(module._Track):
            def predict(self, dt, cfg):
                transition = np.eye(4)
                transition[:2, 2:] = dt * np.eye(2)
                self.state = transition @ self.state
                self.cov = (transition @ self.cov @ transition.T
                            + process_covariance(dt, cfg.acceleration_sigma_rad_s2, model))
        module._Track = WhiteAccelerationTrack
    return module


def peak_from_chart(xy, covariance):
    xy = np.asarray(xy, dtype=float)
    covariance = np.asarray(covariance, dtype=float)
    bearing = np.r_[xy, 1.]
    bearing /= np.linalg.norm(bearing)
    basis = tangent_basis(bearing)
    transform = (basis[:2] - xy[:, None] * basis[2]) / bearing[2]
    inverse = np.linalg.inv(transform)
    tangent_cov = inverse @ covariance @ inverse.T
    tangent_cov = (tangent_cov + tangent_cov.T) / 2
    return {'status': 'ok', 'score': 8., 'flags': {'merged': False},
            'location': {'bearing': bearing.tolist(), 'tangent_basis': basis.tolist(),
                         'covariance_tangent_rad2': tangent_cov.tolist()}}


def minimal_frames(frames):
    rows = []
    for frame in frames:
        peaks = []
        for peak in frame['peaks']:
            row = {key: peak[key] for key in ('status', 'score', 'flags')}
            if peak['status'] == 'ok':
                row['location'] = {key: peak['location'][key]
                                   for key in ('bearing', 'tangent_basis', 'covariance_tangent_rad2')}
            peaks.append(row)
        rows.append({'frame': frame['frame'], 'timestamp_s': frame['timestamp_s'], 'peaks': peaks})
    return rows


def fixed_path_diagnostics(frames, observations, model, config):
    """One-step predictions using only the observation prefix, without gates.

    Paths are known fixture correspondences and are diagnostic inputs only;
    they never enter track_camera's unlabeled data-association decisions.
    """
    module = private_tracker(model)
    cfg = module.TrackingConfig(**config)
    by_frame = {row['frame']: row for row in frames}
    start_frame, peak = observations[0]
    entry = by_frame[start_frame]
    det = module._detection(peak, entry['peaks'][peak])
    track = module._Track.start(0, det, start_frame, entry['timestamp_s'], cfg)
    previous_time = entry['timestamp_s']
    rows = []
    for frame, peak in observations[1:]:
        entry = by_frame[frame]
        dt = entry['timestamp_s'] - previous_time
        track.predict(dt, cfg)
        det = module._detection(peak, entry['peaks'][peak])
        innovation = det.xy - track.state[:2]
        cov = track.cov[:2, :2] + det.cov
        gain = np.linalg.solve(cov, track.cov[:, :2].T).T
        d2 = float(innovation @ np.linalg.solve(cov, innovation))
        rows.append({'frame': frame, 'peak': peak, 'innovation_d2': d2,
                     'passes_innovation_gate': d2 <= cfg.innovation_gate_d2,
                     'predicted_xy': track.state[:2].tolist(), 'predicted_velocity': track.state[2:].tolist(),
                     'innovation_xy': innovation.tolist(),
                     'innovation_covariance': cov.tolist(),
                     'position_gain_diag': np.diag(gain[:2]).tolist(),
                     'scaled_velocity_gain_diag': (dt * np.diag(gain[2:])).tolist(),
                     'gaussian_predictive_score_without_constant': d2 + float(np.linalg.slogdet(cov)[1]),
                     'prediction_error_norm': float(np.linalg.norm(innovation))})
        track.update(det, frame, entry['timestamp_s'])
        previous_time = entry['timestamp_s']
    return rows


def fixture_metrics(case, labels, output):
    """Evaluate fixture track identities, separate from project edge metrics."""
    selected = case['selected_frames']
    eligible = [tr for tr in output['tracks'] if tr['stable']
                and set(selected) <= {i for i, _ in tr['observations']}]
    refs = {(row['frame'], row['peak']): row['identity'] for row in labels['observations']}
    stable_ids = []
    switches = 0
    impure = 0
    for track in eligible:
        values = [refs[tuple(ref)] for ref in track['observations']]
        known = [v for v in values if v is not None]
        switches += sum(a != b for a, b in zip(known, known[1:]))
        if len(set(known)) != 1 or any(v is None for v in values):
            impure += 1
        if len(set(values)) == 1 and None not in values:
            stable_ids.append(values[0])
    unique = set(stable_ids)
    expected = set(labels['required_identities'])
    return {'tracks': len(output['tracks']), 'eligible_tracks': len(eligible),
            'eligible_identity_switches': switches, 'eligible_impure_or_false_tracks': impure,
            'correct_complete_identities': len(unique & expected),
            'required_identities': len(expected),
            'complete_identity_set_exact': (unique == expected and len(stable_ids) == len(unique)
                                            and len(eligible) == len(stable_ids)),
            'event_counts': dict(sorted(__import__('collections').Counter(e['kind'] for e in output['events']).items()))}


def configuration():
    return {'arms': list(ARMS), 'tracking': asdict(frozen.TrackingConfig()),
            'threshold': 5., 'reference_cadence_s': REFERENCE_DT_S,
            'white_acceleration_spectral_density_rad2_s3':
                frozen.TrackingConfig().acceleration_sigma_rad_s2 ** 2 * REFERENCE_DT_S,
            'normalization': 'equal_velocity_process_variance_at_reference_cadence',
            'position_process_variance_ratio_at_reference_cadence': 4 / 3,
            'unchanged': ['innovation_gate', 'angular_gates', 'measurement_covariance', 'initial_state_covariance',
                          'assignment', 'ambiguity_cost_delta', 'miss_and_birth_costs', 'stability',
                          'actual_selected_observations_required']}
