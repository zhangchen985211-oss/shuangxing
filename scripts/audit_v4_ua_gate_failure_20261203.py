"""Reconstruct one frozen track's gate costs, without data association or tuning."""

from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import numpy as np

from dualstar.f0_tracking import _detection
from audit_v4_ua_failure_diagnostics_20261203 import Evidence, ROOT, RUN, encode, require


def audit():
    evidence = Evidence()
    reg = evidence.read(RUN / 'prediction_registration.json',
                        'b54529bcf12e715507bd52ddf3476eebca9df0d17338d31a07c8d4d1e673db73')
    lock = evidence.read(RUN / 'predictions/predictions_frozen.json',
                         '5964a97ba0037b4a1064df61b8692a038bbb9c8b91487ef1fade8982f4ca56c7')
    cfg = reg['jobs']['UA']['tracking']
    track_source = 'dualstar_assoc/dualstar/f0_tracking.py'
    evidence.pin(ROOT / track_source, reg['source_sha256'][track_source])
    evidence.pin(ROOT / 'scripts/audit_v4_ua_failure_diagnostics_20261203.py')
    analysis = evidence.read(ROOT / 'runs/20261203_v4_ua_failure_diagnostics_v1/analysis.json',
                             '44eab0f50b2966ba237afcfdd1776a5191944c7d5743361c58a3d45e608092d8')
    result = evidence.read(RUN / 'predictions/UA/S3748/payload/result.json',
                           lock['scene_artifacts']['UA']['S3748']['payload/result.json'])
    tracking = result['tracking']['variants'][0]['tracking']['A']
    tracks = {row['track_id']: row for row in tracking['tracks']}
    require(tracks[5]['observations'] == [[i, 4 if i == 25 else 5] for i in range(22, 34)]
            and tracks[8]['observations'] == [[i, 5] for i in range(34, 39)],
            'Unexpected frozen split-track observations')
    scene = next(r for r in analysis['frontend']['rows'] if r['opaque_id'] == 'S3748')
    require(all(side['all_frame_detection_totals']['FP'] == side['all_frame_detection_totals']['FN'] == 0
                for side in scene['sides'].values()), 'Clean detection evidence differs')
    frames = {f['frame']: f for f in result['tracking']['frames'] if f['camera'] == 'A'}
    refs = dict(tracks[5]['observations'])
    eye2, eye4 = np.eye(2), np.eye(4)
    first = frames[22]
    d = _detection(refs[22], first['peaks'][refs[22]])
    state = np.r_[d.xy, 0., 0.]
    covariance = np.zeros((4, 4))
    covariance[:2, :2] = d.cov
    covariance[2:, 2:] = cfg['initial_velocity_sigma_rad_s'] ** 2 * eye2
    previous_time = last_matched_time = first['timestamp_s']
    last_bearing = d.bearing
    rows = []
    for frame in range(23, 35):
        entry = frames[frame]
        timestamp = entry['timestamp_s']
        dt = timestamp - previous_time
        transition = eye4.copy()
        transition[:2, 2:] = dt * eye2
        acceleration = np.vstack((dt ** 2 / 2 * eye2, dt * eye2)) * cfg['acceleration_sigma_rad_s2']
        state = transition @ state
        covariance = transition @ covariance @ transition.T + acceleration @ acceleration.T
        costs = []
        for peak, raw in enumerate(entry['peaks']):
            if raw['score'] < 5 or raw['status'] != 'ok' or raw['flags']['merged']:
                continue
            det = _detection(peak, raw)
            jump = math.atan2(np.linalg.norm(np.cross(last_bearing, det.bearing)),
                              last_bearing @ det.bearing)
            jump_limit = min(cfg['max_step_rad'], cfg['max_speed_rad_s'] * (timestamp - last_matched_time))
            innovation = det.xy - state[:2]
            innovation_covariance = covariance[:2, :2] + det.cov
            d2 = float(innovation @ np.linalg.solve(innovation_covariance, innovation))
            costs.append({'peak': peak, 'innovation_d2': d2, 'angular_jump_rad': jump,
                          'angular_jump_limit_rad': jump_limit,
                          'speed_gate_passed': jump <= jump_limit,
                          'innovation_gate_passed': d2 <= cfg['innovation_gate_d2'],
                          'finite_tracking_cost': jump <= jump_limit and d2 <= cfg['innovation_gate_d2'],
                          'innovation_xy': innovation.tolist(),
                          'innovation_covariance': innovation_covariance.tolist(),
                          'detector_u': raw['location']['u'], 'detector_v': raw['location']['v']})
        chosen_peak = refs.get(frame, 5)
        chosen = next(row for row in costs if row['peak'] == chosen_peak)
        rows.append({'frame': frame, 'frozen_track_has_observation': frame in refs,
                     'selected_peak': chosen_peak, 'selected_cost': chosen,
                     'all_peak_gate_costs': costs})
        if frame in refs:
            require(chosen['finite_tracking_cost'], 'A recorded track observation violates its frozen gates')
            det = _detection(chosen_peak, entry['peaks'][chosen_peak])
            innovation_covariance = covariance[:2, :2] + det.cov
            gain = np.linalg.solve(innovation_covariance, covariance[:, :2].T).T
            state += gain @ (det.xy - state[:2])
            residual = eye4.copy()
            residual[:, :2] -= gain
            updated = residual @ covariance @ residual.T + gain @ det.cov @ gain.T
            covariance = (updated + updated.T) / 2
            last_matched_time, last_bearing = timestamp, det.bearing
        previous_time = timestamp
    last = rows[-1]
    require(last['frame'] == 34 and not any(r['finite_tracking_cost'] for r in last['all_peak_gate_costs'])
            and last['selected_cost']['speed_gate_passed']
            and not last['selected_cost']['innovation_gate_passed'],
            'Expected innovation-gate rejection before assignment')
    events = [e for e in tracking['events'] if e.get('track_id') in (5, 8) and e['frame'] >= 33]
    require({'frame': 34, 'kind': 'miss', 'missed_frames': 1, 'track_id': 5} in events
            and {'frame': 34, 'kind': 'birth', 'peak': 5, 'track_id': 8} in events
            and {'frame': 36, 'kind': 'break', 'reason': 'miss_limit', 'track_id': 5} in events,
            'Frozen gate-failure event sequence differs')
    evidence.pin(Path(__file__).resolve())
    evidence.verify()
    return {'kind': 'v4_ua_S3748_frozen_gate_reconstruction_20261203',
            'scope': 'retrospective_public_receipt_only', 'private_truth_opened': False,
            'tracker_run': False, 'assignment_run': False, 'parameters_modified': False,
            'configuration': cfg, 'source_sha256': dict(sorted(evidence.pins.items())),
            'events': events, 'recorded_observation_prefix_replayed': True,
            'rows': rows, 'first_miss_frame': 34,
            'direct_failure': 'innovation_gate_excludes_all_links_before_assignment',
            'mechanism_not_resolved': ['motion_model_bias', 'process_uncertainty', 'localization_uncertainty']}


if __name__ == '__main__':
    payload = encode(audit())
    if len(sys.argv) == 1:
        sys.stdout.buffer.write(payload)
    elif len(sys.argv) == 3 and sys.argv[1] == '--verify':
        require(Path(sys.argv[2]).read_bytes() == payload, 'Gate reconstruction replay differs')
        print(json.dumps({'status': 'PUBLIC_GATE_RECONSTRUCTION_REPLAYED_EQUAL',
                          'sha256': sha256(payload).hexdigest()}))
    else:
        raise SystemExit('usage: audit_v4_ua_gate_failure_20261203.py [--verify PATH]')
