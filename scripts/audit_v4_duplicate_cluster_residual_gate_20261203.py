"""Replay the repaired scene's recorded prefix to inspect its remaining miss."""

from hashlib import sha256
import math
from pathlib import Path
import sys

import numpy as np

from audit_v4_wa_remaining_failures_20261203 import Evidence, ROOT, RUN, encode, require, deny_private_archives
from v4_motion_covariance_probe_20261203 import ARMS, private_tracker


MECHANISM = ROOT / 'runs/20261203_v4_duplicate_cluster_mechanism_v1'


def audit():
    ev = Evidence()
    report = ev.read(MECHANISM / 'result.json',
                     '7c02a3a2e501f73a4ab3415ed93fc86ede6054b2329728d5ae8e27006c4473c5')
    registration = ev.read(MECHANISM / 'registration.json', report['registration_sha256'])
    for relative, expected in registration['input_sha256'].items():
        # These inputs include only sources/JSON; never public image archives.
        ev.pin(ROOT / relative, expected)
    cfg = ev.read(RUN / 'prediction_registration.json')['jobs']['WA']['tracking']
    scene = next(r for r in report['scenes'] if r['opaque_id'] == 'S8752')
    tracking = scene['modified_tracking']
    frames = {f['frame']: f for f in tracking['frames'] if f['camera'] == 'A'}
    raw = tracking['variants'][0]['tracking']['A']
    paths = [t for t in raw['tracks'] if t['end_reason'] == 'miss_limit']
    require(len(paths) == 1, 'Expected one residual miss-limit track')
    path = paths[0]
    require(path['track_id'] == 2 and path['observations'][-1][0] == 32, 'Residual prefix differs')
    model = private_tracker(ARMS[1])
    config = model.TrackingConfig(**cfg)
    first, peak = path['observations'][0]
    first_entry = frames[first]
    state = model._Track.start(path['track_id'], model._detection(peak, first_entry['peaks'][peak]),
                               first, first_entry['timestamp_s'], config)
    refs = dict(path['observations'])
    previous_time = first_entry['timestamp_s']
    rows = []
    for frame in range(first + 1, 36):
        entry = frames[frame]
        timestamp = entry['timestamp_s']
        state.predict(timestamp - previous_time, config)
        costs = []
        for peak, raw_peak in enumerate(entry['peaks']):
            if raw_peak['status'] != 'ok' or raw_peak['score'] < 5 or raw_peak['flags']['merged']:
                continue
            detection = model._detection(peak, raw_peak)
            innovation = detection.xy - state.state[:2]
            covariance = state.cov[:2, :2] + detection.cov
            d2 = float(innovation @ np.linalg.solve(covariance, innovation))
            jump = math.atan2(np.linalg.norm(np.cross(state.last_bearing, detection.bearing)),
                              state.last_bearing @ detection.bearing)
            limit = min(config.max_step_rad, config.max_speed_rad_s * (timestamp - state.last_time))
            if frame >= 33:
                costs.append({'peak': peak, 'innovation_d2': d2, 'innovation_gate_passed': d2 <= config.innovation_gate_d2,
                              'angular_jump_rad': jump, 'angular_limit_rad': limit,
                              'angular_gate_passed': jump <= limit,
                              'finite_tracking_cost': math.isfinite(state.cost(detection, timestamp, config)),
                              'pixel': [raw_peak['location']['u'], raw_peak['location']['v']],
                              'image_seed': [raw_peak.get('seed_u'), raw_peak.get('seed_v')]})
        if frame in refs:
            detection = model._detection(refs[frame], entry['peaks'][refs[frame]])
            require(math.isfinite(state.cost(detection, timestamp, config)), 'Recorded prefix violates its gates')
            state.update(detection, frame, timestamp)
        if frame >= 33:
            rows.append({'frame': frame, 'all_peak_costs': costs,
                         'all_links_rejected_before_assignment': not any(r['finite_tracking_cost'] for r in costs)})
        previous_time = timestamp
    ev.pin(Path(__file__).resolve())
    ev.verify()
    return {'kind': 'duplicate_cluster_remaining_prefix_gate_audit_v1',
            'scope': 'post_hoc_public_recorded_prefix_only', 'opaque_id': 'S8752', 'camera': 'A',
            'track_id': path['track_id'], 'configuration': cfg, 'recorded_prefix_replayed': True,
            'truth_archives_opened': 0, 'image_archives_opened': 0,
            'assignment_runs': 0, 'association_solver_runs': 0, 'parameters_changed': False,
            'rows': rows, 'input_sha256': dict(sorted(ev.pins.items()))}


if __name__ == '__main__':
    sys.addaudithook(deny_private_archives)
    payload = encode(audit())
    path = MECHANISM / 'residual_gate_audit.json'
    if len(sys.argv) == 1:
        with path.open('xb') as stream:
            stream.write(payload)
    else:
        require(sys.argv[1:] == ['verify'] and path.read_bytes() == payload, 'Residual gate replay differs')
    print(f'RESIDUAL_GATE_AUDIT sha256={sha256(payload).hexdigest()}')
