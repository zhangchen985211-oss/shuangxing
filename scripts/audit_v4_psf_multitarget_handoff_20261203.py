"""Post-hoc public structural audit using fixed predictions, without refitting.

The two mixed arms are counterfactual diagnostics, not calibrated estimators
or proposed production fallbacks. In particular, they inherit no joint PSF
coverage claim. Counts and endpoint references cannot establish true identity.
"""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import resource
import sys
import time
from unittest.mock import patch

import numpy as np

from dualstar.f0 import _bearing
from dualstar.io.v4_reader import _camera
from dualstar.io.v4_tracklets import _measurement
import v4_f0_track_worker as frontend
from v4_1_full_dev_worker import admitted
from v4_motion_covariance_probe_20261203 import ARMS, private_tracker
from run_v4_psf_multitarget_public_smoke_20261203 import (
    ROOT, BASE, OUT, PUBLIC, REG, digest, encode, load, public_only, require, save_new, verify_pins,
)


PLAN = OUT / 'handoff_audit_registration.json'
MODES = ('baseline', 'positions_only', 'covariance_only', 'joint')
TEST = 'dualstar_assoc/tests/test_psf_handoff_counterfactuals_20261203.py'


def mixed_frames(before, after, inverse, mode):
    require(mode in ('positions_only', 'covariance_only'), 'Unknown counterfactual mode')
    frames, checked = deepcopy(before), 0
    require(len(before) == len(after), 'Frame count changed')
    for old_frame, new_frame, result in zip(before, after, frames, strict=True):
        require({k: v for k, v in old_frame.items() if k != 'peaks'}
                == {k: v for k, v in new_frame.items() if k != 'peaks'}, 'Frame provenance changed')
        require(len(old_frame['peaks']) == len(new_frame['peaks']), 'Peak count changed')
        for i, (old, new) in enumerate(zip(old_frame['peaks'], new_frame['peaks'], strict=True)):
            if old == new:
                continue
            point_source, covariance_source = (new, old) if mode == 'positions_only' else (old, new)
            location = deepcopy(point_source['location'])
            covariance = np.asarray(covariance_source['location']['covariance_px2'])
            bearing, basis, tangent = _bearing(location['u'], location['v'], covariance, inverse)
            tangent = .5*tangent + .5*tangent.T
            location.update(bearing=bearing.tolist(), tangent_basis=basis.tolist(),
                            covariance_px2=covariance.tolist(), covariance_tangent_rad2=tangent.tolist())
            result['peaks'][i] = {**deepcopy(old), 'location': location}
            checked += 1
    return frames, checked


def endpoint_paths(variant, side):
    return {tuple((o['frame'], o['peak']) for o in t['observations'])
            for t in variant['windows'][0]['cameras'][side]['eligible']}


def register():
    require(not PLAN.exists(), 'Audit already registered')
    reg = load(REG)
    verify_pins(reg)
    independent = load(OUT / 'independent_review.json')
    require(independent['all_checks_passed'], 'Complete the independent smoke verification first')
    pins = {str(Path(__file__).resolve().relative_to(ROOT)): digest(Path(__file__)), TEST: digest(ROOT / TEST),
            str(REG.relative_to(ROOT)): digest(REG)}
    for phase in ('initial', 'replay'):
        lock = load(OUT / f'{phase}_lock.json')
        pins[str((OUT / f'{phase}_lock.json').relative_to(ROOT))] = digest(OUT / f'{phase}_lock.json')
        for relative, expected in lock['artifacts_sha256'].items():
            path = OUT / phase / relative
            require(digest(path) == expected, 'Smoke artifact changed')
            pins[str(path.relative_to(ROOT))] = expected
    save_new(PLAN, {'kind': 'post_hoc_public_handoff_counterfactual_audit_v1',
        'trigger': 'S5177_B_complete_public_endpoint_tracks_7_to_6_despite_no_lost_scene_admission',
        'roster': reg['roster'], 'modes': list(MODES), 'input_sha256': pins,
        'source_and_configuration': 'same_frozen_smoke_rules; no_new_fit_or_threshold_choice',
        'counterfactuals': {'positions_only': 'new_pixels_and_actual_fit_RMS; old_pixel_covariance_reprojected',
                            'covariance_only': 'old_pixels_and_RMS; new_pixel_covariance_reprojected'},
        'observations': ['admission', 'stable_and_complete_track_counts', 'retained_public_endpoint_reference_pairs'],
        'solver_runs': 0, 'image_reads': 0, 'new_fits': 0, 'formal_scores': 0, 'private_truth_access': False,
        'interpretation': 'deterministic_public_pipeline_intervention; not_identity_correctness_or_independent_validation',
        'prohibited_conclusion': 'mixed_arms_have_valid_PSF_joint_coverage_or_are_deployable_fallbacks'})
    return {'registration_sha256': digest(PLAN)}


def run(replay):
    plan, reg = load(PLAN), load(REG)
    for name, expected in plan['input_sha256'].items():
        require(digest(ROOT / name) == expected, f'Audit frozen input changed: {name}')
    verify_pins(reg)
    model = private_tracker(ARMS[1])
    rows, details, negative = [], {}, {mode: [] for mode in MODES}
    started = time.monotonic()
    for sid in plan['roster']:
        old_payload = load(BASE / f'predictions/WA/{sid}/payload/result.json', reg['baseline_result_sha256'][sid])
        original = old_payload['tracking']
        full = load(OUT / 'initial' / sid / 'result.json')
        camera_path = PUBLIC / sid / 'algorithm_input/camera.json'
        require(digest(camera_path) == reg['public_files_sha256'][f'{sid}/algorithm_input/camera.json'], 'Camera changed')
        camera = _camera(camera_path)
        inverse = np.linalg.inv(camera.intrinsics)
        variants = {}
        for mode in MODES:
            if mode in ('baseline', 'joint'):
                frames = original['frames'] if mode == 'baseline' else full['tracking']['frames']
            else:
                frames, checked = mixed_frames(original['frames'], full['tracking']['frames'], inverse, mode)
                require(checked == len(full['modified_peak_refs']), 'Counterfactual point count differs')
            by_frame = {(f['camera'], f['frame']): f for f in frames}
            for side, index, peak in full['modified_peak_refs']:
                _measurement(by_frame[side, index]['peaks'][peak], camera, inverse)
            with patch.object(frontend, 'track_camera', model.track_camera):
                tracking = {**original, 'frames': frames,
                            'variants': frontend.track_windows(frames, original['windows'], reg['job'])}
            _, decision = admitted(tracking, camera, reg['job'])
            if mode == 'baseline':
                require(tracking == original and decision == old_payload['admission'], 'Baseline audit replay differs')
            if mode == 'joint':
                require(tracking == full['tracking'] and decision == full['admission_after'], 'Full audit replay differs')
            variants[mode] = {'variants': tracking['variants'], 'admission': decision}
        scene = {'opaque_id': sid, 'arms': {}}
        for mode in MODES:
            decision = variants[mode]['admission']
            arm = {'admitted': decision['admitted'], 'actual_counts': decision['actual_track_counts'],
                   'complete_counts': decision['complete_track_counts'], 'reasons': decision['reasons'], 'cameras': {}}
            for i, side in enumerate(('A', 'B')):
                a = endpoint_paths(variants['baseline']['variants'][0], side)
                b = endpoint_paths(variants[mode]['variants'][0], side)
                require(len(a) == variants['baseline']['admission']['complete_track_counts'][i]
                        and len(b) == decision['complete_track_counts'][i], 'Endpoint path recount differs')
                arm['cameras'][side] = {'baseline_complete': len(a), 'complete': len(b),
                    'retained_baseline_endpoint_paths': len(a & b),
                    'lost_baseline_endpoint_paths': [list(map(list, p)) for p in sorted(a-b)],
                    'new_endpoint_paths': [list(map(list, p)) for p in sorted(b-a)]}
                if len(b) < len(a):
                    negative[mode].append({'opaque_id': sid, 'camera': side, 'before': len(a), 'after': len(b)})
            scene['arms'][mode] = arm
        rows.append(scene)
        details[sid] = variants
    summaries = {mode: {'admitted': sum(r['arms'][mode]['admitted'] for r in rows),
        'newly_admitted': [r['opaque_id'] for r in rows if not r['arms']['baseline']['admitted'] and r['arms'][mode]['admitted']],
        'lost_admission': [r['opaque_id'] for r in rows if r['arms']['baseline']['admitted'] and not r['arms'][mode]['admitted']],
        'reduced_complete_public_tracks': negative[mode],
        'lost_baseline_endpoint_path_count': sum(len(c['lost_baseline_endpoint_paths'])
            for r in rows for c in r['arms'][mode]['cameras'].values())} for mode in MODES}
    result = {'kind': 'post_hoc_public_handoff_audit_result_v1', 'registration_sha256': digest(PLAN),
              'summaries': summaries, 'rows': rows, 'details': details,
              'new_fits': 0, 'image_reads': 0, 'solver_runs': 0, 'formal_scores': 0, 'private_truth_access': False,
              'mixed_arms_are_only_counterfactual_diagnostics': True}
    output = OUT / ('handoff_audit_replay.json' if replay else 'handoff_audit.json')
    if replay:
        require(encode(result) == (OUT / 'handoff_audit.json').read_bytes(), 'Counterfactual audit replay differs')
    save_new(output, result)
    save_new(OUT / ('handoff_audit_replay_execution.json' if replay else 'handoff_audit_execution.json'), {
        'elapsed_s': time.monotonic()-started, 'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'result_sha256': digest(output), 'replayed_byte_identically': replay})
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('register', 'run', 'replay'))
    args = parser.parse_args()
    sys.addaudithook(public_only)
    print(json.dumps(register() if args.mode == 'register' else run(args.mode == 'replay'), ensure_ascii=False))


if __name__ == '__main__':
    main()
