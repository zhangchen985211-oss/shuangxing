"""Public V4 transition-conditioned covariance counterfactual, without labels."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import sys
import time
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_info

from dualstar.io.v4_reader import _camera
from dualstar.io.v4_tracklets import _measurement
import v4_f0_track_worker as frontend
from v4_1_full_dev_worker import admitted
from v4_motion_covariance_probe_20261203 import ARMS, private_tracker
from v4_psf_public_transition_counterfactual_20261204_v4 import (
    augment_frames, configuration, support_by_reference, transition_observations,
)


ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / 'runs/20261203_v4_psf_multitarget_public_smoke_v1'
BASE = ROOT / 'runs/20261203_v4_white_acceleration_validation_v2'
PUBLIC = ROOT / 'data/v4_fresh_dev/v4_white_acceleration_validation_v2/payload/anonymous_stage'
OUT = ROOT / 'runs/20261204_v4_psf_public_transition_counterfactual_v4'
REG = OUT / 'registration.json'
SOURCES = (
    'scripts/run_v4_psf_public_transition_counterfactual_20261204_v4.py',
    'scripts/v4_psf_public_transition_counterfactual_20261204_v4.py',
    'reports/verify_v4_psf_public_transition_counterfactual_20261204_v4.py',
    'dualstar_assoc/tests/test_psf_public_transition_counterfactual_20261204_v4.py',
    'scripts/v4_motion_covariance_probe_20261203.py',
    'scripts/v4_f0_track_worker.py',
    'scripts/v4_1_full_dev_worker.py',
)


def encode(value):
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False,
                       allow_nan=False) + '\n').encode()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    h = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def load(path, expected=None):
    raw = Path(path).read_bytes()
    require(expected is None or sha256(raw).hexdigest() == expected,
            f'Input hash changed: {path}')
    return json.loads(raw)


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        stream.write(encode(value))


def register():
    require(not OUT.exists(), 'Never overwrite a public counterfactual run')
    smoke_reg = load(SMOKE / 'registration.json')
    initial_lock = load(SMOKE / 'initial_lock.json')
    replay_lock = load(SMOKE / 'replay_lock.json')
    smoke_review = load(SMOKE / 'independent_review.json')
    handoff_reg_path = SMOKE / 'handoff_audit_registration.json'
    handoff_result_path = SMOKE / 'handoff_audit.json'
    handoff_replay_path = SMOKE / 'handoff_audit_replay.json'
    require(smoke_review['all_checks_passed']
            and initial_lock['registration_sha256'] == replay_lock['registration_sha256']
            == digest(SMOKE / 'registration.json'), 'Prior public smoke locks differ')
    require(initial_lock['artifacts_sha256'] and replay_lock['artifacts_sha256'],
            'Prior public smoke has no locked artifacts')
    require(handoff_result_path.read_bytes() == handoff_replay_path.read_bytes(),
            'Prior handoff counterfactual audit does not replay exactly')
    handoff_reg = load(handoff_reg_path)
    require(handoff_reg['kind'] == 'post_hoc_public_handoff_counterfactual_audit_v1',
            'Unexpected prior handoff audit')

    pins = dict(smoke_reg['input_sha256'])
    tracked_inputs = [
        SMOKE / 'registration.json', SMOKE / 'initial_lock.json',
        SMOKE / 'replay_lock.json', SMOKE / 'independent_review.json',
        handoff_reg_path, handoff_result_path, handoff_replay_path,
    ]
    for phase_lock in (initial_lock, replay_lock):
        phase = 'initial' if phase_lock is initial_lock else 'replay'
        for relative, expected in phase_lock['artifacts_sha256'].items():
            if relative.endswith('/result.json') or relative in ('summary.json',):
                tracked_inputs.append(SMOKE / phase / relative if relative != 'summary.json'
                                      else SMOKE / phase / relative)
                require(digest(tracked_inputs[-1]) == expected,
                        f'Prior result lock differs: {relative}')
    for path in tracked_inputs:
        pins[str(path.relative_to(ROOT))] = digest(path)

    roster = smoke_reg['roster']
    require(len(roster) == 32 and len(set(roster)) == 32,
            'Expected the complete frozen public smoke roster')
    public_camera_hashes = {}
    for sid in roster:
        base_relative = f'predictions/WA/{sid}/payload/result.json'
        expected = smoke_reg['baseline_result_sha256'][sid]
        base_path = BASE / base_relative
        require(digest(base_path) == expected, f'Baseline result changed: {sid}')
        pins[str(base_path.relative_to(ROOT))] = expected
        smoke_relative = f'{sid}/result.json'
        smoke_path = SMOKE / 'initial' / smoke_relative
        expected_smoke = initial_lock['artifacts_sha256'][smoke_relative]
        require(digest(smoke_path) == expected_smoke, f'PSF smoke result changed: {sid}')
        pins[str(smoke_path.relative_to(ROOT))] = expected_smoke
        camera_relative = f'{sid}/algorithm_input/camera.json'
        camera_path = PUBLIC / camera_relative
        expected_camera = smoke_reg['public_files_sha256'][camera_relative]
        require(digest(camera_path) == expected_camera, f'Public camera metadata changed: {sid}')
        pins[str(camera_path.relative_to(ROOT))] = expected_camera
        public_camera_hashes[camera_relative] = expected_camera

    for relative in SOURCES:
        pins[relative] = digest(ROOT / relative)
    # The earlier smoke registration already locks all project Python modules
    # and test sources. Carry all those pins forward without rewriting them.
    for name, expected in smoke_reg['input_sha256'].items():
        require(digest(ROOT / name) == expected, f'Prior smoke input changed: {name}')
    save(REG, {
        'kind': 'public_transition_conditioned_covariance_counterfactual_registration_v4',
        'scope': '32 previously viewed public V4 scenes; structural diagnostics only',
        'prior_smoke_registration_sha256': digest(SMOKE / 'registration.json'),
        'prior_smoke_initial_lock_sha256': digest(SMOKE / 'initial_lock.json'),
        'prior_smoke_replay_lock_sha256': digest(SMOKE / 'replay_lock.json'),
        'prior_handoff_audit_registration_sha256': digest(handoff_reg_path),
        'roster': roster,
        'source_and_artifact_sha256': dict(sorted(pins.items())),
        'public_camera_sha256': public_camera_hashes,
        'counterfactual': configuration(),
        'tracker': {'arm': ARMS[1], 'job': smoke_reg['job'],
                    'association_rules': 'frozen_original_WA_frontend_and_admission'},
        'arms': ['baseline', 'refined_joint_psf', 'transition_covariance_only'],
        'transition_mask': 'from_original_WA_paths; consecutive actual frame refs; support bit changes',
        'metrics': ['admission decision', 'actual and complete public track counts',
                    'retained/lost/new public endpoint reference paths',
                    'public source transition and covariance intervention counts',
                    'localized strict-measurement denominator and null-location detection count'],
        'explicit_exclusions': ['truth labels', 'real target identity', 'private geometry',
                                'image NPZ archives', 'formal precision/recall/F1',
                                'new fit or calibration', 'association solver'],
        'gate': 'all_inputs_locked; exact_baseline_and_refined_tracker_replay; '
                'reuse_locked_baseline_and_refined_admission_receipts; strict_measurement_on_all_localized_detections; '
                'byte_identical_candidate_replay; independent_structural_recount',
        'limitations': [
            'Previously viewed development scenes are a mechanism cohort, not independent validation.',
            'Original WA tracks define the transition mask; this does not establish real identity continuity.',
            'Admission and endpoint reference retention are structural outputs, not identity correctness.',
            'Synthetic-cohort precision/recall gains do not transfer to the project without scored truth.',
            'The marginal outer-product addition has no calibrated coverage guarantee.',
        ],
        'project_accuracy_updated': False,
        'private_truth_access': False,
        'image_pixels_read': False,
        'association_solver_runs': 0,
        'formal_scores': 0,
    })
    return {'registration_sha256': digest(REG), 'scenes': len(roster),
            'pinned_inputs': len(pins)}


def verify_registration():
    reg = load(REG)
    require(reg['counterfactual'] == configuration(), 'Counterfactual rule changed')
    for name, expected in reg['source_and_artifact_sha256'].items():
        require(digest(ROOT / name) == expected, f'Frozen input changed: {name}')
    return reg


def public_read_guard(event, args):
    if event != 'open' or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    path = Path(os.fsdecode(args[0])).resolve()
    require(not {'labels', 'scoring', 'private_truth', 'evaluation_only'} & set(path.parts),
            'This counterfactual cannot open labels or private geometry')
    require(path.suffix != '.npz', 'This counterfactual cannot open image archives')


def endpoint_paths(tracking, side):
    require(len(tracking['variants']) == 1, 'Unexpected tracker variant count')
    eligible = tracking['variants'][0]['windows'][0]['cameras'][side]['eligible']
    result = set()
    for track in eligible:
        refs = track['observations']
        path = tuple((row['frame'], row['peak']) for row in refs)
        require(path and len({frame for frame, _ in path}) == len(path),
                'Invalid eligible endpoint path')
        result.add(path)
    return result


def endpoint_summary(original, baseline, refined, candidate):
    rows = {}
    for side in ('A', 'B'):
        base_paths = endpoint_paths(baseline, side)
        refined_paths = endpoint_paths(refined, side)
        candidate_paths = endpoint_paths(candidate, side)
        rows[side] = {
            'baseline_complete_tracks': len(base_paths),
            'refined_complete_tracks': len(refined_paths),
            'candidate_complete_tracks': len(candidate_paths),
            'refined_retained_baseline_paths': len(base_paths & refined_paths),
            'candidate_retained_baseline_paths': len(base_paths & candidate_paths),
            'candidate_lost_baseline_paths': [list(map(list, path))
                                              for path in sorted(base_paths - candidate_paths)],
            'candidate_new_paths_vs_baseline': [list(map(list, path))
                                                for path in sorted(candidate_paths - base_paths)],
            'candidate_retained_refined_paths': len(refined_paths & candidate_paths),
        }
    return rows


def attempt_outcomes(refit_receipts):
    total = Counter()
    rejected = Counter()
    for frame in refit_receipts:
        for attempt in frame['attempts']:
            if attempt['accepted']:
                total['accepted'] += 1
            else:
                total['rejected'] += 1
                rejected[attempt.get('reason') or 'missing_reason'] += 1
    return {'accepted_attempts': total['accepted'],
            'rejected_attempts': total['rejected'],
            'rejected_by_reason': dict(sorted(rejected.items()))}


def process_scene(sid, reg):
    baseline_path = BASE / f'predictions/WA/{sid}/payload/result.json'
    smoke_path = SMOKE / f'initial/{sid}/result.json'
    baseline_payload = load(baseline_path, reg['source_and_artifact_sha256'][str(baseline_path.relative_to(ROOT))])
    smoke = load(smoke_path, reg['source_and_artifact_sha256'][str(smoke_path.relative_to(ROOT))])
    original = baseline_payload['tracking']
    refined = smoke['tracking']
    require(smoke['baseline_tracking_replayed_exactly']
            and smoke['baseline_admission_replayed_exactly']
            and smoke['admission_before'] == baseline_payload['admission'],
            f'Prior locked baseline replay receipt differs: {sid}')
    camera_path = PUBLIC / sid / 'algorithm_input/camera.json'
    camera = _camera(camera_path)
    inverse = np.linalg.inv(camera.intrinsics)
    frames_base = original['frames']
    frames_refined = refined['frames']
    require(len(frames_base) == len(frames_refined), 'Frame count differs')

    support = support_by_reference(smoke['frames'], frames_refined)
    frame_times = {(frame['camera'], frame['frame']): frame['timestamp_s']
                   for frame in frames_base}
    selected, transitions = transition_observations(original, support, frame_times)
    transition_frames, covariance_receipts = augment_frames(
        frames_base, frames_refined, selected, inverse)
    checked = 0
    unlocalized = 0
    for frame in transition_frames:
        for peak in frame['peaks']:
            if peak.get('location') is None:
                unlocalized += 1
                continue
            _measurement(peak, camera, inverse)
            checked += 1

    tracker = private_tracker(ARMS[1])
    cfg = reg['tracker']['job']
    with patch.object(frontend, 'track_camera', tracker.track_camera):
        baseline_replay = frontend.track_windows(frames_base, original['windows'], cfg)
        refined_replay = frontend.track_windows(frames_refined, original['windows'], cfg)
        candidate_variants = frontend.track_windows(transition_frames, original['windows'], cfg)
    require(baseline_replay == original['variants'],
            f'Original WA tracking did not replay exactly: {sid}')
    require(refined_replay == refined['variants'],
            f'Joint PSF public tracking did not replay exactly: {sid}')
    candidate = {**refined, 'frames': transition_frames, 'variants': candidate_variants}
    _, candidate_admission = admitted(candidate, camera, cfg)
    baseline_admission = baseline_payload['admission']
    refined_admission = smoke['admission_after']

    support_counts = Counter(support.values())
    transition_by_camera = Counter(row['camera'] for row in transitions)
    augmented_by_camera = Counter(row['camera'] for row in covariance_receipts)
    outcomes = attempt_outcomes(smoke['frames'])
    route = endpoint_summary(original, original, refined, candidate)
    result = {
        'opaque_id': sid,
        'baseline': {'admission': baseline_admission, 'tracking': original},
        'refined_joint_psf': {'admission': refined_admission, 'tracking': refined},
        'transition_covariance_only': {
            'admission': candidate_admission,
            'tracking': candidate_variants,
            'tracking_frames': transition_frames,
            'transitions': transitions,
            'covariance_receipts': covariance_receipts,
        },
        'source_support_counts_by_detection': {'supported': support_counts[True],
                                               'unsupported': support_counts[False]},
        'transition_counts_by_camera': dict(sorted(transition_by_camera.items())),
        'augmented_detection_counts_by_camera': dict(sorted(augmented_by_camera.items())),
        'fit_attempt_outcomes': outcomes,
        'strict_measurements_checked': checked,
        'unlocalized_detections_skipped': unlocalized,
        'endpoint_paths': route,
        'association_solver_runs': 0,
        'formal_scores': 0,
    }
    return result


def run(replay=False):
    reg = verify_registration()
    target = OUT / ('replay.json' if replay else 'initial.json')
    require(not target.exists(), 'Never overwrite a counterfactual execution')
    sys.addaudithook(public_read_guard)
    pools = threadpool_info()
    require(pools and all(pool['num_threads'] == 1 for pool in pools),
            'Numerical libraries must be single threaded')
    started = time.monotonic()
    scenes = [process_scene(sid, reg) for sid in reg['roster']]
    result = {
        'kind': 'public_transition_conditioned_counterfactual_result_v4',
        'registration_sha256': digest(REG),
        'scene_count': len(scenes),
        'scenes': scenes,
        'aggregate': {
            'baseline_admitted': sum(s['baseline']['admission']['admitted'] for s in scenes),
            'refined_admitted': sum(s['refined_joint_psf']['admission']['admitted'] for s in scenes),
            'candidate_admitted': sum(s['transition_covariance_only']['admission']['admitted'] for s in scenes),
            'accepted_source_transitions': sum(sum(s['transition_counts_by_camera'].values()) for s in scenes),
            'transition_covariance_detection_updates': sum(sum(s['augmented_detection_counts_by_camera'].values()) for s in scenes),
            'strict_measurements_checked': sum(s['strict_measurements_checked'] for s in scenes),
            'unlocalized_detections_skipped': sum(s['unlocalized_detections_skipped'] for s in scenes),
            'baseline_complete_tracks': {side: sum(s['endpoint_paths'][side]['baseline_complete_tracks'] for s in scenes)
                                         for side in ('A', 'B')},
            'refined_complete_tracks': {side: sum(s['endpoint_paths'][side]['refined_complete_tracks'] for s in scenes)
                                        for side in ('A', 'B')},
            'candidate_complete_tracks': {side: sum(s['endpoint_paths'][side]['candidate_complete_tracks'] for s in scenes)
                                          for side in ('A', 'B')},
            'candidate_lost_baseline_endpoint_paths': {
                side: sum(len(s['endpoint_paths'][side]['candidate_lost_baseline_paths']) for s in scenes)
                for side in ('A', 'B')},
            'fit_attempts_accepted': sum(s['fit_attempt_outcomes']['accepted_attempts'] for s in scenes),
            'fit_attempts_rejected': sum(s['fit_attempt_outcomes']['rejected_attempts'] for s in scenes),
            'fit_attempts_rejected_by_reason': dict(sorted(
                sum((Counter(s['fit_attempt_outcomes']['rejected_by_reason']) for s in scenes),
                    Counter()).items())),
        },
        'private_truth_access': False,
        'image_pixels_read': False,
        'association_solver_runs': 0,
        'formal_scores': 0,
        'project_accuracy_updated': False,
    }
    raw = encode(result)
    if replay:
        require(raw == (OUT / 'initial.json').read_bytes(),
                'Public transition counterfactual replay differs')
    save(target, result)
    execution = {'elapsed_s': time.monotonic() - started,
                 'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                 'threads': [pool['num_threads'] for pool in pools],
                 'replayed_byte_identically': replay}
    save(OUT / ('replay_execution.json' if replay else 'initial_execution.json'), execution)
    lock_name = 'replay_lock.json' if replay else 'initial_lock.json'
    if not replay:
        save(OUT / lock_name, {'registration_sha256': digest(REG),
                               'result_sha256': digest(target),
                               'execution_sha256': digest(OUT / 'initial_execution.json'),
                               'private_truth_access': False, 'image_pixels_read': False,
                               'association_solver_runs': 0, 'formal_scores': 0})
    else:
        initial_lock = load(OUT / 'initial_lock.json')
        save(OUT / lock_name, {'registration_sha256': digest(REG),
                               'result_sha256': digest(target),
                               'initial_result_sha256': initial_lock['result_sha256'],
                               'execution_sha256': digest(OUT / 'replay_execution.json'),
                               'byte_identical': True,
                               'private_truth_access': False, 'image_pixels_read': False,
                               'association_solver_runs': 0, 'formal_scores': 0})
    return {**result['aggregate'], 'result_sha256': digest(target), **execution}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('register', 'run', 'replay'))
    args = parser.parse_args()
    output = register() if args.mode == 'register' else run(args.mode == 'replay')
    print(json.dumps(output, ensure_ascii=False))


if __name__ == '__main__':
    main()
