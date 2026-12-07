"""Frozen, public-image-only frontend handoff smoke; never solve or score.

Each scene has an isolated bounded worker. Deterministic results and variable
resource receipts are separate, permitting byte-for-byte independent replay.
"""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_info

from dualstar.io.v4_reader import read_public_sequence, sequence_id
from dualstar.io.v4_tracklets import _measurement
import v4_f0_track_worker as frontend
from v4_1_full_dev_worker import admitted
from v4_motion_covariance_probe_20261203 import ARMS, private_tracker
from v4_psf_multitarget_adapter_20261203 import configuration, refine_frame
from v4_joint_psf_model_20261203 import configuration as fit_configuration


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'runs/20261203_v4_white_acceleration_validation_v2'
PUBLIC = ROOT / 'data/v4_fresh_dev/v4_white_acceleration_validation_v2/payload/anonymous_stage'
OUT = ROOT / 'runs/20261203_v4_psf_multitarget_public_smoke_v1'
REG = OUT / 'registration.json'
CALIBRATION = ROOT / 'runs/20261203_v4_joint_psf_synthetic_mechanism_v1/calibration.json'
EXPECTED_LOCK = '2ab5a4d4edff9cc26b1564ba8effcf3e68a8d449855fd2ada4c3e35ce707a243'
VARIANCE_SCALE = 3.521639332533703
MEMORY_BYTES, STAGE_S, WORKER_S = 2**31, 20., 45.
NEW_SOURCES = (
    'scripts/run_v4_psf_multitarget_public_smoke_20261203.py',
    'scripts/v4_psf_multitarget_adapter_20261203.py',
    'scripts/v4_psf_covariance_bridge_20261203.py',
    'scripts/v4_psf_fit_receipt_20261203.py',
    'scripts/v4_joint_psf_model_20261203.py',
    'dualstar_assoc/tests/test_psf_multitarget_adapter_20261203.py',
    'dualstar_assoc/tests/test_psf_covariance_bridge_20261203.py',
    'reports/verify_v4_psf_multitarget_public_smoke_20261203.py',
)


def encode(document):
    return (json.dumps(document, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    result = sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''):
            result.update(chunk)
    return result.hexdigest()


def load(path, expected=None):
    raw = Path(path).read_bytes()
    require(expected is None or sha256(raw).hexdigest() == expected, f'Input hash changed: {path}')
    return json.loads(raw)


def save_new(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        stream.write(encode(document))


def public_only(event, args):
    if event != 'open' or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    path = Path(os.fsdecode(args[0])).resolve()
    require(not {'scoring', 'labels', 'private_truth', 'evaluation_only'} & set(path.parts),
            f'Labels, private geometry and scores are outside this smoke: {path}')
    if path.suffix == '.npz':
        require(path.is_relative_to(PUBLIC) and path.parent.name == 'algorithm_input'
                and path.name in ('A.npz', 'B.npz'), 'Only public camera image archives may be opened')


def verify_pins(reg):
    for name, expected in reg['input_sha256'].items():
        require(digest(ROOT / name) == expected, f'Frozen source/input changed: {name}')


def register():
    require(not OUT.exists(), 'Use a new run rather than overwrite a registered experiment')
    lock_path = BASE / 'predictions/predictions_frozen.json'
    lock = load(lock_path, EXPECTED_LOCK)
    previous = load(BASE / 'prediction_registration.json', lock['registration_sha256'])
    public_lock = load(BASE / 'predictions/public_frozen.json', lock['public_frozen_sha256'])
    manifest = load(BASE / 'predictions/public_manifest.json', public_lock['manifest_sha256'])
    require(previous['roster'] == lock['roster'] == manifest['roster'] and len(lock['roster']) == 32,
            'The complete original 32-scene roster is required')
    require(load(CALIBRATION)['arms']['shared_shape']['variance_scale'] == VARIANCE_SCALE,
            'Frozen synthetic variance scale changed')
    pins = dict(previous['source_sha256'])
    for name, expected in pins.items():
        require(digest(ROOT / name) == expected, f'Baseline source changed: {name}')
    for path in [*map(lambda p: ROOT / p, NEW_SOURCES),
                 *sorted((ROOT / 'dualstar_assoc/dualstar').rglob('*.py')),
                 lock_path, BASE / 'prediction_registration.json',
                 BASE / 'predictions/public_frozen.json', BASE / 'predictions/public_manifest.json', CALIBRATION]:
        pins[str(path.relative_to(ROOT))] = digest(path)
    result_files = {}
    for sid in previous['roster']:
        relative = f'predictions/WA/{sid}/payload/result.json'
        expected = lock['scene_artifacts']['WA'][sid]['payload/result.json']
        require(digest(BASE / relative) == expected, f'Baseline public receipt changed: {sid}')
        result_files[sid] = expected
        pins[str((BASE / relative).relative_to(ROOT))] = expected
    images = {f'{sid}/algorithm_input/{name}': manifest['files'][f'{sid}/algorithm_input/{name}']
              for sid in previous['roster'] for name in ('A.npz', 'B.npz', 'camera.json')}
    reg = {
        'kind': 'multitarget_count_preserving_public_frontend_smoke_registration_v1',
        'scope': 'all_32_previously_scored_development_scenes; public_interface_and_resources_only',
        'roster': previous['roster'], 'baseline_result_sha256': result_files,
        'input_sha256': dict(sorted(pins.items())), 'public_files_sha256': images,
        'adapter': configuration(), 'fitter': fit_configuration(),
        'variance_scale': VARIANCE_SCALE, 'job': previous['jobs']['WA'],
        'resources': {'threads': 1, 'worker_address_space_bytes': MEMORY_BYTES,
                      'maximum_peak_rss_bytes': MEMORY_BYTES,
                      'new_adapter_tracking_admission_budget_s': STAGE_S,
                      'worker_outer_timeout_s': WORKER_S},
        'selection': 'every_scene_and_all_34_original_full_window_frames; no_outcome_selection',
        'checks': ['exact_old_WA_tracking_and_admission_replay', 'fixed_frame_metadata_and_detection_count',
                   'unchanged_nonlocation_fields_and_unselected_peaks', 'strict_measurement_on_every_modified_peak',
                   'full_joint_covariance_retained_with_conservative_individual_export',
                   'unchanged_WA_tracker_and_admission_handoff', 'bounded_resources', 'byte_identical_result_replay'],
        'engineering_gate': 'all_checks_pass_and_at_least_one_accepted_public_pair',
        'route_gate': 'engineering_gate_and_no_lost_admission; otherwise_review_before_new_sample_experiment',
        'association_solver_runs': 0, 'formal_scores': 0, 'private_truth_access': False,
        'limitations': ['Previously viewed development images are not an independent validation cohort.',
                       'Admission and track changes do not establish correctness or precision/recall gains.',
                       'Budget covers the new cached-front-end stage, not cold F0 or association solving.',
                       'Covariance dominance is conditional on the supplied covariance and local linearization.'],
    }
    verify_pins(reg)
    save_new(REG, reg)
    return {'registration_sha256': digest(REG), 'scenes': len(reg['roster'])}


def timeout_handler(signum, frame):
    raise TimeoutError('Frozen public smoke stage exceeded its wall-clock budget')


def scene_worker(sid, output):
    sid = sequence_id(sid)
    reg = load(REG)
    require(sid in reg['roster'], 'Scene is outside the frozen roster')
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY_BYTES, MEMORY_BYTES))
    pools = [{'api': x['internal_api'], 'threads': x['num_threads']} for x in threadpool_info()]
    require(pools and all(p['threads'] == 1 for p in pools), 'Numerical libraries must be single threaded')
    require(configuration() == reg['adapter'] and fit_configuration() == reg['fitter'], 'Frozen rule changed')
    read_started = time.monotonic()
    for name in ('A.npz', 'B.npz', 'camera.json'):
        relative = f'{sid}/algorithm_input/{name}'
        require(digest(PUBLIC / relative) == reg['public_files_sha256'][relative], 'Public input changed')
    payload = load(BASE / f'predictions/WA/{sid}/payload/result.json', reg['baseline_result_sha256'][sid])
    original = payload['tracking']
    saved_original = deepcopy(original)
    sequence = read_public_sequence(PUBLIC, sid)
    inverse = np.linalg.inv(sequence.camera.intrinsics)
    require([(f['camera'], f['frame']) for f in original['frames']]
            == [(cam, i) for cam in ('A', 'B') for i in range(22, 39)], 'Full-window frame roster changed')
    tracker = private_tracker(ARMS[1])
    cfg = reg['job']
    read_s = time.monotonic() - read_started
    replay_started = time.monotonic()
    with patch.object(frontend, 'track_camera', tracker.track_camera):
        replayed = frontend.track_windows(original['frames'], original['windows'], cfg)
    require(replayed == original['variants'], f'Old WA tracking does not replay exactly: {sid}')
    _, before = admitted(original, sequence.camera, cfg)
    require(before == payload['admission'], f'Old admission does not replay exactly: {sid}')
    replay_s = time.monotonic() - replay_started
    old_f0 = {(f['camera'], f['frame']): f['peaks'] for f in payload['frontend_refit']['baseline_frames']}
    frames, receipts, modified_refs = [], [], []
    strict_count = 0
    stage_started = time.monotonic()
    stop = stage_started + STAGE_S
    signal.signal(signal.SIGALRM, timeout_handler)
    signal.setitimer(signal.ITIMER_REAL, STAGE_S)
    for frame in original['frames']:
        side, index = frame['camera'], frame['frame']
        exposure = sequence.a if side == 'A' else sequence.b
        require(float(exposure.timestamps_s[index]) == frame['timestamp_s'], 'Exposure timestamp changed')
        refined, attempts = refine_frame(exposure.images[index], frame['peaks'], inverse, reg['variance_scale'],
                                        original_peaks=old_f0[side, index], deadline=stop)
        require(len(refined) == len(frame['peaks']), 'Detection count changed')
        allowed = {i for r in attempts if r['accepted'] for i in r['peak_indices']}
        changed = []
        for i, (old, new) in enumerate(zip(frame['peaks'], refined, strict=True)):
            require({k: v for k, v in new.items() if k != 'location'}
                    == {k: v for k, v in old.items() if k != 'location'}, 'Peak provenance changed')
            if i not in allowed:
                require(old == new, 'Unselected or refused peak changed')
            if old != new:
                require(i in allowed, 'Changed peak has no supported fit receipt')
                _measurement(new, sequence.camera, inverse)
                strict_count += 1
                changed.append(i)
                modified_refs.append([side, index, i])
        frames.append({**frame, 'peaks': refined})
        receipts.append({'camera': side, 'frame': index, 'changed_peak_indices': changed, 'attempts': attempts})
    refit_s = time.monotonic() - stage_started
    tracking_started = time.monotonic()
    with patch.object(frontend, 'track_camera', tracker.track_camera):
        modified = {**original, 'frames': frames, 'variants': frontend.track_windows(frames, original['windows'], cfg)}
    tracking_s = time.monotonic() - tracking_started
    _, after = admitted(modified, sequence.camera, cfg)
    stage_s = time.monotonic() - stage_started
    signal.setitimer(signal.ITIMER_REAL, 0.)
    require(stage_s <= STAGE_S and original == saved_original, 'Budget overrun or original payload mutation')
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    require(peak_rss < MEMORY_BYTES, 'Peak RSS exceeds the registered memory gate')
    result = {'opaque_id': sid, 'registration_sha256': digest(REG),
              'baseline_tracking_replayed_exactly': True, 'baseline_admission_replayed_exactly': True,
              'tracking': modified, 'admission_before': before, 'admission_after': after,
              'frames': receipts, 'modified_peak_refs': modified_refs, 'strict_measurements_checked': strict_count,
              'tracking_variants_changed': modified['variants'] != original['variants'],
              'association_solver_runs': 0, 'formal_scores': 0}
    resources = {'opaque_id': sid, 'read_hash_and_setup_s': read_s, 'baseline_replay_s': replay_s,
                 'new_adapter_and_strict_checks_s': refit_s, 'modified_tracking_s': tracking_s,
                 'new_stage_s': stage_s, 'peak_rss_bytes': peak_rss, 'numerical_pools': pools,
                 'address_space_limits': list(resource.getrlimit(resource.RLIMIT_AS)),
                 'python': sys.version.split()[0], 'numpy': np.__version__}
    save_new(output / 'result.json', result)
    save_new(output / 'resources.json', resources)


def run(replay=False):
    reg = load(REG)
    verify_pins(reg)
    root = OUT / ('replay' if replay else 'initial')
    require(not root.exists(), 'Never overwrite a smoke execution')
    if replay:
        load(OUT / 'initial_lock.json')
    root.mkdir()
    env = dict(os.environ, PYTHONPATH=f'{ROOT / "dualstar_assoc"}:{ROOT / "scripts"}',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    rows, artifacts, resources, failures = [], {}, [], []
    started = time.monotonic()
    for sid in reg['roster']:
        directory = root / sid
        directory.mkdir()
        command = [sys.executable, str(Path(__file__).resolve()), 'worker', '--scene', sid, '--output', str(directory)]
        try:
            completed = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, timeout=WORKER_S)
            require(completed.returncode == 0, completed.stderr.decode(errors='replace')[-3500:])
            result = load(directory / 'result.json')
            receipt = load(directory / 'resources.json')
            if replay:
                require((directory / 'result.json').read_bytes() == (OUT / 'initial' / sid / 'result.json').read_bytes(),
                        f'Nonidentical deterministic replay: {sid}')
            accepted = [a for f in result['frames'] for a in f['attempts'] if a['accepted']]
            row = {'opaque_id': sid, 'accepted_pairs': len(accepted),
                   'modified_peaks': len(result['modified_peak_refs']),
                   'strict_measurements_checked': result['strict_measurements_checked'],
                   'tracking_changed': result['tracking_variants_changed'],
                   'admitted_before': result['admission_before']['admitted'],
                   'admitted_after': result['admission_after']['admitted'],
                   'actual_tracks_before': result['admission_before']['actual_track_counts'],
                   'actual_tracks_after': result['admission_after']['actual_track_counts'],
                   'reasons_after': result['admission_after']['reasons']}
            rows.append(row)
            resources.append(receipt)
            for name in ('result.json', 'resources.json'):
                artifacts[f'{sid}/{name}'] = digest(directory / name)
            print(json.dumps({**row, 'stage_s': round(receipt['new_stage_s'], 3)}), flush=True)
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            failure = {'opaque_id': sid, 'error': str(exc)}
            failures.append(failure)
            save_new(directory / 'failure.json', failure)
            artifacts[f'{sid}/failure.json'] = digest(directory / 'failure.json')
            print(json.dumps(failure), flush=True)
    verify_pins(reg)
    for relative, expected in reg['public_files_sha256'].items():
        require(digest(PUBLIC / relative) == expected, f'Public file changed: {relative}')
    accepted = sum(r['accepted_pairs'] for r in rows)
    lost = [r['opaque_id'] for r in rows if r['admitted_before'] and not r['admitted_after']]
    gained = [r['opaque_id'] for r in rows if r['admitted_after'] and not r['admitted_before']]
    engineering = not failures and len(rows) == 32 and accepted > 0
    summary = {'kind': 'public_frontend_smoke_summary_v1', 'registration_sha256': digest(REG),
               'scenes_requested': 32, 'scenes_completed': len(rows), 'failures': failures,
               'accepted_pairs': accepted, 'modified_peaks': sum(r['modified_peaks'] for r in rows),
               'strict_measurements_checked': sum(r['strict_measurements_checked'] for r in rows),
               'newly_admitted': gained, 'lost_admission': lost,
               'admitted_before': sum(r['admitted_before'] for r in rows),
               'admitted_after': sum(r['admitted_after'] for r in rows),
               'engineering_gate_passed': engineering, 'route_gate_passed': engineering and not lost,
               'rows': rows, 'association_solver_runs': 0, 'formal_scores': 0}
    save_new(root / 'summary.json', summary)
    save_new(root / 'execution.json', {'elapsed_s': time.monotonic() - started,
              'max_new_stage_s': max((r['new_stage_s'] for r in resources), default=None),
              'max_peak_rss_bytes': max((r['peak_rss_bytes'] for r in resources), default=None),
              'replayed_byte_identically': replay and not failures})
    for name in ('summary.json', 'execution.json'):
        artifacts[name] = digest(root / name)
    save_new(OUT / ('replay_lock.json' if replay else 'initial_lock.json'), {
        'registration_sha256': digest(REG), 'artifacts_sha256': artifacts,
        'engineering_gate_passed': engineering, 'route_gate_passed': engineering and not lost,
        'private_truth_access': False, 'association_solver_runs': 0, 'formal_scores': 0})
    return {k: v for k, v in summary.items() if k != 'rows'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('register', 'run', 'replay', 'worker'))
    parser.add_argument('--scene')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    sys.addaudithook(public_only)
    if args.mode == 'worker':
        scene_worker(args.scene, args.output)
    else:
        print(json.dumps(register() if args.mode == 'register' else run(args.mode == 'replay'), ensure_ascii=False))


if __name__ == '__main__':
    main()
