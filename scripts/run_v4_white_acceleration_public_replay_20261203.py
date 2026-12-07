"""Fixed 32-scene public tracker/admission replay after the 2-D mechanism gate."""

import argparse
import json
import os
from pathlib import Path
import sys
from types import FunctionType

from dualstar.io.v4_reader import _camera
from v4_1_full_dev_worker import admitted
import v4_f0_track_worker as frontend
import v4_motion_covariance_probe_20261203 as probe
import run_v4_motion_covariance_fixture_20261203 as mechanism
from audit_v4_ua_failure_diagnostics_20261203 import EXPECTED, PUBLIC, RUN as OLD_RUN


ROOT = probe.ROOT
RUN = ROOT / 'runs/20261203_v4_white_acceleration_public_replay_v1'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def publish(name, value):
    with (RUN / name).open('xb') as stream:
        stream.write(probe.canonical(value))


def prepare():
    require(not RUN.exists(), 'Fixed-roster replay already registered')
    mechanism.verified_registration()
    m = read(mechanism.RUN / 'evaluation.json')
    replay = read(mechanism.RUN / 'evaluation_replay.json')
    require(m['review']['decision'] == 'PASS_MECHANISM_ONLY_NEXT_FIXED_ROSTER_TRACKER_REPLAY'
            and replay['evaluation_sha256'] == probe.file_sha(mechanism.RUN / 'evaluation.json'),
            'Fixed fixture gate or replay not passed')
    old = read(OLD_RUN / 'prediction_registration.json')
    lock = read(OLD_RUN / 'predictions/predictions_frozen.json')
    source = dict(old['source_sha256'])
    for name in (*mechanism.SOURCE_FILES, 'scripts/run_v4_white_acceleration_public_replay_20261203.py'):
        source[name] = probe.file_sha(ROOT / name)
    frozen = {str((OLD_RUN / path).relative_to(ROOT)): digest for path, digest in EXPECTED.items()}
    for name in ('registration.json', 'evaluation.json', 'evaluation_replay.json', 'prediction_lock.json'):
        path = mechanism.RUN / name
        frozen[str(path.relative_to(ROOT))] = probe.file_sha(path)
    files = {}
    for scene in old['scenes']:
        sid = scene['opaque_id']
        path = OLD_RUN / f'predictions/UA/{sid}/payload/result.json'
        require(probe.file_sha(path) == lock['scene_artifacts']['UA'][sid]['payload/result.json'], 'Original receipt changed')
        files[str(path.relative_to(ROOT))] = probe.file_sha(path)
        camera = PUBLIC / sid / 'algorithm_input/camera.json'
        files[str(camera.relative_to(ROOT))] = probe.file_sha(camera)
    registration = {'kind': 'white_acceleration_fixed_32_public_replay_registration_20261203',
                    'scope': 'already_scored_development_public_tracker_only',
                    'arms': list(probe.ARMS), 'roster': old['roster'], 'scenes': old['scenes'],
                    'configuration': probe.configuration(), 'job': old['jobs']['UA'],
                    'source_sha256': source, 'frozen_evidence_sha256': frozen, 'public_files_sha256': files,
                    'private_truth_permitted': False, 'solver_permitted': False,
                    'gate': {'no_original_admission_losses': True, 'new_admission_required': True,
                             'no_original_complete_endpoint_path_losses': True,
                             'pass': 'PASS_PUBLIC_ONLY_IDENTITY_AUDIT_REQUIRED',
                             'fail': 'STOP_PUBLIC_TRACKER_REPLAY_VARIANT'}}
    RUN.mkdir(mode=0o700)
    publish('registration.json', registration)
    publish('registration_lock.json', {'registration_sha256': probe.file_sha(RUN / 'registration.json')})
    verified_registration()
    return {'status': 'FIXED_32_ROSTER_PUBLIC_REPLAY_REGISTERED', 'scenes': len(old['roster'])}


def verified_registration():
    reg = read(RUN / 'registration.json')
    require(probe.file_sha(RUN / 'registration.json') == read(RUN / 'registration_lock.json')['registration_sha256'],
            'Registration changed')
    require(reg['configuration'] == probe.configuration(), 'Probe configuration changed')
    for group in ('source_sha256', 'frozen_evidence_sha256', 'public_files_sha256'):
        for name, expected in reg[group].items():
            require(probe.file_sha(ROOT / name) == expected, f'Frozen source or input changed: {name}')
    return reg


def tracker_document(original, job, arm):
    module = probe.private_tracker(arm)
    # Preserve the frozen handoff orchestration without patching any live
    # module or copying its implementation into a competing adapter.
    globals_copy = {**frontend.track_windows.__globals__, 'track_camera': module.track_camera,
                    'TrackingConfig': module.TrackingConfig, 'select_original_tracks': module.select_original_tracks}
    call = FunctionType(frontend.track_windows.__code__, globals_copy)
    variants = call(original['frames'], original['windows'], job)
    return {**original, 'variants': variants}


def endpoint_paths(document):
    variant = document['variants'][0]
    selected = document['windows'][0]['pairs']
    result = {}
    for side in ('A', 'B'):
        indices = [r[f'frame_{side.lower()}'] for r in selected]
        result[side] = sorted([tuple((i, dict(tr['observations'])[i]) for i in indices)
                               for tr in variant['tracking'][side]['tracks']
                               if tr['stable'] and all(i in dict(tr['observations']) for i in indices)])
    return result


def compute(reg):
    outputs = {arm: {} for arm in probe.ARMS}
    for scene in reg['scenes']:
        sid = scene['opaque_id']
        result = read(OLD_RUN / f'predictions/UA/{sid}/payload/result.json')
        camera = _camera(PUBLIC / sid / 'algorithm_input/camera.json')
        for arm in probe.ARMS:
            document = tracker_document(result['tracking'], reg['job'], arm)
            _, decision = admitted(document, camera, reg['job'])
            if arm == probe.ARMS[0]:
                require(document == result['tracking'] and decision == result['admission'],
                        f'Frozen original tracking/admission failed to replay: {sid}')
            outputs[arm][sid] = {'tracking': document, 'admission': decision,
                                  'public_endpoint_paths': endpoint_paths(document)}
    return outputs


def summarize(outputs, reg):
    old, new = probe.ARMS
    gained, lost, path_losses, changed = [], [], {}, []
    for sid in reg['roster']:
        a, b = outputs[old][sid], outputs[new][sid]
        if b['admission']['admitted'] and not a['admission']['admitted']:
            gained.append(sid)
        if a['admission']['admitted'] and not b['admission']['admitted']:
            lost.append(sid)
        if a['tracking'] != b['tracking']:
            changed.append(sid)
        for side in ('A', 'B'):
            before = set(tuple(tuple(p) for p in path) for path in a['public_endpoint_paths'][side])
            after = set(tuple(tuple(p) for p in path) for path in b['public_endpoint_paths'][side])
            missing = before - after
            if missing:
                path_losses.setdefault(sid, {})[side] = [list(map(list, p)) for p in sorted(missing)]
    reasons = (['original_admission_lost'] if lost else []) + (['original_complete_endpoint_paths_lost'] if path_losses else [])
    if not gained:
        reasons.append('no_new_admission')
    decision = reg['gate']['fail' if reasons else 'pass']
    return {'kind': 'fixed_32_public_tracker_replay_summary_20261203', 'scenes': len(reg['roster']),
            'original_tracking_and_admission_replayed_all_32': True, 'project_private_truth_opened': False,
            'association_solver_runs': 0, 'raw_images_opened': False, 'new_samples': 0,
            'admitted': {arm: sum(outputs[arm][sid]['admission']['admitted'] for sid in reg['roster'])
                         for arm in probe.ARMS}, 'newly_admitted': gained, 'admission_losses': lost,
            'original_endpoint_path_losses': path_losses, 'tracking_documents_changed': changed,
            'decision': decision, 'stop_reasons': reasons,
            'identity_correctness_not_yet_evaluated': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('prepare', 'predict', 'verify'))
    step = parser.parse_args().step
    os.umask(0o077)
    if step == 'prepare':
        result = prepare()
    else:
        reg = verified_registration()
        outputs = compute(reg)
        report = summarize(outputs, reg)
        if step == 'predict':
            publish('public_tracking_outputs.json', outputs)
            publish('summary.json', report)
            publish('prediction_lock.json', {'registration_sha256': probe.file_sha(RUN / 'registration.json'),
                                            'outputs_sha256': probe.file_sha(RUN / 'public_tracking_outputs.json'),
                                            'summary_sha256': probe.file_sha(RUN / 'summary.json'),
                                            'truth_opened': False, 'tasks': len(reg['roster'])*2})
            result = report
        else:
            lock = read(RUN / 'prediction_lock.json')
            require(lock['registration_sha256'] == probe.file_sha(RUN / 'registration.json')
                    and lock['outputs_sha256'] == probe.file_sha(RUN / 'public_tracking_outputs.json')
                    and lock['summary_sha256'] == probe.file_sha(RUN / 'summary.json')
                    and (RUN / 'public_tracking_outputs.json').read_bytes() == probe.canonical(outputs)
                    and (RUN / 'summary.json').read_bytes() == probe.canonical(report), 'Public replay bytes differ')
            result = {'status': 'FIXED_32_PUBLIC_REPLAY_EQUAL', 'decision': report['decision'],
                      'tasks': len(reg['roster'])*2, 'prediction_lock_sha256': probe.file_sha(RUN / 'prediction_lock.json')}
            publish('replay_receipt.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
