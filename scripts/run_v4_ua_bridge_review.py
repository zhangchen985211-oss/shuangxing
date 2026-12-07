"""Write-once engineering replay on the used affine development roster."""

import argparse
from collections import Counter
from hashlib import sha256
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

import run_v4_affine_trial as affine
import v4_tracklet_bridge_probe as bridge
from dualstar.evaluation import v4_candidate_metrics as metrics
from dualstar.io.v4_candidate import canonical_json
from dualstar.io.v4_reader import _camera, sequence_id
from run_v4_1_dev_preflight import _command
from v4_1_full_dev_worker import admitted
from v4_candidate_artifacts import check_hashes, digest, load, require, write
from v4_f0_worker import THREAD_ENV, namespace_ids


ROOT, SOURCE, DATA, PUBLIC = affine.ROOT, affine.RUN, affine.DATA, affine.PUBLIC
OUT = ROOT / 'runs/v4_ua_adjacent_bridge_review_v1'
PREDICTIONS = 'predictions_frozen.json'
REGISTRATION = 'registration.json'
PROBE = 'public_probe.json'
AUTHORIZATION = 'score_authorization.json'
WORKER = 'scripts/v4_ua_bridge_replay_worker.py'
APP = (*affine.APP, WORKER)
PROTOCOL = 'docs/审查附件/v4相邻帧轨段续接探索复核_v1.0.md'
WALL = 60.
AS_BYTES = 2**31
FILE_BYTES = 64 * 2**20
AFTER_LOCK = {'generation_receipt.json': '298f34a21e607b77a556fd86a4c56b01f03d8e9850d077c867e6bccd77e20f5b',
              'evaluation.json': 'ccf3f3552fb48c7f07d4aef2cc5bbfd4be690c29f216d3758216b7816e9d633d',
              'evaluation_lock.json': 'db6dcbc35b2e5f00d5b293d322078deb845116199251c0941eac750258f7a39b',
              'score_authorization.json': '8d14adbea8f6099c9a32826d7134115145fce1995b1968cb6e9b4fb457adfe2f'}
GATE = {'all_joins_fully_identity_consistent': True, 'min_complete_tracks_gained': 1,
        'min_exact_scenes_gained': 1, 'max_exact_scenes_lost': 0, 'min_tp_gain': 1, 'max_fp_gain': 0,
        'worker_plus_original_verified_wall_limit_s': WALL, 'affine_limit_s': affine.SCENE_CAP_S}
EXECUTOR = affine.old.executor


def value_sha(x):
    return sha256(canonical_json(x)).hexdigest()


def public_contract():
    affine.formal_unchanged()
    check_hashes(SOURCE, {**bridge.PINS, 'predictions/UA_job.json': bridge.UA_JOB_SHA})
    origin = load(SOURCE / bridge.PRED_LOCK)
    check_hashes(SOURCE, {'prediction_registration.json': origin['registration_sha256'],
                          'predictions/public_frozen.json': origin['public_frozen_sha256']})
    reg = load(SOURCE / 'prediction_registration.json')
    frozen = load(SOURCE / 'predictions/public_frozen.json')
    require(reg['public_manifest_sha256'] == digest(DATA / 'anonymous_manifest.json')
            and origin['registration_sha256'] == frozen['registration_sha256'], 'Public manifest binding differs')
    check_hashes(SOURCE, {'predictions/public_manifest.json': frozen['manifest_sha256']})
    manifest = load(SOURCE / 'predictions/public_manifest.json')
    require(origin['roster'] == reg['roster'] == manifest['roster'] and manifest['release_authorized'] is False
            and len(set(origin['roster'])) == 16 and origin['terminal_rows'] == 32 and origin['truth_opened'] is False
            and reg['jobs']['UA'] == load(SOURCE / 'predictions/UA_job.json') == affine.worker.job_config('UA')
            and reg['wall_s'] == WALL and reg['memory_bytes'] == AS_BYTES and reg['file_bytes'] == FILE_BYTES,
            'Original development contract differs')
    check_hashes(ROOT, reg['source_sha256'])
    require(set(THREAD_ENV) <= {k for k, v in os.environ.items() if v == '1'}
            and EXECUTOR._runtime() == reg['runtime'], 'Use the original single-thread shuangxing environment')
    return origin, reg, manifest


def registration(origin, reg, probe):
    sources = {**reg['source_sha256'], **{p: digest(ROOT / p) for p in (
        WORKER, 'scripts/run_v4_ua_bridge_review.py', 'scripts/v4_tracklet_bridge_probe.py',
        'dualstar_assoc/tests/test_v4_tracklet_bridge_probe.py', PROTOCOL)}}
    return {'scope': 'same_used_dev_affine_16_only_no_new_families', 'roster': origin['roster'],
            'public_probe_sha256': value_sha(probe), 'ua_prediction_lock_sha256': bridge.PINS[bridge.PRED_LOCK],
            'sources': sources, 'ua_job': reg['jobs']['UA'], 'frozen_formal_test_sha256_only': bridge.FORMAL_SHA,
            'truth_allowed_only_for_changed_development_scenes_after_new_lock': True,
            'input': 'original_public_f0_peaks_and_time_plus_camera_intrinsics_only',
            'may_change_formal_or_confirm_identity': False, 'gate': GATE}


def register():
    origin, reg, _ = public_contract()
    probe = bridge.public_probe()
    OUT.mkdir(mode=0o700)
    write(OUT / PROBE, probe)
    write(OUT / REGISTRATION, registration(origin, reg, probe))
    print('BRIDGE_REGISTERED', digest(OUT / REGISTRATION), flush=True)


def open_registration():
    origin, reg, manifest = public_contract()
    probe = bridge.public_probe()
    registered = load(OUT / REGISTRATION)
    require(registered == registration(origin, reg, probe) and probe == load(OUT / PROBE),
            'Registered exploratory replay differs')
    return origin, manifest, registered


def original_scene(origin, sid):
    directory = SOURCE / 'predictions/UA' / sequence_id(sid)
    pin = origin['scene_artifacts']['UA'][sid]
    check_hashes(directory, pin)
    result, terminal = (load(directory / rel) for rel in ('payload/result.json', 'terminal.json'))
    require(result['opaque_id'] == terminal['opaque_id'] == sid and result['arm'] == terminal['arm'] == 'UA'
            and value_sha(result['tracking']) == origin['shared_tracking_sha256'][sid]
            and terminal['status'] in ('candidate', 'refused') and 0 < terminal['verified_commit_wall_s'] < WALL
            and (terminal['status'] == 'candidate') == result['admission']['admitted'], 'Invalid original UA receipt')
    return result, terminal, pin


def _handoff(tracking):
    [variant] = tracking['variants']
    [window] = variant['windows']
    return window['cameras']


def joined_view(original, job):
    source = original['tracking']
    modified, maps, proposals = bridge.apply_proposals(source, job)
    links = [{**link, 'side': side, 'new_track_id': maps[side][link['before_track_id']]}
             for side in ('A', 'B') for link in proposals[side]['links']]
    if not links:
        require(modified == source, 'No-op changed the tracking receipt')
        return modified, links
    require(not original['admission']['admitted'] and modified['frames'] == source['frames']
            and modified['windows'] == source['windows'], 'Prior admission or observations would change')
    before, after = map(_handoff, (source, modified))
    for side in ('A', 'B'):
        trial = {entry['track_id']: entry['observations'] for entry in after[side]['eligible']}
        for record in before[side]['eligible']:
            require(trial.get(maps[side][record['track_id']]) == record['observations'],
                    'An originally complete trajectory was lost or edited')
        observed_before, observed_after = (Counter(tuple(ref) for track in doc['variants'][0]['tracking'][side]['tracks']
                                                   for ref in track['observations']) for doc in (source, modified))
        require(observed_before == observed_after and all(n == 1 for n in observed_after.values()),
                'Observations added, removed or shared during the seam join')
    return modified, links


def check_prediction(sid, folder, host, job, batch, decision):
    result = load(folder / 'payload/result.json')
    require(result['job_sha256'] == digest(folder / 'job.json') and result['admission'] == decision
            and result['limits'] == {'as': [AS_BYTES] * 2, 'fsize': [FILE_BYTES] * 2}
            and set(result['library_threads']) == {1}
            and 0 < result['worker_peak_rss_kib'] <= AS_BYTES // 1024, 'Changed worker custody or resources')
    with affine.bind(EXECUTOR, APP=APP):
        EXECUTOR._check_isolation(sid, result['isolation'], host)
    pred = result['prediction']
    EXECUTOR._replay_candidate(pred, batch, batch, job['solver']['method'])
    diag = pred['diagnostics']
    audit = diag['affine_shortlist']
    if diag['timed_out']:
        return 'solver_timeout', result
    completed = diag['ranked_beam']
    require(diag['mappings_possible'] == diag['mappings_ranked'] == math.factorial(len(batch.ids_a))
            and diag['mappings_started'] == diag['mappings_completed'] == len(completed)
            == len({tuple(x['mapping_columns']) for x in completed}) == 32, 'Wrong shortlist/refinement budget')
    ranks = audit['selected_original_ranks']
    require(len(ranks) == len(set(ranks)) == 32 and ranks[:24] == list(range(1, 25))
            and sum(i > 32 for i in ranks) <= 8
            and all(type(i) is int and 1 <= i <= diag['mappings_possible'] for i in ranks)
            and (audit['selection'] == 'replaced' or ranks == list(range(1, 33))), 'Wrong frozen UA selection rule')
    return ('candidate' if pred['state'] == 'candidate_only' else 'undetermined'), result


def predict():
    origin, manifest, reg = open_registration()
    require(not (OUT / PREDICTIONS).exists() and not (OUT / AUTHORIZATION).exists(), 'Replay has already been run')
    job = reg['ua_job']
    work = OUT / 'changed'
    work.mkdir(mode=0o700)
    host, rows = namespace_ids(), []
    for sid in origin['roster']:
        started = time.monotonic()
        orig, terminal, source = original_scene(origin, sid)
        tracking, links = joined_view(orig, job)
        wall = terminal['verified_commit_wall_s']
        files = {}
        status, resource_ok = terminal['status'], True
        if links:
            rel = f'{sid}/algorithm_input/camera.json'
            check_hashes(PUBLIC, {rel: manifest['files'][rel]})
            camera = _camera(PUBLIC / rel)
            require(admitted(orig['tracking'], camera, job)[1] == orig['admission'], 'Original decision fails replay')
            batch, decision = admitted(tracking, camera, job)
            require(decision['selected_exposures'] == orig['admission']['selected_exposures'], 'Original epochs changed')
            folder = work / sid
            scene, output = folder / 'inputs' / sid, folder / 'payload'
            scene.mkdir(parents=True)
            output.mkdir()
            shutil.copyfile(PUBLIC / rel, scene / 'camera.json')
            write(scene / 'tracking.json', tracking)
            check_hashes(scene, {'camera.json': manifest['files'][rel]})
            write(folder / 'decision.json', decision)
            cfg = {'ua_job': job, 'input_sha256': {p.name: digest(p) for p in sorted(scene.iterdir())}}
            write(folder / 'job.json', cfg)
            status, resource_ok = 'refused', False
            if batch is not None:
                stop = started + WALL - wall
                argv = _command(WORKER, APP, folder / 'job.json', output, scene=scene)
                argv.insert(argv.index('/usr/bin/prlimit') + 1, f'--fsize={FILE_BYTES}:{FILE_BYTES}')
                with (folder / 'worker.log').open('xb') as log:
                    try:
                        proc = subprocess.run([*argv, str(stop - job['solver_reserve_s'])], stdin=subprocess.DEVNULL,
                                              stdout=log, stderr=subprocess.STDOUT,
                                              timeout=max(.01, stop - time.monotonic()), check=False)
                    except subprocess.TimeoutExpired:
                        status = 'wall_timeout'
                    else:
                        if proc.returncode:
                            status = 'worker_error'
                        else:
                            status, result = check_prediction(sid, folder, host, job, batch, decision)
                            resource_ok = (status != 'solver_timeout' and
                                           0 <= result['prediction']['diagnostics']['affine_shortlist']['wall_s']
                                           < affine.SCENE_CAP_S)
            elapsed = time.monotonic() - started
            resource_ok = resource_ok and wall + elapsed < WALL
            if wall + elapsed >= WALL:
                status = 'wall_timeout'
            files = {p.relative_to(OUT).as_posix(): digest(p) for p in sorted(folder.rglob('*')) if p.is_file()}
            print('BRIDGE_REPLAY', sid, status, f'original+replay_s={wall+elapsed:.3f}', flush=True)
        else:
            elapsed = 0.
        rows.append({'opaque_id': sid, 'old_terminal': terminal['status'], 'new_terminal': status,
                     'source_artifacts': source, 'changed_artifacts': files, 'links': links,
                     'old_commit_wall_s': wall, 'replay_wall_s': elapsed, 'resource_ok': resource_ok})
    check_hashes(ROOT, reg['sources'])
    affine.formal_unchanged()
    write(OUT / PREDICTIONS, {'registration_sha256': digest(OUT / REGISTRATION),
                             'scope': reg['scope'], 'host_namespaces': host, 'truth_opened': False,
                             'roster': origin['roster'], 'rows': rows})
    print('BRIDGE_PREDICTIONS_LOCKED', digest(OUT / PREDICTIONS), flush=True)


def verify_prediction_lock():
    origin, manifest, reg = open_registration()
    lock = load(OUT / PREDICTIONS)
    require(lock['registration_sha256'] == digest(OUT / REGISTRATION) and lock['truth_opened'] is False
            and lock['roster'] == origin['roster'] and [r['opaque_id'] for r in lock['rows']] == origin['roster'],
            'Exploratory prediction roster or registration differs')
    for row in lock['rows']:
        sid = row['opaque_id']
        old, terminal, source = original_scene(origin, sid)
        modified, links = joined_view(old, reg['ua_job'])
        require(row['source_artifacts'] == source and row['links'] == links and row['old_terminal'] == terminal['status']
                and row['old_commit_wall_s'] == terminal['verified_commit_wall_s']
                and type(row['resource_ok']) is bool,
                'Locked source or proposal differs')
        if not links:
            require(row['changed_artifacts'] == {} and row['new_terminal'] == terminal['status']
                    and row['resource_ok'] and row['replay_wall_s'] == 0, 'Unchanged comparator differs')
            continue
        check_hashes(OUT, row['changed_artifacts'])
        folder = OUT / 'changed' / sid
        require({p.relative_to(OUT).as_posix() for p in folder.rglob('*') if p.is_file()}
                == set(row['changed_artifacts']), 'Unexpected replay artifact')
        source = folder / 'inputs' / sid
        require(load(source / 'tracking.json') == modified
                and digest(source / 'camera.json') == manifest['files'][f'{sid}/algorithm_input/camera.json'],
                'Changed public view differs')
        require(load(folder / 'job.json') == {'ua_job': reg['ua_job'], 'input_sha256': {
                    name: digest(source / name) for name in ('camera.json', 'tracking.json')}}, 'Changed worker job differs')
        camera = _camera(source / 'camera.json')
        batch, decision = admitted(modified, camera, reg['ua_job'])
        require(load(folder / 'decision.json') == decision, 'Admission does not independently replay')
        status = row['new_terminal']
        check_resource = False
        if status in ('candidate', 'undetermined', 'solver_timeout'):
            require(batch is not None, 'Prediction without admission')
            expected, result = check_prediction(sid, folder, lock['host_namespaces'], reg['ua_job'], batch, decision)
            require(status == expected and result['admission'] == decision, 'Prediction replay differs')
            check_resource = status != 'solver_timeout' and (
                0 <= result['prediction']['diagnostics']['affine_shortlist']['wall_s'] < affine.SCENE_CAP_S)
        else:
            require((status == 'refused' and batch is None) or status in ('worker_error', 'wall_timeout'),
                    'Unknown replay terminal')
        require(row['replay_wall_s'] > 0 and row['resource_ok'] == (
            check_resource and row['old_commit_wall_s'] + row['replay_wall_s'] < WALL), 'Invalid staged timing')
    return lock


def authorize():
    lock = verify_prediction_lock()
    changed = [r['opaque_id'] for r in lock['rows'] if r['links']]
    require(changed and not (OUT / AUTHORIZATION).exists() and not (OUT / 'evaluation.json').exists(),
            'No changed scenes or scoring already started')
    write(OUT / AUTHORIZATION, {'prediction_lock_sha256': digest(OUT / PREDICTIONS),
                                'changed_roster': changed, 'scope': 'used_dev_changed_scenes_only',
                                'formal_truth_permitted': False, 'release_authorized': False})
    print('BRIDGE_SCORE_AUTHORIZED', changed, flush=True)


def scene_score(tracking, decision, prediction, terminal, truth):
    variant, = tracking['variants']
    tracks = {side: variant['tracking'][side]['tracks'] for side in ('A', 'B')}
    return metrics.score_scene(frames=tracking['frames'], tracks=tracks,
                               selected_exposures=decision['selected_exposures'], truth=truth,
                               threshold=variant['threshold'], admitted=decision['admitted'],
                               prediction=prediction if terminal == 'candidate' else None,
                               frozen_ids={side: {t['track_id'] for t in tracks[side]} for side in tracks})


def summary(rows):
    edges = {name: sum(row['score']['edges'][name] for row in rows) for name in ('TP', 'FP', 'FN')}
    tp, fp, fn = edges['TP'], edges['FP'], edges['FN']
    return {'scenes': len(rows), 'scene_exact': sum(row['score']['scene_exact'] for row in rows),
            'admitted': sum(row['admitted'] for row in rows), 'edges': edges,
            'precision': tp / (tp + fp) if tp + fp else None,
            'recall': tp / (tp + fn) if tp + fn else None,
            'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None}


def evaluate(record_contacts):
    lock = verify_prediction_lock()
    lock_sha = digest(OUT / PREDICTIONS)
    authorization = load(OUT / AUTHORIZATION)
    changed = [r['opaque_id'] for r in lock['rows'] if r['links']]
    require(authorization == {'prediction_lock_sha256': lock_sha, 'changed_roster': changed,
                              'scope': 'used_dev_changed_scenes_only', 'formal_truth_permitted': False,
                              'release_authorized': False}, 'Evaluation authorization differs')
    check_hashes(SOURCE, AFTER_LOCK)
    original_auth = load(SOURCE / 'score_authorization.json')
    original = load(SOURCE / 'evaluation.json')
    require(original_auth['prediction_lock_sha256'] == bridge.PINS[bridge.PRED_LOCK]
            and original['prediction_lock_sha256'] == bridge.PINS[bridge.PRED_LOCK]
            and original['roster'] == lock['roster'] and original['output_policy'] == 'candidate_only'
            and original_auth['formal_truth_permitted'] is False, 'Prior UA evaluation differs')
    prior = {row['opaque_id']: row for row in original['rows']['UA']}
    receipt = load(SOURCE / 'generation_receipt.json')
    qa_path = DATA / 'private/generation_qa.json'
    require(digest(qa_path) == receipt['generation_qa_sha256'], 'Development generator QA differs')
    qa = load(qa_path)
    contacts = OUT / 'label_access'
    if record_contacts:
        contacts.mkdir(mode=0o700)
    rows, details = [], []
    origin = load(SOURCE / bridge.PRED_LOCK)
    for row in lock['rows']:
        sid = row['opaque_id']
        baseline = prior[sid]
        if not row['links']:
            rows.append({'opaque_id': sid, 'admitted': baseline['admitted'], 'score': baseline['score']})
            continue
        paths = {side: DATA / 'payload/private_truth' / sid / f'{side}_truth.npz' for side in ('A', 'B')}
        hashes = {side: qa['payload_files'][f'private_truth/{sid}/{side}_truth.npz'] for side in paths}
        contact = {'opaque_id': sid, 'prediction_lock_sha256': lock_sha,
                   'authorization_sha256': digest(OUT / AUTHORIZATION), 'truth_sha256': hashes}
        contact_path = contacts / f'{sid}.json'
        if record_contacts:
            write(contact_path, contact)
        require(load(contact_path) == contact and digest(OUT / PREDICTIONS) == lock_sha,
                'Missing prior truth access record or changed prediction lock')
        truth = {}
        for side, path in paths.items():
            require(digest(path) == hashes[side], 'Development label hash differs')
            with np.load(path, allow_pickle=False) as archive:
                truth[side] = metrics.truth_camera({key: archive[key] for key in metrics.FIELDS})
            require(digest(path) == hashes[side], 'Development label changed while reading')
        old, terminal, _ = original_scene(origin, sid)
        old_score = scene_score(old['tracking'], old['admission'], old['prediction'], terminal['status'], truth)
        require({k: old_score[k] for k in ('edges', 'losses', 'scene_exact')} == baseline['score'],
                'Control score does not match the original locked evaluation')
        folder = OUT / 'changed' / sid
        tracking = load(folder / 'inputs' / sid / 'tracking.json')
        decision = load(folder / 'decision.json')
        worker_result = load(folder / 'payload/result.json') if (folder / 'payload/result.json').exists() else None
        prediction = worker_result['prediction'] if worker_result is not None else None
        score = scene_score(tracking, decision, prediction, row['new_terminal'], truth)
        checks = []
        for link in row['links']:
            [labeled] = [t for t in score['tracks'][link['side']] if t['track_id'] == link['new_track_id']]
            identities = {x['target_id'] for x in labeled['frame_labels']}
            good = (labeled['front_end_stable'] and labeled['stable_id'] is not None and len(identities) == 1
                    and labeled['matched_frames'] == len(link['observations']) == labeled['valid_frames']
                    and labeled['id_switches'] == 0 and not labeled['selected_unmatched_frames']
                    and not labeled['unknown_references'] and not labeled['conflicting_references'])
            checks.append({'side': link['side'], 'before_track_id': link['before_track_id'],
                           'after_track_id': link['after_track_id'], 'new_track_id': link['new_track_id'],
                           'all_observations_match_same_truth_identity': good,
                           'observation_count': len(link['observations']), 'matched_frames': labeled['matched_frames'],
                           'id_switches': labeled['id_switches']})
        rows.append({'opaque_id': sid, 'admitted': decision['admitted'],
                     'score': {k: score[k] for k in ('edges', 'losses', 'scene_exact')}})
        details.append({'opaque_id': sid, 'terminal': row['new_terminal'], 'old_score': baseline['score'],
                        'new_score': rows[-1]['score'], 'old_complete_counts': old['admission']['complete_track_counts'],
                        'new_complete_counts': decision['complete_track_counts'], 'joined_track_checks': checks,
                        'resource_ok': row['resource_ok'],
                        'affine_selection': (prediction['diagnostics']['affine_shortlist']['selection']
                                             if prediction else None)})
    baseline_rows = [{'opaque_id': sid, 'admitted': prior[sid]['admitted'], 'score': prior[sid]['score']}
                     for sid in lock['roster']]
    old_sum, new_sum = summary(baseline_rows), summary(rows)
    old_index, new_index = ({r['opaque_id']: r for r in records} for records in (baseline_rows, rows))
    gained = [sid for sid in lock['roster'] if new_index[sid]['score']['scene_exact']
              and not old_index[sid]['score']['scene_exact']]
    lost = [sid for sid in lock['roster'] if old_index[sid]['score']['scene_exact']
            and not new_index[sid]['score']['scene_exact']]
    consistent = all(c['all_observations_match_same_truth_identity'] for d in details for c in d['joined_track_checks'])
    tracks_gained = sum(sum(b - a for a, b in zip(d['old_complete_counts'], d['new_complete_counts'])) for d in details)
    passed = (consistent and tracks_gained >= GATE['min_complete_tracks_gained']
              and len(gained) >= GATE['min_exact_scenes_gained'] and len(lost) <= GATE['max_exact_scenes_lost']
              and new_sum['edges']['TP'] - old_sum['edges']['TP'] >= GATE['min_tp_gain']
              and new_sum['edges']['FP'] - old_sum['edges']['FP'] <= GATE['max_fp_gain']
              and all(d['resource_ok'] for d in details))
    require(digest(OUT / PREDICTIONS) == lock_sha, 'Lock changed while evaluating')
    return {'scope': 'used_development_exploration_not_independent_or_formal', 'prediction_lock_sha256': lock_sha,
            'old_ua': old_sum, 'bridge_replay': new_sum, 'gained_exact': gained, 'lost_exact': lost,
            'complete_tracks_gained': tracks_gained, 'all_joined_tracks_identity_consistent': consistent,
            'gate_passed': passed, 'details': details}


def score():
    require(not (OUT / 'evaluation.json').exists(), 'Evaluation already written')
    result = evaluate(True)
    write(OUT / 'evaluation.json', result)
    print('BRIDGE_SCORED', result['gate_passed'], result['old_ua'], result['bridge_replay'], flush=True)


def verify():
    require(not (OUT / 'verification.json').exists(), 'Verification already written')
    saved = load(OUT / 'evaluation.json')
    recomputed = evaluate(False)
    require(saved == recomputed, 'Independent locked-score replay differs')
    affine.formal_unchanged()
    write(OUT / 'verification.json', {'prediction_lock_sha256': digest(OUT / PREDICTIONS),
              'evaluation_sha256': digest(OUT / 'evaluation.json'), 'exact_score_replay': True,
              'formal_receipt_sha256': bridge.FORMAL_SHA})
    print('BRIDGE_SCORE_REPLAY_EQUAL', digest(OUT / 'verification.json'), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('register', 'predict', 'authorize', 'score', 'verify'))
    args = parser.parse_args()
    os.umask(0o077)
    {'register': register, 'predict': predict, 'authorize': authorize, 'score': score, 'verify': verify}[args.step]()
