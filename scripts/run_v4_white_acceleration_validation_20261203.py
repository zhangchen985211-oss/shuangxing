"""Pre-register, generate and evaluate a fresh UA/WA synthetic validation cohort."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from types import FunctionType

import numpy as np
from scipy.stats import binomtest

import run_v4_affine_trial as affine
import run_v4_fresh_dev_arms_scoring_20261123 as metrics
import register_v4_white_acceleration_validation_20261203 as protocol
import v4_white_acceleration_validation_generation_20261203 as generation
import v4_white_acceleration_validation_worker_20261203 as worker
import v4_f0_track_worker as frontend
import v4_motion_covariance_probe_20261203 as motion
from audit_v4_cu_f0_doublefit_full_tracking_20261124 import _check_frame
from dualstar.io.v4_reader import read_public_sequence
from v4_candidate_artifacts import check_hashes, digest, load, require
from v4_cu_f0_doublefit_full_tracking_worker_20261124 import digest_json


ROOT, ID, NAMESPACE, RUN, DATA, STAGE, PUBLIC, KNOWN, SLOTS = (
    getattr(generation, k) for k in ('ROOT', 'ID', 'NAMESPACE', 'RUN', 'DATA', 'STAGE', 'PUBLIC', 'KNOWN', 'SLOTS'))
ARMS = worker.ARMS
runner, bind = affine.runner, affine.bind
reusable, executor = runner.reusable, runner.executor
BASE_VALIDATE = executor._validate_result
ENTRY = 'scripts/run_v4_white_acceleration_validation_20261203.py'
WORKER = 'scripts/v4_white_acceleration_validation_worker_20261203.py'
TEST = 'dualstar_assoc/tests/test_white_acceleration_validation_20261203.py'
GEN_TEST = 'dualstar_assoc/tests/test_white_acceleration_validation_generation_20261203.py'
LAUNCHER = 'scripts/run_v4_white_acceleration_validation_screen_20261203.sh'
APP = tuple(dict.fromkeys((*affine.APP, WORKER, 'scripts/v4_motion_covariance_probe_20261203.py')))
REG, PRED, SCORE, SMOKE, PRECHECK, PRESAMPLING = (RUN / p for p in (
    'prediction_registration.json', 'predictions', 'scoring', 'engineering_smoke',
    'engineering_preflight.json', 'presampling_registration.json'))
LOCK, ORDER = reusable.LOCK, reusable.ORDER
PARALLEL = 2
SMOKE_SCENES = ('S3016', 'S3748', 'S7186')
OLD_RUN = ROOT / 'runs/20261203_v4_white_acceleration_e2e_dev_v5'
OLD_DATA = ROOT / 'data/v4_fresh_dev/v4_ua_uac_uaf_fallback_replication_v1_1'
OLD_PUBLIC = OLD_DATA / 'payload/anonymous_stage'
OLD_ARMS = dict(zip(ARMS, motion.ARMS, strict=True))
TRACKERS = {arm: motion.private_tracker(OLD_ARMS[arm]) for arm in ARMS}
SAVE = reusable.save


def value_sha(value):
    return sha256(generation.cu._bytes(value)).hexdigest()


def publish(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    SAVE(Path(path), value)


def protocol_record():
    raw = protocol.REGISTRATION.read_bytes()
    record = load(protocol.REGISTRATION)
    require(raw == protocol._encode(record)
            and record == protocol.registration_value(protocol.evidence())
            and protocol.REGISTRATION_SHA.read_text('ascii') ==
            f'{sha256(raw).hexdigest()}  registration.json\n', 'Protocol registration changed')
    return record


def execution_contract():
    record = protocol_record()
    old = load(OLD_RUN / 'registration.json')
    require(digest(ROOT / 'scripts/v4_motion_covariance_probe_20261203.py') ==
            old['source_sha256']['scripts/v4_motion_covariance_probe_20261203.py'],
            'The model selected in the earlier development comparison changed')
    jobs = {arm: worker.job_config(arm) for arm in ARMS}
    require(jobs['UA'] == old['jobs'][OLD_ARMS['UA']]
            and jobs['WA'] == {**old['jobs'][OLD_ARMS['WA']], 'arm': 'WA'},
            'Parameters differ from the frozen development comparison')
    _, genreg = generation._inputs('engineering_preflight')
    gen_sources = genreg['frozen_sha256']
    extra = (ENTRY, TEST, GEN_TEST, LAUNCHER, generation.APP, generation.PROTOCOL,
             'scripts/register_v4_white_acceleration_validation_20261203.py',
             'scripts/run_v4_fresh_dev_arms_20261123.py',
             'scripts/run_v4_fresh_dev_arms_scoring_20261123.py',
             'scripts/v4_fresh_dev_arm_scoring.py',
             'scripts/run_v4_fresh_dev_cu_20261124.py',
             'scripts/run_v4_cl_uniform_refit_20261124.py',
             'scripts/run_v4_static_pose_append_20261126.py',
             'scripts/run_v4_1_dev_preflight.py',
             'scripts/audit_v4_cu_f0_doublefit_full_tracking_20261124.py',
             'scripts/v4_1_dev_evaluate.py', 'scripts/v4_1_g1_entry_qa.py',
             'dualstar_assoc/dualstar/evaluation/__init__.py',
             'dualstar_assoc/dualstar/evaluation/v4_candidate_metrics.py',
             'dualstar_assoc/dualstar/search/assignment.py')
    paths = dict.fromkeys((*APP, *extra, *(p for p in gen_sources if p.startswith('scripts/'))))
    sources = {name: digest(ROOT / name) for name in paths}
    resources = {'wall_s': executor.WALL, 'outer_s': executor.OUTER, 'memory_bytes': executor.MEMORY,
                 'file_bytes': executor.FILE_BYTES, 'threads': 1}
    require(resources == old['resources'] and executor._runtime() == old['runtime'],
            'Frozen environment or task resource limits changed')
    check_hashes(OLD_RUN / 'app', {p: old['source_sha256'][p] for p in affine.APP})
    require(all(sources[p] == old['source_sha256'][p] for p in affine.APP),
            'Shared UA algorithm or preprocessing changed')
    return {'kind': 'white_acceleration_fresh_synthetic_validation_execution_v2',
            'batch_id': ID, 'namespace': NAMESPACE, 'families': len(SLOTS), 'tasks': len(SLOTS)*len(ARMS),
            'known_exclusion_families': KNOWN, 'unknown_history_excluded': False,
            'full_source_catalog_coverage': False,
            'protocol_registration_sha256': digest(protocol.REGISTRATION),
            'protocol_sha256': digest(ROOT / generation.PROTOCOL),
            'source_sha256': sources, 'generation_source_sha256': gen_sources,
            'generation_contract': generation.contract(), 'runtime': executor._runtime(),
            'resources': resources, 'jobs': jobs, 'arms': {a: jobs[a]['solver'] for a in ARMS},
            'shared_input_requirement': 'same_images_prefit_peaks_full_window_refit_and_exposures',
            'allowed_difference': 'tracking_process_covariance_and_its_downstream_results',
            'truth_boundary': {'generator': 'isolated_render_and_schema_QA_only',
                               'prediction': 'public_scene_files_only_no_truth_mount',
                               'scoring': 'new_truth_archives_after_complete_prediction_lock_and_replay'},
            'max_parallel_families': PARALLEL, 'smoke_scenes': list(SMOKE_SCENES),
            'prior_development_prediction_lock_sha256': digest(OLD_RUN/'predictions/predictions_frozen.json'),
            'scoring': {**record['scoring_gate'], 'same_tracking_and_admission_required': False,
                        'same_public_inputs_tracking_and_admission_required': False,
                        'same_public_input_and_prefit_detection_required': True,
                        'scope': 'new_same_generator_synthetic_validation_only',
                        'actual_truth_access': 'after_prediction_lock_and_readonly_replay',
                        'minimum_net_exact_gain': 1, 'maximum_exact_losses': 0,
                        'minimum_net_tp_gain': 1, 'maximum_fp_increase': 0,
                        'maximum_new_failures': 0, 'commit_wall_limit_s': executor.WALL},
            'presampling_implementation_review': {
                'corrected_registration_field': 'same_public_inputs_tracking_and_admission_required',
                'registered_value': True, 'effective_value': False,
                'reason': 'The protocol varies the tracker process covariance, so tracks and admission may change. Public inputs and preprocessing must remain identical; this is enforced separately.'},
            'formal_results_modified': False, 'release_authorized': False}


def _checked_experiment(exp):
    require(exp == execution_contract(), 'Execution source, environment or configuration changed')
    return exp


@contextmanager
def batch_guard():
    generation.require_host(writer=True)
    require(RUN.is_dir() and RUN.resolve() == RUN, 'Missing canonical protocol registration directory')
    with (RUN/'execution.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol_record()
        yield


def layout(scenes):
    tasks = ((row['opaque_id'], arm) for row in scenes for arm in generation.arm_order(row['index']))
    return [{'ordinal': i, 'opaque_id': sid, 'arm': arm} for i, (sid, arm) in enumerate(tasks, 1)]


def validate_result(run, sid, result, scene, reg, arm):
    clean = {k: v for k, v in result.items() if k != 'frontend_refit'}
    state = BASE_VALIDATE(run, sid, clean, scene, reg, arm)
    track, fit, cfg = result['tracking'], result['frontend_refit'], reg['jobs'][arm]
    require(fit is not None and 0 < result['phase_s']['doublefit'] <= result['phase_s']['frontend_admission'],
            'Frozen full-window preprocessing was not used')
    for before, after, receipt in zip(fit['baseline_frames'], track['frames'], fit['frames'], strict=True):
        _check_frame(before, after, receipt)
        require(receipt['baseline_peaks_sha256'] == digest_json(before['peaks']), 'Prefit peaks changed')
    model = TRACKERS[arm]
    globals_copy = {**frontend.track_windows.__globals__, 'track_camera': model.track_camera,
                    'TrackingConfig': model.TrackingConfig, 'select_original_tracks': model.select_original_tracks}
    call = FunctionType(frontend.track_windows.__code__, globals_copy)
    require(call(track['frames'], track['windows'], cfg) == track['variants'],
            f'Tracker replay differs: {arm}/{sid}')
    prediction = result['prediction']
    if prediction is not None:
        runner._uniform_contract(prediction, None)
        diag = prediction['diagnostics']
        if not diag['timed_out']:
            beam = diag['ranked_beam']
            require(diag['mappings_possible'] == diag['mappings_ranked']
                    and len(beam) == diag['mappings_completed'] == diag['mappings_started'] == 32
                    and len({tuple(r['mapping_columns']) for r in beam}) == 32,
                    'Completed UA shortlist budget differs')
    return state


def shared_receipts(receipts, roster):
    anchors = {}
    for sid in roster:
        a, b = (receipts[arm][sid][1] for arm in ARMS)
        anchors[sid] = None
        if a is None or b is None:
            continue
        require(a['arrays'] == b['arrays'] and a['frontend_refit'] == b['frontend_refit']
                and a['tracking']['frames'] == b['tracking']['frames']
                and a['tracking']['windows'] == b['tracking']['windows'],
                f'Paired input or preprocessing differs: {sid}')
        anchors[sid] = value_sha({'arrays': a['arrays'], 'frames': a['tracking']['frames'],
                                 'windows': a['tracking']['windows'], 'frontend_refit': a['frontend_refit']})
        if a['tracking'] == b['tracking']:
            require(a['admission'] == b['admission'], f'Identical tracks changed admission: {sid}')
            if all(receipts[arm][sid][0]['status'] in ('candidate', 'refused', 'undetermined') for arm in ARMS):
                require(affine.old._winner(a['prediction']) == affine.old._winner(b['prediction']),
                        f'Unchanged tracks changed UA outcome: {sid}')
    return anchors


@contextmanager
def prediction_scope(run, data, public):
    with bind(runner, ID=ID, REG=REG, APP=APP, WORKER=WORKER, ARMS=ARMS), \
         bind(executor, _validate_result=validate_result), runner._prediction_scope(run, data, public):
        yield


def base_registration(kind, exp, scenes):
    with bind(runner, ID=ID):
        reg = runner._base_registration(kind, exp, scenes)
    return {**reg, 'ordered_tasks': layout(scenes), 'output_policy': 'candidate_only',
            'known_exclusion_families': KNOWN}


def lock_value(run, reg, order, anchors):
    lock = reusable._lock_value(run, reg, order, anchors)
    lock['shared_pretracking_sha256'] = lock.pop('shared_tracking_sha256')
    return {**lock, 'kind': ID+'_public_prediction_lock',
            'checkpoint_sha256': {f'{r["ordinal"]:03}.json': digest(run/'checkpoints'/f'{r["ordinal"]:03}.json')
                                  for r in order}}


def publish_predictions(run, reg, manifest, *, data, public):
    order = layout(reg['scenes'])
    if (run/LOCK).is_file():
        return verify_run(run, reg, manifest, data=data, public=public)
    with prediction_scope(run, data, public):
        if not run.exists():
            reusable._snapshot(run, reg, manifest)
        reusable._setup(run, reg, manifest)
        (run/'checkpoints').mkdir(exist_ok=True)

        def family(tasks):
            # _run_scene replays and commits each output before returning.
            # _recover_task immediately persists its elapsed times/checkpoint.
            for item in tasks:
                reusable._recover_task(run, reg, manifest, item)

        groups = [order[i:i+len(ARMS)] for i in range(0, len(order), len(ARMS))]
        runner._host_resources(PARALLEL)
        with ThreadPoolExecutor(max_workers=PARALLEL) as pool:
            list(pool.map(family, groups))
        receipts = reusable._read_receipts(run, reg, manifest, replay_public_worker=True)
        anchors = shared_receipts(receipts, reg['roster'])
        reusable.pilot._publish_order(run, order)
        publish(run/LOCK, lock_value(run, reg, order, anchors))
    return verify_run(run, reg, manifest, data=data, public=public)


def verify_run(run, reg, manifest, *, data, public):
    lock_sha = digest(run/LOCK)
    order = layout(reg['scenes'])
    require(load_order(run) == order
            and all({p.name for p in (run/arm).iterdir()} == set(reg['roster']) for arm in ARMS)
            and {p.name for p in (run/'checkpoints').iterdir()} == {f'{i:03}.json' for i in range(1, len(order)+1)},
            'Prediction roster or execution order is incomplete')
    with prediction_scope(run, data, public):
        reusable._setup(run, reg, manifest)
        require(generation.valid_screen(load(run/'launch.json')['screen']), 'Unexpected launch screen')
        # Bind hashes before replaying the worker receipts.
        lock = load(run/LOCK)
        require(lock == lock_value(run, reg, order, lock['shared_pretracking_sha256']),
                'Prediction artifacts changed after lock')
        receipts = reusable._read_receipts(run, reg, manifest, replay_public_worker=True)
        anchors = shared_receipts(receipts, reg['roster'])
        require(lock == lock_value(run, reg, order, anchors) and digest(run/LOCK) == lock_sha,
                'Prediction lock replay differs')
    return lock, receipts


def load_order(run):
    return [json.loads(line) for line in (run/ORDER).read_text().splitlines()]


def smoke_inputs(exp):
    oldreg = load(OLD_RUN/'registration.json')
    selected = [row for row in oldreg['scenes'] if row['opaque_id'] in SMOKE_SCENES]
    require({r['opaque_id'] for r in selected} == set(SMOKE_SCENES), 'Smoke input roster is missing')
    oldmanifest = load(generation.prior.RUN/'predictions/public_manifest.json')
    manifest = {**oldmanifest, 'roster': [r['opaque_id'] for r in selected],
                'scenes': {r['opaque_id']: oldmanifest['scenes'][r['opaque_id']] for r in selected},
                'files': {p: h for p, h in oldmanifest['files'].items() if p.split('/')[0] in SMOKE_SCENES}}
    check_hashes(OLD_PUBLIC, manifest['files'])
    return base_registration(ID+'_engineering_smoke', exp, selected), manifest


def check_preflight(exp):
    receipt = load(PRECHECK)
    require(receipt['experiment_contract_sha256'] == value_sha(exp)
            and receipt['known_exclusion_families'] == KNOWN
            and receipt['generation_probes'] == {k: v.decode('ascii') for k, v in generation.PROBE_OUTPUT.items()}
            and receipt['smoke_lock_sha256'] == digest(SMOKE/LOCK)
            and receipt['fresh_roster_drawn'] is False and receipt['truth_opened'] is False,
            'Engineering preflight does not match the frozen experiment')
    return receipt


def preflight(exp):
    if PRECHECK.is_file():
        return check_preflight(exp)
    require(not any(os.path.lexists(p) for p in (DATA, STAGE, PRESAMPLING, REG, PRED, SCORE)),
            'Preflight must precede sampling')
    host = runner._host_resources(PARALLEL)
    probes = generation.preflight(exp)
    reg, manifest = smoke_inputs(exp)
    lock, receipts = publish_predictions(SMOKE, reg, manifest, data=OLD_DATA, public=OLD_PUBLIC)
    oldlock = load(OLD_RUN/'predictions/predictions_frozen.json')
    states, times = {}, {}
    for arm in ARMS:
        for sid in reg['roster']:
            terminal, result = receipts[arm][sid]
            source = OLD_RUN/'predictions'/OLD_ARMS[arm]/sid
            require(digest(source/'payload/result.json') ==
                    oldlock['scene_artifacts'][OLD_ARMS[arm]][sid]['artifacts']['payload/result.json'],
                    f'Smoke source is not locked: {arm}/{sid}')
            original = load(source/'payload/result.json')
            require(result is not None and terminal['status'] == load(source/'terminal.json')['status']
                    and all(result[k] == original[k] for k in ('arrays', 'tracking', 'admission', 'frontend_refit'))
                    and affine.old._winner(result['prediction']) == affine.old._winner(original['prediction']),
                    f'Frozen public smoke does not reproduce: {arm}/{sid}')
            states[f'{arm}/{sid}'] = terminal['status']
            times[f'{arm}/{sid}'] = terminal['verified_commit_wall_s']
    require(states['UA/S3016'] == states['WA/S3016'] == 'candidate'
            and states['UA/S3748'] == 'refused' and states['WA/S3748'] == 'candidate'
            and states['UA/S7186'] == states['WA/S7186'] == 'refused'
            and all(0 < v < executor.WALL for v in times.values()), 'Public smoke path coverage is incomplete')
    publish(PRECHECK, {'status': 'PASS_FRESH_VALIDATION_ENGINEERING_PREFLIGHT',
            'experiment_contract_sha256': value_sha(exp), 'generation_probes': probes,
            'known_exclusion_families': KNOWN, 'smoke_lock_sha256': digest(SMOKE/LOCK),
            'worker_terminals': states, 'commit_wall_s': times, 'host': host,
            'fresh_roster_drawn': False, 'truth_opened': False})
    return check_preflight(exp)


def presampling_value(exp):
    check_preflight(exp)
    return {'batch_id': ID, 'namespace': NAMESPACE, 'execution_contract': exp,
            'engineering_preflight_sha256': digest(PRECHECK), 'known_exclusion_families': KNOWN,
            'planned_terminal_rows': len(SLOTS)*len(ARMS), 'role': 'prospective_synthetic_validation_only'}


def _verified_presampling(exp):
    _checked_experiment(exp)
    receipt = check_preflight(exp)
    require(load(PRESAMPLING) == presampling_value(exp), 'Presampling registration changed')
    pins = {p.name: digest(p) for p in (PRECHECK, PRESAMPLING)}
    return exp, pins, receipt


def _no_prediction_artifacts():
    require(not any(os.path.lexists(p) for p in (REG, PRED, SCORE)), 'Prediction/scoring exists before generation')


def register(exp):
    if not PRESAMPLING.exists():
        require(not any(os.path.lexists(p) for p in (DATA, STAGE, RUN/'generation_registration.json', REG, PRED, SCORE)),
                'Registration must precede sampling')
    publish(PRESAMPLING, presampling_value(exp))
    return {'status': 'PRESAMPLING_REGISTERED', 'presampling_sha256': digest(PRESAMPLING)}


def generate(exp, probe=False):
    _, pins, _ = _verified_presampling(exp)
    with bind(generation, RUNNER_MODULE=sys.modules[__name__]):
        if not probe:
            return generation.generate(exp, pins)
        require(not any(os.path.lexists(p) for p in (DATA, STAGE, RUN/'generation_registration.json', REG, PRED, SCORE)),
                'No-write probe requires an empty sampling namespace')
        before = generation.bridge.artifact_tree(RUN)

        class ReachedGenerator(Exception):
            pass

        def sentinel(*args, **kwargs):
            raise ReachedGenerator

        with bind(generation.gen, generate=sentinel):
            try:
                generation.generate(exp, pins)
            except ReachedGenerator:
                pass
            else:
                raise ValueError('Generation call did not reach its low-level implementation')
        require(generation.bridge.artifact_tree(RUN) == before
                and not DATA.exists() and not STAGE.exists(), 'No-write probe changed sampling artifacts')
        return {'status': 'PASS_GENERATION_ENTRY_NO_WRITE_PROBE'}


def registration(exp):
    _, pins, _ = _verified_presampling(exp)
    receipt = generation.verify_generation(exp, pins)
    scenes = load(DATA/'public_roster.json')
    require([(s['n'], s['index'], s['baseline_km']) for s in scenes] == list(SLOTS),
            'New cohort design differs from the registered strata')
    reg = base_registration(ID, exp, scenes)
    require(len(set(reg['roster'])) == len(SLOTS)
            and {p.name for p in PUBLIC.iterdir()} == set(reg['roster']), 'New public roster is incomplete')
    return {**reg, 'public_manifest_sha256': receipt['anonymous_manifest_sha256'],
            'generation_registration_sha256': receipt['registration_sha256'],
            'generation_receipt_sha256': digest(RUN/'generation_receipt.json'),
            'generation_qa_sha256': receipt['generation_qa_sha256'],
            'presampling_sha256': digest(PRESAMPLING)}


def fresh_manifest(reg):
    with prediction_scope(PRED, DATA, PUBLIC):
        return executor._manifest(reg)


def predict(exp):
    require(not SCORE.exists(), 'Scoring cannot precede new prediction execution')
    reg = registration(exp)
    publish(REG, reg)
    lock, receipts = publish_predictions(PRED, reg, fresh_manifest(reg), data=DATA, public=PUBLIC)
    return prediction_receipt(reg, lock, receipts)


def prediction_receipt(reg, lock, receipts):
    return {'status': 'FRESH_VALIDATION_PREDICTIONS_VERIFIED', 'batch_id': ID,
            'families': len(reg['roster']), 'tasks': lock['terminal_rows'],
            'prediction_registration_sha256': digest(REG), 'prediction_lock_sha256': digest(PRED/LOCK),
            'terminal_counts': {a: dict(Counter(t['status'] for t, _ in receipts[a].values())) for a in ARMS},
            'truth_opened': False}


def locked(exp):
    reg = registration(exp)
    require(load(REG) == reg, 'Prediction registration changed')
    lock, receipts = verify_run(PRED, reg, fresh_manifest(reg), data=DATA, public=PUBLIC)
    require(lock['terminal_rows'] == len(SLOTS)*len(ARMS) and lock['truth_opened'] is False,
            'Expected a complete new public prediction lock')
    return reg, lock, receipts, prediction_receipt(reg, lock, receipts)


def truth_manifest(reg):
    qa_path = DATA/'private/generation_qa.json'
    require(digest(qa_path) == reg['generation_qa_sha256'], 'New generation QA metadata changed')
    qa = load(qa_path)
    truth_root = DATA/'payload/private_truth'
    require(qa['registration_sha256'] == reg['generation_registration_sha256']
            and not truth_root.is_symlink() and {p.name for p in truth_root.iterdir()} == set(reg['roster']),
            'QA or truth directory is not bound to the registered new cohort')
    for sid in reg['roster']:
        scene = truth_root/sid
        require(not scene.is_symlink() and {p.name for p in scene.iterdir()} == {'A_truth.npz', 'B_truth.npz'}
                and all(p.is_file() and not p.is_symlink() for p in scene.iterdir()),
                f'New truth file inventory differs: {sid}')
    files = {k: v for k, v in qa['payload_files'].items() if k.startswith('private_truth/')}
    require(set(files) == {f'private_truth/{sid}/{side}_truth.npz' for sid in reg['roster'] for side in ('A', 'B')},
            'New truth manifest roster differs')
    return files


def authorize(exp):
    # A separate process reproduces the public lock before label access.
    proc = subprocess.run([generation.PY, '-B', str(ROOT/ENTRY), 'verify'], cwd=ROOT,
                          stdin=subprocess.DEVNULL, capture_output=True, check=True)
    independent = json.loads(proc.stdout)
    reg, _, _, verification = locked(exp)
    require(independent == verification, 'Independent public-lock replay differs')
    auth = {'kind': ID+'_locked_scoring_authorization', 'batch_id': ID,
            'prediction_lock_sha256': digest(PRED/LOCK), 'prediction_registration_sha256': digest(REG),
            'experiment_contract_sha256': value_sha(exp), 'roster': reg['roster'],
            'truth_files_sha256': truth_manifest(reg), 'scope': 'this_new_synthetic_batch_only',
            'formal_truth_permitted': False, 'release_authorized': False}
    publish(SCORE/'prediction_verification.json', verification)
    publish(SCORE/'score_authorization.json', auth)
    return {'status': 'NEW_BATCH_LOCKED_SCORING_AUTHORIZED', 'tasks': verification['tasks'],
            'authorization_sha256': digest(SCORE/'score_authorization.json')}


def reduce_rows(rows, gate):
    table = {a: metrics._summary(rows[a]) for a in ARMS}
    indexed = {a: {r['opaque_id']: r for r in rows[a]} for a in ARMS}
    require(list(indexed['UA']) == list(indexed['WA']), 'Paired scoring rosters differ')
    roster = list(indexed['UA'])
    gained = [s for s in roster if indexed['WA'][s]['score']['scene_exact'] and not indexed['UA'][s]['score']['scene_exact']]
    lost = [s for s in roster if indexed['UA'][s]['score']['scene_exact'] and not indexed['WA'][s]['score']['scene_exact']]
    delta = {k: table['WA']['edges'][k] - table['UA']['edges'][k] for k in ('TP', 'FP', 'FN')}
    failure_states = ('solver_timeout', 'wall_timeout', 'worker_error')
    failures = [s for s in roster if indexed['WA'][s]['terminal'] in failure_states
                and indexed['UA'][s]['terminal'] not in failure_states]
    missing_timing = {a: [r['opaque_id'] for r in rows[a] if not isinstance(r['commit_wall_s'], (int, float))
                         or not math.isfinite(r['commit_wall_s']) or not 0 < r['commit_wall_s'] < gate['commit_wall_limit_s']]
                      for a in ARMS}
    for a in ARMS:
        times = [r['commit_wall_s'] for r in rows[a] if r['commit_wall_s'] is not None]
        rss = [r['worker_peak_rss_kib'] for r in rows[a] if r['worker_peak_rss_kib'] is not None]
        table[a]['resources'] = {'commit_wall_s': {'count': len(times), 'median': float(np.median(times)) if times else None,
                                                 'max': max(times) if times else None},
                                 'peak_rss_kib': max(rss) if rss else None}
    stop = []
    if len(gained)-len(lost) < gate['minimum_net_exact_gain']: stop.append('insufficient_exact_scene_gain')
    if len(lost) > gate['maximum_exact_losses']: stop.append('previously_exact_scene_lost')
    if delta['TP'] < gate['minimum_net_tp_gain']: stop.append('insufficient_net_tp_gain')
    if delta['FP'] > gate['maximum_fp_increase']: stop.append('false_positive_increase')
    if len(failures) > gate['maximum_new_failures']: stop.append('new_runtime_or_numeric_failure')
    if any(missing_timing.values()): stop.append('incomplete_or_out_of_budget_timing')
    discordant = len(gained)+len(lost)
    return table, {'gained': gained, 'lost': lost, 'net_exact_gain': len(gained)-len(lost),
                   'edges_delta_WA_minus_UA': delta, 'new_failures': failures,
                   'timing_exceptions': missing_timing,
                   'discordant_pairs': discordant,
                   'paired_exact_two_sided_p': float(binomtest(len(gained), discordant).pvalue) if discordant else None,
                   'newly_admitted': [s for s in roster if indexed['WA'][s]['admitted'] and not indexed['UA'][s]['admitted']],
                   'newly_refused': [s for s in roster if indexed['UA'][s]['admitted'] and not indexed['WA'][s]['admitted']],
                   'stop_reasons': stop, 'decision': 'PASS_FIXED_PARAMETER_SYNTHETIC_VALIDATION' if not stop
                   else 'NO_PROMOTION_FROM_THIS_VALIDATION', 'formal_baseline_changed': False}


def evaluate(exp, phase):
    reg, lock, receipts, verification = locked(exp)
    auth_path = SCORE/'score_authorization.json'
    auth, auth_sha = load(auth_path), digest(auth_path)
    require(load(SCORE/'prediction_verification.json') == verification
            and auth['prediction_lock_sha256'] == digest(PRED/LOCK)
            and auth['prediction_registration_sha256'] == digest(REG)
            and auth['experiment_contract_sha256'] == value_sha(exp)
            and auth['truth_files_sha256'] == truth_manifest(reg), 'Scoring authorization changed')
    contacts = SCORE/f'label_access_{phase}'
    rows = {a: [] for a in ARMS}
    with bind(metrics.runner, DATA=DATA):
        for ordinal, scene in enumerate(reg['scenes'], 1):
            sid = scene['opaque_id']
            require(digest(PRED/LOCK) == auth['prediction_lock_sha256'] and digest(auth_path) == auth_sha,
                    'Lock changed before truth archive access')
            publish(contacts/f'{ordinal:03}.json', {'phase': phase, 'ordinal': ordinal, 'opaque_id': sid,
                    'prediction_lock_sha256': auth['prediction_lock_sha256'], 'authorization_sha256': auth_sha,
                    'event': 'before_new_batch_truth_archive_access',
                    'truth_files_sha256': {s: auth['truth_files_sha256'][f'private_truth/{sid}/{s}_truth.npz'] for s in ('A', 'B')}})
            seq = read_public_sequence(PUBLIC, sid)
            truth = metrics._read_truth(sid, scene['n'], seq, auth['truth_files_sha256'])
            for arm in ARMS:
                terminal, result = receipts[arm][sid]
                score = metrics.score_terminal(terminal, result, truth, metrics.contract.PRIMARY_EXPOSURES)
                rows[arm].append({**scene, 'terminal': terminal['status'], 'score': score,
                    'admitted': bool(result and result['admission']['admitted']),
                    'commit_wall_s': terminal['verified_commit_wall_s'],
                    'process_wall_s': terminal['process_wall_s'],
                    'worker_peak_rss_kib': result['resources']['worker_peak_rss_kib'] if result else None})
    require(digest(PRED/LOCK) == auth['prediction_lock_sha256'] and digest(auth_path) == auth_sha,
            'Lock changed during scoring')
    table, pair = reduce_rows(rows, exp['scoring'])
    return {'kind': ID+'_locked_evaluation', 'batch_id': ID,
            'prediction_lock_sha256': auth['prediction_lock_sha256'], 'authorization_sha256': auth_sha,
            'experiment_contract_sha256': value_sha(exp), 'roster': reg['roster'],
            'scope': 'prospective_same_generator_synthetic_validation',
            'independent_of_the_previous_32_development_families': True,
            'full_source_catalog_coverage': False, 'unknown_history_excluded': False,
            'output_policy': 'candidate_only', 'formal_results_modified': False,
            'arms': table, 'paired': pair, 'rows': rows}


def contact_hashes(phase, roster):
    root = SCORE/f'label_access_{phase}'
    require({p.name for p in root.iterdir()} == {f'{i:03}.json' for i in range(1, len(roster)+1)},
            'Label-access receipt roster differs')
    return {p.name: digest(p) for p in sorted(root.iterdir())}


def score(exp, phase):
    path, seal = SCORE/'initial_evaluation.json', SCORE/'evaluation_lock.json'
    if phase == 'replay':
        locked_eval = load(seal)
        require(locked_eval['evaluation_sha256'] == digest(path)
                and locked_eval['prediction_lock_sha256'] == digest(PRED/LOCK), 'Initial evaluation seal changed')
    report = evaluate(exp, phase)
    seal_value = {'evaluation_sha256': digest(path) if phase == 'replay' else value_sha(report),
                  'prediction_lock_sha256': digest(PRED/LOCK),
                  'authorization_sha256': digest(SCORE/'score_authorization.json'),
                  'initial_contacts': contact_hashes('initial', report['roster'])}
    if phase == 'initial':
        publish(path, report)
        # SAVE uses the project's canonical JSON format, as does value_sha.
        require(digest(path) == seal_value['evaluation_sha256'], 'Evaluation serialization differs')
        publish(seal, seal_value)
        return {'status': 'NEW_SYNTHETIC_VALIDATION_SCORED', 'evaluation_sha256': digest(path)}
    require(load(path) == report and load(seal) == seal_value, 'Independent scoring replay differs')
    replay = {'replayed_equal': True, 'evaluation_sha256': digest(path),
              'prediction_lock_sha256': digest(PRED/LOCK), 'tasks_verified': len(ARMS)*len(report['roster']),
              'replay_contacts': contact_hashes('replay', report['roster'])}
    publish(SCORE/'evaluation_replay.json', replay)
    publish(SCORE/'summary.json', {k: v for k, v in report.items() if k != 'rows'})
    return {**replay, 'decision': report['paired']['decision'], 'summary_sha256': digest(SCORE/'summary.json')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('contract', 'preflight', 'register', 'generate-probe', 'generate',
                                        'predict', 'verify', 'authorize', 'score', 'replay'))
    step = parser.parse_args().step
    generation.require_host(writer=step not in ('contract', 'verify'))
    exp = execution_contract()
    if step == 'contract':
        result = {'experiment_contract_sha256': value_sha(exp), 'families': len(SLOTS), 'known': KNOWN}
    elif step == 'verify':
        result = locked(exp)[3]
    else:
        with batch_guard():
            if step == 'preflight': result = preflight(exp)
            elif step == 'register': result = register(exp)
            elif step in ('generate-probe', 'generate'): result = generate(exp, step == 'generate-probe')
            elif step == 'predict': result = predict(exp)
            elif step == 'authorize': result = authorize(exp)
            else: result = score(exp, 'initial' if step == 'score' else 'replay')
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    main()
