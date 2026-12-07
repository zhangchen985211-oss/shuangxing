"""U/UF trial using the isolated, resumable development executor and scorer."""

import argparse
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import sys

from dualstar.io.v4_candidate import canonical_json
from hashlib import sha256
import run_v4_static_pose_append_20261126 as runner
import v4_static_pose_append_scoring_20261126 as old_scoring
import v4_fullwindow_refit_generation_20261126 as gen
import v4_fullwindow_refit_scoring_20261126 as scoring
import v4_fullwindow_refit_worker_20261126 as worker
from audit_v4_cu_f0_doublefit_full_tracking_20261124 import _check_frame
from v4_candidate_artifacts import check_hashes, digest, load, require
from v4_f0_track_worker import track_windows


ROOT, ID, RUN, DATA, PUBLIC = gen.ROOT, gen.ID, gen.RUN, gen.DATA, gen.PUBLIC
PRE_SCREEN = 'shuangxing_v4_fullwindow_refit_preflight_20261126'
ARMS, SLOTS = worker.ARMS, gen.SLOTS
LOCK_KIND = 'fresh_dev_fullwindow_U_UF_predictions_v1'
PRED, REG, PRECHECK, SMOKE = (RUN / p for p in ('predictions', 'prediction_registration.json',
                                               'engineering_preflight.json', 'engineering_smoke_retry1'))
PRESAMPLING = ROOT / 'reports' / f'{ID}_registration.json'
WORKER = 'scripts/v4_fullwindow_refit_worker_20261126.py'
LAUNCHER = 'scripts/run_v4_fullwindow_refit_screen_20261126.sh'
TEST = 'dualstar_assoc/tests/test_v4_fullwindow_refit_20261126.py'
FROZEN_FIT = {
    'scripts/v4_cu_f0_doublefit_full_tracking_worker_20261124.py': '2c8a34394ccd957f148d4a6bb2d12b1425a7d12b40472a52437a6143c019f8c9',
    'scripts/v4_cu_f0_doublefit_localization_20261124.py': 'fd83943f73eaab7993fe95dd6a2d3861e7d390c02393200f9d87b9193e97210d',
    'scripts/v4_cu_f0_doublefit_worker_20261124.py': 'f7fde450d96447a3c6ab3e52c8c324cab66d7b6d1cbf10dd9bbe6962672d723a',
    f'scripts/{worker.TOY_FILENAME}': worker.FIT_SHA,
    'scripts/v4_cl_uniform_refit_worker.py': 'e878c04d854a4638c4dd7c680490fe0ffe527955e4db81468ccdf4618067351a',
    'scripts/audit_v4_cu_f0_doublefit_full_tracking_20261124.py': 'e733a752a186773c954e037865f7a9c3421fde40e87d3c847bca82fd39e6b817',
}
APP = (*runner.pilot.APP, WORKER, *(p for p in FROZEN_FIT if p not in runner.pilot.APP and not p.startswith('scripts/audit_')))
SMOKE_SOURCE = runner.pilot.source_runner
SMOKE_RUN = ROOT / 'runs/20261124_v4_cl_uniform_refit_pilot_v1'
SMOKE_FILES = {'public_manifest.json': 'd7646571ca6d52b2f5f5744a5f2de11255ddb3d3b2f8ddb776204b74cba157c9',
               'predictions_frozen.json': 'a016520bc107012ee95062a74be214f22e63b7946df890b40de50bbd703fb184'}
SMOKE_CASES = ('S3163', 'S1219', 'S4748')   # original candidate, refusal, and public split/admission mechanism
SAVE, executor, pilot, bind = runner.SAVE, runner.executor, runner.pilot, gen.gen._bind
_validate = executor._validate_result


def execution_contract():
    path = gen.prior.RUN / 'generation_registration.json'
    require(digest(path) == gen.M_PINS['generation_registration.json'], 'Frozen M parent differs')
    parent = load(path)['experiment_contract']
    check_hashes(ROOT, {**parent['source_sha256'], **FROZEN_FIT})
    sources = {p: digest(ROOT / p) for p in dict.fromkeys((*parent['source_sha256'], *FROZEN_FIT, *APP,
                Path(__file__).relative_to(ROOT).as_posix(), gen.APP, gen.PROTOCOL, LAUNCHER, TEST,
                'scripts/v4_fullwindow_refit_scoring_20261126.py',
                'dualstar_assoc/tests/test_v4_cu_f0_doublefit_full_tracking.py'))}
    jobs = {a: worker.job_config(a) for a in ARMS}
    require(jobs['U'] == parent['jobs']['U'] and
            {k: ('U' if k == 'arm' else v) for k, v in jobs['UF'].items() if k != 'frontend_doublefit'} == jobs['U'],
            'Only the full-window front end may change')
    resources = {'wall_s': executor.WALL, 'outer_s': executor.OUTER, 'memory_bytes': executor.MEMORY,
                 'file_bytes': executor.FILE_BYTES, 'threads': 1}
    runtime = executor._runtime()
    require(resources == parent['resources'] and runtime == parent['runtime'], 'Original resources or runtime changed')
    gate = {k: v for k, v in parent['scoring'].items() if k not in (
            'context_contrasts', 'new_append_fallback_counts_as_failure', 'same_tracking_and_admission_required')}
    return {'batch_id': ID, 'families': len(SLOTS), 'protocol_sha256': sources[gen.PROTOCOL],
            'source_sha256': sources, 'generation_contract': gen.contract(), 'prior_m_sha256': gen.M_PINS,
            'resources': resources, 'runtime': runtime, 'max_parallel_families': runner.MAX_PARALLEL,
            'jobs': jobs, 'arms': {a: jobs[a]['solver'] for a in ARMS},
            'engineering_smoke': {'roster': list(SMOKE_CASES), 'public_sha256': SMOKE_FILES},
            'scoring': {**gate, 'primary_contrast': list(ARMS), 'commit_wall_limit_s': executor.WALL,
                        'same_prefit_peaks_required': True}}


def layout(scenes):
    order = ((r['opaque_id'], a) for r in scenes for a in (ARMS if r['index'] % 2 == 0 else ARMS[::-1]))
    return [{'ordinal': i, 'opaque_id': sid, 'arm': a} for i, (sid, a) in enumerate(order, 1)]


def validate_result(run, sid, result, scene, reg, arm):
    clean = {k: v for k, v in result.items() if k != 'frontend_refit'}
    state = _validate(run, sid, clean, scene, reg, arm)
    track, fit = result['tracking'], result['frontend_refit']
    phase, cfg = result['phase_s'], reg['jobs'][arm]
    require(track_windows(track['frames'], track['windows'], cfg) == track['variants'], 'Tracker replay differs')
    if arm == 'U':
        require(fit is None and phase['doublefit'] == 0, 'Control unexpectedly changed front end')
    else:
        require(0 < phase['doublefit'] <= phase['frontend_admission'], 'Invalid double-fit timing')
        for before, after, receipt in zip(fit['baseline_frames'], track['frames'], fit['frames'], strict=True):
            _check_frame(before, after, receipt)
            require(receipt['baseline_peaks_sha256'] == worker.digest_json(before['peaks']), 'Prefit peaks changed')
    pred = result['prediction']
    if pred is not None:
        runner._uniform_contract(pred, None)
    return state


def _winner(pred):
    if pred is None:
        return None
    return {k: pred[k] for k in ('input_hash', 'state', 'predicted_mapping', 'pose', 'J', 'q', 'reason_codes')}


def paired_receipts(receipts, roster):
    anchors = {}
    for sid in roster:
        u, uf = (receipts[a][sid][1] for a in ARMS)
        anchors[sid] = None
        if u is None or uf is None:
            continue
        fit = uf['frontend_refit']
        require(u['arrays'] == uf['arrays'] and u['tracking']['frames'] == fit['baseline_frames'],
                f'Prefit observations differ in {sid}')
        # This lock field binds the shared *original* tracking anchor. The
        # UF tracker/admission after changing its observations need not match.
        anchors[sid] = sha256(canonical_json(u['tracking'])).hexdigest()
        if not scoring.split_counts(uf)[1]:
            require(u['tracking'] == uf['tracking'] and u['admission'] == uf['admission'],
                    f'No-split tracking/admission changed in {sid}')
            if all(receipts[a][sid][0]['status'] in ('candidate', 'refused', 'undetermined') for a in ARMS):
                require(_winner(u['prediction']) == _winner(uf['prediction']), f'No-split U outcome changed in {sid}')
    return anchors


def preflight_receipt(exp):
    r = load(PRECHECK)
    require(r['contract_sha256'] == pilot.digest_value(exp) and r['truth_opened'] is False
            and r['fresh_roster_drawn'] is False and r['known_exclusion_families'] == gen.KNOWN
            and r['smoke_lock_sha256'] == digest(SMOKE / runner.old.LOCK)
            and all(0 < t < executor.WALL for t in r['commit_wall_s'].values())
            and len(r['commit_wall_s']) == len(SMOKE_CASES)*len(ARMS)
            and any(n['accepted'] for n in r['split_counts'].values()), 'Incomplete full-window engineering gate')
    return {'summary_sha256': digest(PRECHECK), 'contract_sha256': r['contract_sha256']}


def preflight(exp):
    if PRECHECK.exists():
        return preflight_receipt(exp)
    require(not any(os.path.lexists(p) for p in (DATA, gen.STAGE, PRESAMPLING)), 'Preflight must precede sampling')
    host = runner._host_resources(runner.MAX_PARALLEL)
    gen.preflight()
    check_hashes(SMOKE_RUN, SMOKE_FILES)
    old = load(SMOKE_RUN / 'public_manifest.json')
    frozen = load(SMOKE_RUN / runner.old.LOCK)
    manifest = {'roster': list(SMOKE_CASES), 'scenes': {s: old['scenes'][s] for s in SMOKE_CASES},
                'files': {p: h for p, h in old['files'].items() if p.split('/')[0] in SMOKE_CASES}}
    scenes = [{'opaque_id': sid, 'index': i, **{k: manifest['scenes'][sid][k] for k in ('n', 'baseline_km')}}
              for i, sid in enumerate(SMOKE_CASES)]
    reg = runner._base_registration('fullwindow_engineering_smoke_v1', exp, scenes)
    receipt, paired = runner._publish_predictions(SMOKE, reg, manifest, data=SMOKE_SOURCE.DATA,
                                                   public=SMOKE_SOURCE.PUBLIC, parallel=1)
    good = ('candidate', 'refused', 'undetermined')
    states = {f'{a}/{s}': term['status'] for a, rows in receipt.items() for s, (term, _) in rows.items()}
    require(all(paired.values()) and all(v in good for v in states.values()) and states['U/S3163'] == 'candidate'
            and states['U/S1219'] == 'refused', 'Public smoke did not complete both control paths')
    split = {}
    for sid in SMOKE_CASES:
        source = SMOKE_RUN / 'U' / sid
        check_hashes(source, {'payload/result.json': frozen['scene_artifacts']['U'][sid]['payload/result.json']})
        old_u, u = load(source / 'payload/result.json'), receipt['U'][sid][1]
        require(all(u[k] == old_u[k] for k in ('arrays', 'tracking', 'admission'))
                and _winner(u['prediction']) == _winner(old_u['prediction']), f'Frozen U smoke baseline differs: {sid}')
        attempts, accepted = scoring.split_counts(receipt['UF'][sid][1])
        split[sid] = {'attempts': attempts, 'accepted': accepted}
    require(split['S4748']['accepted'] > 0 and states['UF/S4748'] == 'candidate'
            and any(n['accepted'] == 0 for n in split.values()), 'Smoke lacks a positive split and a zero-split control')
    times = {f'{a}/{s}': term['verified_commit_wall_s'] for a, rows in receipt.items() for s, (term, _) in rows.items()}
    SAVE(PRECHECK, {'contract_sha256': pilot.digest_value(exp), 'truth_opened': False, 'fresh_roster_drawn': False,
                    'known_exclusion_families': gen.KNOWN, 'host': host, 'worker_terminals': states,
                    'split_counts': split, 'commit_wall_s': times, 'max_commit_wall_s': max(times.values()),
                    'smoke_lock_sha256': digest(SMOKE / runner.old.LOCK), 'screen': os.environ['STY']})
    print('FULLWINDOW_ENGINEERING_PREFLIGHT_PASSED', digest(PRECHECK), flush=True)
    return preflight_receipt(exp)


@contextmanager
def trial():
    # All bindings are local to this workflow. No frozen source is edited.
    with bind(runner, generation=gen, ID=ID, RUN=RUN, DATA=DATA, PUBLIC=PUBLIC, SCREEN=gen.SCREEN,
              SLOTS=SLOTS, KNOWN=gen.KNOWN, ARMS=ARMS, APP=APP, WORKER=WORKER, PRED=PRED, REG=REG,
              PRESAMPLING=PRESAMPLING, PRECHECK=PRECHECK, LOCK_KIND=LOCK_KIND, layout=layout,
              shared_receipts=paired_receipts, _preflight_evidence=preflight_receipt), \
         bind(executor, _validate_result=validate_result), \
         bind(old_scoring, scored_row=scoring.scored_row, reduce_scores=scoring.reduce_scores):
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('contract', 'preflight', 'register', 'predict', 'verify-predictions', 'score', 'verify'))
    step = parser.parse_args().step
    require(sys.executable == gen.PY and (step in ('contract', 'register', 'verify-predictions') or
            os.environ.get('STY', '').partition('.')[2] == (PRE_SCREEN if step == 'preflight' else gen.SCREEN)),
            'Use the registered screen and shuangxing environment')
    exp = execution_contract()
    with trial():
        if step == 'contract':
            print('FULLWINDOW_CONTRACT', pilot.digest_value(exp), flush=True)
        elif step == 'verify-predictions':
            runner.verify_predictions(exp)
        else:
            RUN.mkdir(mode=0o700, exist_ok=True)
            with (RUN / 'execution.lock').open('a') as guard:
                fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if step == 'preflight':
                    preflight(exp)
                elif step == 'register':
                    require(PRESAMPLING.exists() or not any(os.path.lexists(p) for p in
                            (DATA, gen.STAGE, RUN / 'generation_registration.json')), 'Register before sampling')
                    SAVE(PRESAMPLING, runner._presampling(exp))
                    print('FULLWINDOW_PRESAMPLING_REGISTERED', digest(PRESAMPLING), flush=True)
                elif step == 'predict':
                    runner.predict(exp)
                else:
                    runner.score(exp, 'initial' if step == 'score' else 'replay')


if __name__ == '__main__':
    os.umask(0o077)
    main()
