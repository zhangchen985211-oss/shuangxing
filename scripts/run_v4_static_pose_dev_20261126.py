"""Run, checkpoint and lock the pre-registered 16-family v4 C/S development pair."""

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys

from dualstar.evaluation.v4_candidate_metrics import evaluation_configuration
import run_v4_fresh_dev_cu_20261124 as reusable
from v4_candidate_artifacts import digest, load, require
from v4_fresh_dev_arm_scoring import PRIMARY_EXPOSURES
import v4_pose_static_dev_worker_20261126 as worker
import v4_static_pose_dev_generation_20261126 as gen


ROOT, DATA, PUBLIC = gen.ROOT, gen.DATA, gen.PUBLIC
ID, SCREEN = gen.ID, gen.SCREEN
RUN, SMOKE = gen.RUN / 'predictions', gen.RUN / 'engineering_smoke'
REG = gen.RUN / 'prediction_registration.json'
LOCK, ORDER = reusable.LOCK, reusable.ORDER
ARMS = ('C', 'S')
N = len(gen.SLOTS)
PRECHECK = gen.RUN / 'engineering_preflight.json'
BASE = ROOT / 'reports/20261124_v4_fresh_dev_cu_arms_v1_registration.json'
BASE_SHA = 'de88f9a642030d8e7ed77e1c969ee6b2e841b192ba11bd6de33ce69534ffe570'
SMOKE_MANIFEST = ROOT / 'runs/20261124_v4_fresh_dev_cu_smoke_v1/public_manifest.json'
SMOKE_MANIFEST_SHA = '47fbec03f996a73d9103c8790b6508f977e5ee5f250e8c7397d2ea5f3335e977'
SMOKE_EXPECT = {'S3163': 'candidate', 'S1219': 'refused'}
ARTIFICIAL = ROOT / 'runs/20261126_v4_pose_assignment_static_artificial_v1/analysis_corrected_v2.json'
ARTIFICIAL_SHA = 'f10463708eb7f975c990134dbdd5efa887d786c7d267edd8d89fb111592b6526'
WORKER = 'scripts/v4_pose_static_dev_worker_20261126.py'
APP = (*reusable.executor.APP, WORKER, *(f'dualstar_assoc/dualstar/{p}' for p in (
    'baselines/g0_v4_static_pose_dev.py', 'baselines/g0_v4_pose_assignment_iterative.py',
    'baselines/g0_v4_pose_assignment.py', 'search/__init__.py', 'search/assignment.py',
    'search/b0.py', 'search/b1.py', 'search/pose_charts.py', 'search/coverage.py',
    'search/candidates.py', 'config.py', 'runner.py', 'utils.py')))
SOURCES = (*APP, gen.APP, gen.PROTOCOL,
           'scripts/run_v4_static_pose_dev_20261126.py', 'scripts/score_v4_static_pose_dev_20261126.py',
           'scripts/run_v4_static_pose_dev_screen_20261126.sh',
           'scripts/run_v4_fresh_dev_cu_20261124.py', 'scripts/run_v4_cl_uniform_refit_20261124.py',
           'scripts/run_v4_1_dev_preflight.py', 'scripts/run_v4_fresh_dev_arms_20261123.py',
           'scripts/run_v4_fresh_dev_arms_scoring_20261123.py', 'scripts/v4_fresh_dev_arm_scoring.py',
           'scripts/audit_v4_fresh_dev_arms_20261123.py', 'scripts/v4_1_dev_evaluate.py', 'scripts/v4_1_g1_entry_qa.py',
           'dualstar_assoc/dualstar/evaluation/v4_candidate_metrics.py',
           'dualstar_assoc/tests/test_v4_static_pose_dev.py', 'dualstar_assoc/tests/test_v4_static_pose_dev_trial.py')
save = reusable.save


def execution_contract():
    require(digest(BASE) == BASE_SHA and digest(ARTIFICIAL) == ARTIFICIAL_SHA
            and load(ARTIFICIAL)['status'] == 'PASS_STATIC_POSE_ARTIFICIAL', 'Predecessor or mechanism gate changed')
    base = load(BASE)
    source = {p: digest(ROOT / p) for p in SOURCES}
    require(all(source[p] == base['source_sha256'][p] for p in reusable.executor.APP), 'Frozen C worker source changed')
    jobs = {arm: worker.job_config(arm) for arm in ARMS}
    runtime = reusable.executor._runtime()
    resources = {'wall_s': reusable.executor.WALL, 'outer_s': reusable.executor.OUTER,
                 'memory_bytes': reusable.executor.MEMORY, 'file_bytes': reusable.executor.FILE_BYTES, 'threads': 1}
    require(jobs['C'] == base['jobs']['C'] and runtime == base['runtime']
            and all(base.get(k) == v for k, v in resources.items() if k != 'threads')
            and {**jobs['S'], 'arm': 'C', 'solver': jobs['C']['solver']} == jobs['C'],
            'C/S changed front end, C configuration, or shared resources')
    require(all(jobs['S']['solver'][k] == v for k, v in jobs['C']['solver'].items() if k != 'method')
            and [jobs['S']['solver'][k] for k in ('proposal_mappings', 'pose_branches', 'protected_prefix', 'width')]
            == [64, 256, 28, 32], 'Only changing the C shortlist is permitted')
    return {'batch_id': ID, 'protocol_sha256': source[gen.PROTOCOL], 'source_sha256': source,
            'baseline_registration_sha256': BASE_SHA, 'artificial_gate_sha256': ARTIFICIAL_SHA,
            'generation_contract': gen.contract(), 'families': N, 'runtime': runtime, 'resources': resources,
            'jobs': jobs, 'arms': {a: jobs[a]['solver'] for a in ARMS},
            'scoring': {'protocol': evaluation_configuration(), 'selected_exposures': list(PRIMARY_EXPOSURES),
                        'denominator': 'all_16_registered_families', 'noncandidate_edges': 0,
                        'minimum_exact_scene_gain': 1, 'maximum_scene_losses': 0, 'maximum_fp_increase': 0,
                        'maximum_new_runtime_or_numeric_failures': 0, 'same_tracking_and_admission_required': True,
                        'conditional_table': 'complete_shared_visible_truth_bijection',
                        'scope': 'paired_synthetic_development_descriptive_only',
                        'truth_access': 'only_this_batch_after_complete_public_prediction_lock'}}


def _registration_base(kind, contract, scenes):
    return {'kind': kind, 'batch_id': ID, 'role': 'fresh_dev_only', 'scenes': scenes,
            'roster': [row['opaque_id'] for row in scenes], 'jobs': contract['jobs'], 'arms': contract['arms'],
            'scoring': contract['scoring'], 'runtime': contract['runtime'], 'source_sha256': contract['source_sha256'],
            'experiment_contract_sha256': reusable.pilot.digest_value(contract),
            'may_open_truth': False, 'may_score': False, 'release_authorized': False,
            **contract['resources']}


def layout(registration):
    ordered = [(row['opaque_id'], arm) for row in registration['scenes']
               for arm in (ARMS if row['index'] % 2 == 0 else ARMS[::-1])]
    return [{'ordinal': i, 'opaque_id': sid, 'arm': arm} for i, (sid, arm) in enumerate(ordered, 1)]


def _scope(run, data, public):
    return gen._bind(reusable, ID=ID, REG=REG, APP=APP, ARMS=ARMS, RUN=run)


def _public(run, data, public):
    return gen._bind(reusable.executor, RUN=run, APP=APP, WORKER=WORKER, DATA=data, PUBLIC=public)


def _columns(rows):
    return [tuple(row['mapping_columns']) for row in rows]


def _shortlist_receipt(c, s):
    """Public-only check: protected prefix, actual replacement count and common fits."""
    if c is None or s is None:
        return
    require(c['input_hash'] == s['input_hash'], 'C/S solver input changed')
    dc, ds = c['diagnostics'], s['diagnostics']
    if dc['timed_out'] or ds['timed_out']:
        return
    cb, sb = _columns(dc['ranked_beam']), _columns(ds['ranked_beam'])
    p = ds['static_pose']
    k = p['slots_replaced']
    added = sb[28:28+k]
    require(len(cb) == len(sb) == len(set(cb)) == len(set(sb)) == 32
            and cb == list(map(tuple, p['original_beam'])) and cb[:28] == sb[:28]
            and type(k) is int and 0 <= k <= 4 and not set(cb) & set(added)
            and sb[28+k:] == cb[28:32-k] and ds['mappings_completed'] == dc['mappings_completed'] == 32
            and p['pose_branches'] == 256 and p['mappings_expanded'] == 64
            and 0 <= p['feasible_poses'] <= 256, 'Frozen S shortlist contract differs')
    for field in ('ranked_beam', 'mapping_seeds', 'candidates'):
        left, right = ({tuple(row['mapping_columns']): row for row in d[field]} for d in (dc, ds))
        shared = set(cb) & set(sb)
        require({m: left.get(m) for m in shared} == {m: right.get(m) for m in shared},
                f'C/S shared mapping {field} differed outside the shortlist')


def _shared_receipts(receipts, roster):
    shared = {}
    for sid in roster:
        (_, c), (_, s) = (receipts[arm][sid] for arm in ARMS)
        if c is None or s is None:
            shared[sid] = None  # no evidence of identical tracking for this pair; fails the final gate
            continue
        require(c['tracking'] == s['tracking'] and c['admission'] == s['admission'],
                f'C/S public tracking or admission differs: {sid}')
        _shortlist_receipt(c['prediction'], s['prediction'])
        shared[sid] = reusable.pilot.digest_value(c['tracking'])
    return shared


def _execute(run, registration, manifest, *, data, public, replay):
    order = layout(registration)
    with _scope(run, data, public), _public(run, data, public):
        if not run.is_dir():
            reusable._snapshot(run, registration, manifest)
        reusable._setup(run, registration, manifest)
        (run / 'checkpoints').mkdir(exist_ok=True)
        for item in order:
            reusable._recover_task(run, registration, manifest, item)
        receipts = reusable._read_receipts(run, registration, manifest, replay_public_worker=replay)
        shared = _shared_receipts(receipts, registration['roster'])
        reusable.pilot._publish_order(run, order)
        lock = reusable._lock_value(run, registration, order, shared)
        save(run / LOCK, {**lock, 'kind': 'fresh_dev_cs_public_predictions_v1'})
    return receipts, shared


def _preflight_evidence(contract):
    data = load(PRECHECK)
    require(data['contract_sha256'] == reusable.pilot.digest_value(contract)
            and data['catalog_count'] == gen.KNOWN_N and data['truth_opened'] is False
            and data['worker_terminals'] == {f'{a}/{s}': status for a in ARMS for s, status in SMOKE_EXPECT.items()}
            and data['public_smoke_lock_sha256'] == digest(SMOKE / LOCK), 'Engineering preflight changed')
    return {'summary_sha256': digest(PRECHECK), 'contract_sha256': data['contract_sha256']}


def preflight(contract):
    if PRECHECK.is_file():
        return _preflight_evidence(contract)
    require(not (gen.RUN / 'generation_registration.json').exists(), 'Must pass engineering checks before sampling')
    gen.preflight()
    require(digest(SMOKE_MANIFEST) == SMOKE_MANIFEST_SHA, 'Used-dev public smoke manifest changed')
    manifest = load(SMOKE_MANIFEST)
    require(set(manifest['roster']) == set(SMOKE_EXPECT), 'Engineering smoke roster changed')
    scenes = [{'opaque_id': sid, 'index': i, **{k: manifest['scenes'][sid][k] for k in ('n', 'baseline_km')}}
              for i, sid in enumerate(manifest['roster'])]
    registration = _registration_base('cs_pre_sampling_engineering_smoke', contract, scenes)
    old_public = reusable.pilot.source_runner.PUBLIC
    receipts, shared = _execute(SMOKE, registration, manifest, data=reusable.pilot.source_runner.DATA,
                                public=old_public, replay=True)
    statuses = {f'{a}/{sid}': t['status'] for a, rows in receipts.items() for sid, (t, _) in rows.items()}
    require(all(shared.values()) and statuses == {f'{a}/{s}': t for a in ARMS for s, t in SMOKE_EXPECT.items()},
            'Smoke did not reproduce a candidate and refusal in both arms')
    save(PRECHECK, {'contract_sha256': reusable.pilot.digest_value(contract), 'catalog_count': gen.KNOWN_N,
                    'worker_terminals': statuses, 'public_smoke_lock_sha256': digest(SMOKE / LOCK), 'truth_opened': False})
    print('STATIC_POSE_PUBLIC_SMOKE_VERIFIED tasks=4', flush=True)
    return _preflight_evidence(contract)


def registration():
    contract = execution_contract()
    path = gen.RUN / 'generation_registration.json'
    receipt_path = gen.RUN / 'generation_receipt.json'
    frozen, receipt = load(path), load(receipt_path)
    require(frozen['contract'] == gen.contract() and frozen['experiment_contract'] == contract
            and frozen['engineering_preflight_sha256'] == _preflight_evidence(contract)
            and receipt['status'] == gen.cu.STATUS and receipt['registration_sha256'] == digest(path)
            and receipt['batch_id'] == ID and receipt['families'] == N and receipt['frames'] == 2*N*len(gen.cu.TIMES)
            and receipt['dedup']['known_families'] == gen.KNOWN_N and receipt['dedup']['new_families'] == N
            and receipt['data_path'] == DATA.relative_to(ROOT).as_posix()
            and receipt['anonymous_root'] == PUBLIC.relative_to(ROOT).as_posix()
            and receipt['formal_payload_scores_or_key_mounted'] is False
            and all(receipt[key] is False for key in gen.cu.FLAGS), 'Generation commitments differ')
    roster_path, manifest = DATA / 'public_roster.json', DATA / 'anonymous_manifest.json'
    require(digest(roster_path) == receipt['public_roster_sha256']
            and digest(manifest) == receipt['anonymous_manifest_sha256'], 'Public input commitments differ')
    scenes = load(roster_path)
    require(len(scenes) == N and all(set(x) == {'opaque_id', 'n', 'index', 'baseline_km'} for x in scenes)
            and [tuple(r[k] for k in ('n', 'index', 'baseline_km')) for r in scenes] == list(gen.SLOTS),
            'Public roster is not the 4-by-4 registered design')
    reg = _registration_base(ID, contract, scenes)
    require(len(set(reg['roster'])) == N and all(re.fullmatch(r'S[0-9]{4}', sid) for sid in reg['roster'])
            and PUBLIC.resolve() == PUBLIC and {p.name for p in PUBLIC.iterdir()} == set(reg['roster'])
            and [row['arm'] for row in layout(reg)[::2]] == frozen['contract']['first_arms_in_slot_order'],
            'Public roster IDs or arm order differ')
    return {**reg, 'generation_receipt_sha256': digest(receipt_path), 'generation_registration_sha256': digest(path),
            'generation_qa_sha256': receipt['generation_qa_sha256'], 'public_manifest_sha256': digest(manifest),
            'public_roster_sha256': digest(roster_path)}


def verify():
    reg = load(REG)
    require(reg == registration(), 'C/S registration or frozen inputs changed')
    lock = load(RUN / LOCK)
    order = layout(reg)
    require([json.loads(line) for line in (RUN / ORDER).read_text().splitlines()] == order
            and all({p.name for p in (RUN / arm).iterdir()} == set(reg['roster']) for arm in ARMS)
            and {p.name for p in (RUN / 'checkpoints').iterdir()} == {f'{i:03}.json' for i in range(1, 2*N + 1)},
            'Incomplete terminal/checkpoint roster')
    with _scope(RUN, DATA, PUBLIC), _public(RUN, DATA, PUBLIC):
        manifest = reusable.executor._manifest(reg)
        reusable._setup(RUN, reg, manifest)
        expected = reusable._lock_value(RUN, reg, order, lock['shared_tracking_sha256'])
        require(lock == {**expected, 'kind': 'fresh_dev_cs_public_predictions_v1'}, 'Prediction lock differs')
        receipts = reusable._read_receipts(RUN, reg, manifest, replay_public_worker=True)
    require(lock['shared_tracking_sha256'] == _shared_receipts(receipts, reg['roster']), 'Shared inputs differ')
    print(f'STATIC_POSE_PREDICTIONS_REPLAY_VERIFIED families={N} tasks={2*N}; truth not opened', flush=True)
    return reg, lock, receipts


def run():
    gen.RUN.mkdir(mode=0o700, exist_ok=True)
    with (gen.RUN / 'execution.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (RUN / LOCK).is_file():
            verify()
            return
        contract = execution_contract()
        precheck = preflight(contract)
        gen.generate(contract, precheck)
        reg = registration()
        save(REG, reg)
        with _public(RUN, DATA, PUBLIC):
            manifest = reusable.executor._manifest(reg)
        _execute(RUN, reg, manifest, data=DATA, public=PUBLIC, replay=False)
        print(f'STATIC_POSE_PREDICTIONS_LOCKED families={N} tasks={2*N} sha256={digest(RUN / LOCK)}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('predict', 'verify'))
    step = parser.parse_args().step
    require(sys.executable == gen.PY and (step == 'verify' or os.environ.get('STY', '').partition('.')[2] == SCREEN),
            'Use the registered screen and shuangxing environment')
    (run if step == 'predict' else verify)()


if __name__ == '__main__':
    os.umask(0o077)
    main()
