"""Continue the sealed v4.1 plan: check once, then only a separately authorized test."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import run_v4_1_sealed_batch as sealed
import run_v4_1_select as select
import v4_1_select_chain as chain
import v4_1_tail_score as score
from v4_1_select_inputs import G2, checked_file, dev_inputs, pinned_document
from v4_1_tail_scope import FAMILIES, PER_STRATUM, ROLES, STRATA, custody_inputs
from v4_candidate_artifacts import ROOT, check_hashes, digest, load, require

ID = '20261120_v4_1_check_test_v1'
NAME = 'shuangxing_v41_check_test_v1_20261120'
SPEC = 'docs/审查附件/v4.1正式批check与test执行附录_v1.0.md'
METHOD = select.METHOD
PARENT = select.PARENT
REG = ROOT / 'reports' / f'{ID}_registration.json'
FINAL = ROOT / 'reports' / f'{ID}_receipt.json'
DEV_AUDIT = PARENT / f'{ID}_dev_score'
PREFLIGHT = PARENT / f'{ID}_preflight.json'
RUNS = {r: PARENT / f'{sealed.batch.BATCH_ID}_{r}' for r in ROLES}
RECEIPTS = {r: ROOT / 'reports' / f'{ID}_{r}_receipt.json' for r in ROLES}
SELECT_SUMS = ROOT / 'reports/20261120_v4_1_select_v1_results.sha256'
FOCUS = ('test_v4_1_check_test', *select.FOCUSED)


def selection_state():
    reg = select.reg_hashes()
    receipt = load(checked_file(select.RECEIPT, 2**20))
    lock = select.SELECT_RUN / chain.LOCK
    grant_path = select.SELECT_RUN / 'grant.json'
    grant = load(checked_file(grant_path, 2**20))
    require(not (select.SELECT_RUN / 'stopped.json').exists()
            and receipt['status'] == 'SELECT_COMPLETE_REPLAY_MATCHED' and receipt['candidate_id'] == METHOD
            and receipt['registration_sha256'] == digest(select.REG) and receipt['grant_sha256'] == digest(grant_path)
            and receipt['prediction_lock_sha256'] == digest(checked_file(lock, 2**20))
            and receipt['dev_acceptance_sha256'] == digest(select.DEV_RECEIPT)
            and receipt['selection_disposition'] == 'SEPARATE_CHECK_GATE_ELIGIBLE_NOT_AUTHORIZED'
            and receipt['check_authorized'] is False and receipt['test_authorized'] is False
            and receipt['candidate_only'] is True and receipt['training'] is False and receipt['method_comparison'] is False,
            'Select does not qualify for check')
    require(grant == select.role_grant('select') and load(select.SELECT_RUN / 'registration.json') == reg, 'Select run not bound to its registration')
    stats = receipt['aggregate']
    require(stats['assigned_role'] == 'select' and stats['all']['families'] == FAMILIES and stats['all']['scene_exact'] > 0
            and stats['confirmed'] == 0 and stats['wrong_confirmation_risk'] is None
            and reg['batch_id'] == sealed.batch.BATCH_ID and reg['candidate_ids_in_order'] == [METHOD]
            and reg['frozen_worker_job'] == chain.frozen_job() and reg['case_wall_s_strict'] == chain.BUDGET_S
            and reg['file_bytes'] == chain.FILE_BYTES, 'Select method, policy or evidence changed')
    return reg, receipt


def registration():
    prev, prior = selection_state()
    added = ('scripts/run_v4_1_check_test.py', 'scripts/run_v4_1_check_test_screen.sh', 'scripts/v4_1_tail_scope.py',
             'scripts/v4_1_tail_score.py', 'dualstar_assoc/tests/test_v4_1_check_test.py', SPEC)
    return {'id': ID, 'batch_id': sealed.batch.BATCH_ID, 'roles_in_order': list(ROLES), 'candidate_id': METHOD,
            'no_fit_or_tuning': True, 'one_attempt_per_role': True, 'public_release': False,
            'counts_by_design_n': {str(n): PER_STRATUM for n in STRATA}, 'check_min_exact_per_stratum': 1,
            'test_release_requires_check_receipt_revalidation': True, 'test_posthoc_success_threshold': None,
            'test_reporting': {'primary': 'scene_exact_by_stratum_then_equal_weight', 'tail_per_stratum': .025,
                               'estimand': 'scene_exact_failure', 'conditions': ['generation_sampling_evidence', 'no_runtime_uncertainty'],
                               'counts_never_pooled_across_roles': True},
            'g1_sha256': digest(sealed.PUBLIC_RECEIPT), 'g2_sha256': digest(G2),
            'select_registration_sha256': digest(select.REG), 'select_result_manifest_sha256': digest(SELECT_SUMS),
            'select_receipt_sha256': digest(select.RECEIPT), 'select_prediction_lock_sha256': prior['prediction_lock_sha256'],
            'worker_config_exact_from_select': prev['frozen_worker_job'], 'strict_wall_s': prev['case_wall_s_strict'],
            'file_limit_bytes': prev['file_bytes'], 'runtime': prev['runtime'], 'runtime_binary_sha256': prev['runtime_binary_sha256'],
            'sources_sha256': {**prev['sources_sha256'], **{p: digest(ROOT / p) for p in added}}}


def require_registered():
    reg = load(checked_file(REG, 2**20))
    require(reg == registration(), 'Continuation registration, inputs or held method drifted')
    return reg


def prepare():
    for p in (*RUNS.values(), *RECEIPTS.values(), REG, FINAL, DEV_AUDIT, PREFLIGHT):
        require(not p.exists() and not p.is_symlink(), 'Existing continuation attempt or receipt; do not rerun')
    sealed._private_dir(PARENT)
    for p in (select.OLD_LIST, SELECT_SUMS):
        subprocess.run(['/usr/bin/sha256sum', '--check', '--status', '--', p], cwd=ROOT, check=True)
    require(shutil.disk_usage(PARENT).free >= 2**30, 'Need at least 1 GiB for role artifacts')
    sealed.dump(REG, registration())
    print(f'Continuation frozen with identical select worker and protocol: {REG.name}', flush=True)


def preflight(reg):
    require(not PREFLIGHT.exists() and not DEV_AUDIT.exists(), 'Existing continuation preflight')
    print('Focused synthetic role, score and gate regressions', flush=True)
    focus = select.test_pass(ROOT, [f'dualstar_assoc/tests/{x}.py' for x in FOCUS])
    print('Full source/config-only regression (no stored datasets)', flush=True)
    with TemporaryDirectory(prefix='v41-tail-tests-') as d:
        dst = Path(d)
        for name in ('dualstar_assoc', 'scripts', 'docs', 'env', 'configs'):
            shutil.copytree(ROOT / name, dst / name, ignore=shutil.ignore_patterns('__pycache__', '.pytest_cache', '*.egg-info'))
        check_hashes(dst, reg['sources_sha256'])
        full = select.test_pass(dst, ['dualstar_assoc/tests'])
    prev, _ = selection_state()
    select.bind_run(select.DEV_RUN, prev, select.role_grant('dev_only'))
    baseline_path = select.DEV_RUN / 'score/evaluation.json'
    prior = load(baseline_path)
    replay = score.evaluate_locked(select.DEV_RUN, dev_inputs(), 'score', dev_output=DEV_AUDIT)
    require(replay == prior and replay['aggregate']['all']['scene_exact'] == 1 and reg == require_registered(),
            'New role scorer changed previously locked DEV scores')
    sealed.dump(PREFLIGHT, {'status': 'CONTINUATION_PREFLIGHT_PASSED_NO_FORMAL_PAYLOAD_READ', 'registration_sha256': digest(REG),
                            'focused_tests_passed': focus, 'full_source_only_tests_passed': full,
                            'old_dev_prediction_lock_sha256': replay['prediction_lock_sha256'],
                            'evaluation_sha256': digest(DEV_AUDIT / 'evaluation.json'), 'same_dev_scores': True,
                            'fresh_formal_payload_accessed': False})
    print('Preflight: DEV lock and full scorer outputs match; no new formal payload', flush=True)


def check_grant(reg):
    evidence = load(checked_file(PREFLIGHT, 2**20))
    require(evidence['status'] == 'CONTINUATION_PREFLIGHT_PASSED_NO_FORMAL_PAYLOAD_READ'
            and evidence['registration_sha256'] == digest(REG) and evidence['same_dev_scores'] is True
            and evidence['fresh_formal_payload_accessed'] is False
            and evidence['old_dev_prediction_lock_sha256'] == digest(select.DEV_RUN / chain.LOCK)
            and evidence['evaluation_sha256'] == digest(DEV_AUDIT / 'evaluation.json') == digest(select.DEV_RUN / 'score/evaluation.json'),
            'No valid continuation preflight')
    return {'status': 'CHECK_LOCAL_ROLE_GRANT_ONLY', 'role': 'check', 'family_count': FAMILIES, 'candidate_id': reg['candidate_id'],
            'registration_sha256': digest(REG), 'g1_sha256': reg['g1_sha256'], 'g2_sha256': reg['g2_sha256'],
            'preflight_sha256': digest(PREFLIGHT), 'select_receipt_sha256': reg['select_receipt_sha256'], 'release_authorized': True,
            'scoring_authorized_before_role_lock': False, 'another_role_authorized': False, 'public_release': False}


def audit_evaluation(run, inputs, phase, lock):
    out = run / phase
    sealed._private_dir(out)
    files = {f'contact_{i:03}.json' for i in range(1, len(inputs.rows) + 1)}
    require({p.name for p in out.iterdir()} == files | {'authorization.json', 'evaluation.json', 'wall.json'},
            'Incomplete or excess label access ledger')
    auth_path = checked_file(out / 'authorization.json', 2**20)
    auth = load(auth_path)
    clock = load(checked_file(out / 'wall.json', 2**20))['lock_verification_and_scoring_s']
    eval_path = checked_file(out / 'evaluation.json', 64 * 2**20)
    eval_sha = digest(eval_path)
    doc = load(eval_path)
    scope = score.score_authorization(run, inputs, phase, lock)
    launch = load(run / 'launch.json')
    require(all(auth[k] == v for k, v in scope.items()) and auth['screen'] == launch['screen']
            and auth['uid'] == launch['uid'] and auth['external_release'] is False
            and type(auth['pid']) is int and auth['pid'] > 0
            and (run / chain.LOCK).stat().st_mtime_ns <= auth_path.stat().st_mtime_ns <= eval_path.stat().st_mtime_ns
            and type(clock) in (float, int) and clock >= 0, 'Scorer was not authorized after the role lock')
    require(doc['prediction_lock_sha256'] == lock and [r['opaque_id'] for r in doc['rows']] == list(inputs.rows),
            'Scored results do not cover precisely the locked role')
    pins = {'authorization.json': digest(auth_path), 'evaluation.json': eval_sha, 'wall.json': digest(out / 'wall.json')}
    for i, (sid, row) in enumerate(zip(inputs.rows, doc['rows'], strict=True), 1):
        name = f'contact_{i:03}.json'
        p = checked_file(out / name, 2**20)
        c = load(p)
        contact = score.label_contact(inputs, sid, phase, lock, i)
        require(all(c[k] == v for k, v in contact.items()) and all(c[k] == auth[k] for k in ('pid', 'uid', 'screen', 'external_release'))
                and auth_path.stat().st_mtime_ns <= p.stat().st_mtime_ns <= eval_path.stat().st_mtime_ns,
                'Unexpected label contact or order')
        entry = inputs.rows[sid]
        term = load(run / 'cold' / sid / 'terminal.json')
        require(row['n'] == entry['n'] and row['baseline_km'] == entry['baseline_km'] and row['terminal'] == term['status']
                and row['time_s'] == term['start_to_verified_commit_s'], 'Scoring row does not match custody and terminal status')
        pins[name] = digest(p)
    require(doc['aggregate'] == score.aggregate(inputs.role, doc['rows']) and eval_sha == digest(eval_path), 'Aggregate or scorer artifacts changed')
    return doc, pins, clock, auth['pid']


def sampling_ok(reg):
    g1 = pinned_document(sealed.PUBLIC_RECEIPT, reg['g1_sha256'])
    d = g1['dedup']
    require(g1['families'] == 60 and g1['role_counts_per_n'] == {str(n): dict.fromkeys(sealed.batch.ROLES, PER_STRATUM) for n in STRATA},
            'No fixed-size design for test uncertainty')
    return (d['no_replacement'] is True and d['new_families'] == 60 and d['orbit_conflict_count'] == 0 and d['stream_conflict_count'] == 0
            and g1['archive']['unrecorded_history'] == 'unknown_not_a_clean_bill_for_old_versions')


def make_receipt(role, reg, grant, inputs):
    # Close the role from frozen predictions and both access ledgers. This
    # does not reopen images or labels, even when revalidating check for test.
    require(inputs.role == role, 'Receipt role does not match the scoped inputs')
    run = RUNS[role]
    select.bind_run(run, reg, grant)
    lock_path = checked_file(run / chain.LOCK, 2**20)
    lock = digest(lock_path)
    require(load(lock_path) == chain.prediction_document(run, inputs), 'Complete role prediction lock is absent or changed')
    launch = load(run / 'launch.json')
    g = digest(run / 'grant.json')
    for sid in inputs.rows:
        p = checked_file(run / 'cold' / sid / 'input_contact.json', 2**20)
        event = load(p)
        require(all(event[k] == v for k, v in chain.public_access(run, inputs, sid, g).items())
                and all(event[k] == launch[k] for k in ('pid', 'uid', 'screen', 'external_release')) and event['external_release'] is False
                and (run / 'grant.json').stat().st_mtime_ns <= p.stat().st_mtime_ns <= lock_path.stat().st_mtime_ns, 'Invalid single-scene input contact')
    first, first_pins, score_wall, scorer = audit_evaluation(run, inputs, 'score', lock)
    second, second_pins, replay_wall, replayer = audit_evaluation(run, inputs, 'replay', lock)
    require(first == second and len({launch['pid'], scorer, replayer}) == 3 and digest(lock_path) == lock
            and (run / 'score/evaluation.json').stat().st_mtime_ns <= (run / 'replay/authorization.json').stat().st_mtime_ns,
            'Independent replay or process separation failed')
    wall = load(checked_file(run / 'role_wall.json', 2**20))
    require(wall['prediction_lock_sha256'] == lock and wall['start_to_prediction_lock_s'] >= 0, 'Role wall receipt differs')
    if role == 'test':
        require(RECEIPTS['check'].stat().st_mtime_ns <= (run / 'grant.json').stat().st_mtime_ns, 'Test grant predates check completion')
    summary = first['aggregate']
    score.validate_summary(role, summary)
    rule = {'check_gate': score.check_decision(summary)} if role == 'check' else {'test_uncertainty': score.test_uncertainty(summary, sampling_ok(reg))}
    return {'status': 'ROLE_COMPLETE_REPLAY_AND_CONTACT_AUDIT_MATCHED', 'assigned_role': role,
            'registration_sha256': digest(REG), 'grant_sha256': g, 'candidate_id': METHOD, 'screen': launch['screen'],
            'prediction_lock_sha256': lock, 'start_to_prediction_lock_s': wall['start_to_prediction_lock_s'],
            'scoring_wall_s': score_wall, 'independent_replay_wall_s': replay_wall, 'aggregate': summary,
            'contact_counts': {'public_mount': FAMILIES, 'locked_scoring_labels': FAMILIES, 'locked_replay_labels': FAMILIES},
            'contact_ledger_digest': {'score': sealed.batch.commitment(first_pins), 'replay': sealed.batch.commitment(second_pins)},
            'evaluation_sha256': first_pins['evaluation.json'], 'independent_process_replay_matched': True,
            'test_payload_authorized_by_this_receipt_alone': False, 'public_release': False, **rule}


def verified_check(reg):
    path = checked_file(RECEIPTS['check'], 2**20)
    recorded = load(path)
    current = make_receipt('check', reg, check_grant(reg), custody_inputs('check'))
    require(recorded == current, 'Recorded check completion differs from audited role artifacts')
    return current


def grant_for(role, reg):
    require(role in ROLES, 'No continuation grant for this role')
    check = check_grant(reg)
    if role == 'check':
        return check
    # No test scope lookup, pixel or label access before this condition.
    parent = verified_check(reg)
    require(parent['check_gate']['passed'] is True, 'Check threshold was not met; keep test sealed')
    return {**check, 'status': 'TEST_LOCAL_ROLE_GRANT_AFTER_VERIFIED_CHECK', 'role': 'test',
            'check_receipt_sha256': digest(RECEIPTS['check']), 'check_prediction_lock_sha256': parent['prediction_lock_sha256']}


def execute_role(step, reg):
    role, phase = step.split('-', 1)
    grant = grant_for(role, reg)
    run = RUNS[role]
    if phase == 'run':
        require(not run.exists() and not run.is_symlink() and not RECEIPTS[role].exists(), 'Role already attempted; no replacement or repeat')
        chain.run_role(run, custody_inputs(role), reg, grant)
        return
    select.bind_run(run, reg, grant)
    inputs = custody_inputs(role)
    if phase == 'replay':
        checked_file(run / 'score/evaluation.json', 64 * 2**20)
    score.evaluate_locked(run, inputs, phase)
    if phase == 'replay':
        receipt = make_receipt(role, reg, grant, inputs)
        sealed.dump(RECEIPTS[role], receipt)
        all_stats = receipt['aggregate']['all']
        print(f"{role}: replay and contact ledger match; scene_exact {all_stats['scene_exact']}/{all_stats['families']}", flush=True)


def workflow():
    def step(name):
        print(f'\n=== {name} ===', flush=True)
        subprocess.run([sys.executable, __file__, name], cwd=ROOT, check=True)

    for name in ('prepare', 'preflight', 'check-run', 'check-score', 'check-replay'):
        step(name)
    reg = require_registered()
    check = verified_check(reg)
    if check['check_gate']['passed']:
        for name in ('test-run', 'test-score', 'test-replay'):
            step(name)
        test = make_receipt('test', reg, grant_for('test', reg), custody_inputs('test'))
        require(test == load(checked_file(RECEIPTS['test'], 2**20)), 'Completed test receipt changed')
        disposition = 'CHECK_AND_TEST_COMPLETE_NO_MORE_FORMAL_RUNS'
        test_sha = digest(RECEIPTS['test'])
    else:
        require(not RUNS['test'].exists() and not RECEIPTS['test'].exists(), 'Unexpected test artifacts after gate stop')
        test, test_sha, disposition = None, None, 'CHECK_NOT_MET_KEEP_TEST_SEALED'
    sealed.dump(FINAL, {'status': disposition, **chain.context(), 'candidate_id': METHOD, 'registration_sha256': digest(REG),
                        'select_receipt_sha256': reg['select_receipt_sha256'], 'check_receipt_sha256': digest(RECEIPTS['check']),
                        'test_receipt_sha256': test_sha, 'check_gate': check['check_gate'], 'check': check['aggregate'],
                        'test': None if test is None else test['aggregate'],
                        'test_uncertainty': None if test is None else test['test_uncertainty'],
                        'test_payload_consumed': test is not None, 'separate_role_denominators': True, 'public_release': False})
    print(disposition, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('step', choices=('continue', 'prepare', 'preflight', *(f'{r}-{s}' for r in ROLES for s in ('run', *score.PHASES))))
    step = p.parse_args().step
    require(sys.executable == sealed.PYTHON and os.environ.get('STY', '').endswith('.' + NAME), 'Use the dedicated screen and original shuangxing runtime')
    os.umask(0o077)
    if step == 'continue':
        workflow()
    elif step == 'prepare':
        prepare()
    else:
        reg = require_registered()
        if step == 'preflight':
            preflight(reg)
        else:
            execute_role(step, reg)


if __name__ == '__main__':
    main()
