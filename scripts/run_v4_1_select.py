"""Freeze, verify on consumed DEV, then execute and score the original select once."""

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import run_v4_1_full_dev as dev
import run_v4_1_sealed_batch as sealed
import v4_1_select_chain as chain
from dualstar.evaluation.v4_candidate_metrics import evaluation_configuration
from run_v4_1_dev_exact_f0_replay import prediction_without_clock
from v4_1_select_inputs import G2, dev_inputs, formal_inputs, pinned_document
from v4_candidate_artifacts import PROTOCOL, ROOT, check_hashes, digest, load, require

ID = '20261120_v4_1_select_v1'
METHOD = 'exact_f0_norm_r2_one_subset_v1'
NAME = 'shuangxing_v41_select_v1_20261120'
REG = ROOT / 'reports' / f'{ID}_registration.json'
DEV_RECEIPT = ROOT / 'reports' / f'{ID}_dev_acceptance.json'
RECEIPT = ROOT / 'reports' / f'{ID}_receipt.json'
PARENT = ROOT / 'data/.v4_1_role_runs'
DEV_RUN = PARENT / (ID + '_dev')
SELECT_RUN = PARENT / (sealed.batch.BATCH_ID + '_select')
OLD_LIST = ROOT / 'reports/20261120_v4_1_sealed_v1_results.sha256'
DEV_LIST = ROOT / 'reports/20261120_v4_1_full_dev_v1_results.sha256'
FAST = ROOT / 'reports/20261120_v4_1_dev_exact_f0_replay_v1_receipt.json'
FOCUSED = ('test_v4_1_select', 'test_v4_1_g2_preflight', 'test_v4_1_full_dev', 'test_v4_candidate_metrics', 'test_f0_exact')
SPEC = 'docs/审查附件/v4.1正式批select执行附录_v1.0.md'


def baselines():
    previous = {p: h for h, p in (line.split(maxsplit=1) for line in DEV_LIST.read_text().splitlines())}
    # Do not read old/private labels as part of runtime/DEV registration.
    return {str((dev.RUN / p).relative_to(ROOT)): previous[str((dev.RUN / p).relative_to(ROOT))]
            for p in ('generation_audit.json', 'predictions_frozen.json', 'evaluation.json')}


def registration():
    check = load(FAST)
    require(check['status'] == 'EXACT_F0_END_TO_END_DEV_MATCH_NO_FORMAL_GRANT' and check['scenes'] == 2
            and check['formal_payload_read'] is False and load(PROTOCOL) == evaluation_configuration(),
            'Reference exact-backend or scoring evidence differs')
    source = (*chain.APP, SPEC, dev.DRAFT, sealed.POLICY, str(PROTOCOL.relative_to(ROOT)),
              *(f'scripts/{p}.py' for p in ('run_v4_1_select', 'v4_1_select_chain', 'v4_1_select_inputs', 'v4_1_select_score',
                                           'run_v4_1_full_dev', 'run_v4_1_dev_preflight', 'run_v4_1_sealed_batch',
                                           'audit_v4_1_g2_preflight', 'run_v4_1_dev_exact_f0_replay', 'v4_1_dev_evaluate',
                                           'v4_1_g1_entry_qa', 'v4_1_batch', 'v4_1_g1_sampling')),
              'dualstar_assoc/dualstar/evaluation/v4_candidate_metrics.py', 'dualstar_assoc/dualstar/search/assignment.py',
              'dualstar_assoc/tests/test_v4_1_select.py', 'scripts/run_v4_1_select_screen.sh')
    evidence = (sealed.PUBLIC_RECEIPT, sealed.SPEC_LOCK, G2, FAST, OLD_LIST, DEV_LIST, dev.REG,
                dev.RUN / 'generation_audit.json', dev.RUN / dev.LOCK, dev.RUN / 'public_frozen.json')
    return {'id': ID, 'batch_id': sealed.batch.BATCH_ID, 'assigned_formal_role': 'select', 'counts_by_design_n': {'6': 10, '8': 10},
            'candidate_ids_in_order': [METHOD], 'selection_rule': ['scene_exact_desc', 'fp_asc', 'registered_order'],
            'no_success_rule': 'STOP_BEFORE_CHECK_NO_EXACT', 'purpose': 'single_config_select_operational_screening',
            'frozen_worker_job': chain.frozen_job(), 'case_wall_s_strict': chain.BUDGET_S, 'file_bytes': chain.FILE_BYTES,
            'cold_process_no_feature_cache': True, 'kernel_page_cache_not_evicted': True, 'formal_scores_used_for_tuning': False,
            'train_or_dev_equivalence_required': True, 'score_only_after_complete_role_lock': True, 'independent_process_replay': True,
            'public_release': False, 'check_or_test_authorized': False, 'runtime': dev.versions(),
            'runtime_binary_sha256': {p: digest(Path(p).resolve(strict=True)) for p in (sealed.PYTHON, *sealed.SYSTEM_NAMES)},
            'sources_sha256': {p: digest(ROOT / p) for p in dict.fromkeys(source)},
            'previous_evidence_sha256': {str(p.relative_to(ROOT)): digest(p) for p in evidence},
            'baseline_dev_result_sha256': baselines()}


def test_pass(root, args):
    env = {**os.environ, 'PYTHONPATH': f'{root}/dualstar_assoc:{root}/scripts'}
    result = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-o', 'addopts=', '-p', 'no:cacheprovider', *args],
                            cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(result.stdout, end='', flush=True)
    found = re.search(r'\b(\d+) passed\b', result.stdout)
    require(result.returncode == 0 and found, 'Regression did not pass')
    return int(found[1])


def regressions(reg):
    path = PARENT / f'{ID}_tests.json'
    require(not path.exists(), 'Existing registered regression receipt')
    print('Focused select supervision, failure and scoring cases', flush=True)
    focus = test_pass(ROOT, [f'dualstar_assoc/tests/{n}.py' for n in FOCUSED])
    print('Source/config-only full regression', flush=True)
    with TemporaryDirectory(prefix='v41-select-tests-') as d:
        dest = Path(d)
        for name in ('dualstar_assoc', 'scripts', 'docs', 'env', 'configs'):
            shutil.copytree(ROOT / name, dest / name, ignore=shutil.ignore_patterns('__pycache__', '.pytest_cache', '*.egg-info'))
        check_hashes(dest, reg['sources_sha256'])
        full = test_pass(dest, ['dualstar_assoc/tests'])
    require(load(REG) == registration(), 'Registration or source drifted during regression')
    sealed.dump(path, {'status': 'FOCUSED_AND_SOURCE_ONLY_FULL_PASSED', 'focus_passed': focus, 'full_passed': full,
                       'registration_sha256': digest(REG)})


def reg_hashes():
    reg = load(REG)
    require(reg == registration(), 'Registration, source, environment or parent receipt drifted')
    return reg


def test_evidence():
    path = PARENT / f'{ID}_tests.json'
    tests = load(path)
    require(tests['status'] == 'FOCUSED_AND_SOURCE_ONLY_FULL_PASSED' and tests['registration_sha256'] == digest(REG),
            'Registered regression evidence is missing')
    return tests, digest(path)


def role_grant(role):
    require(role in ('dev_only', 'select'), 'Check/test are not authorized by this runner')
    _, test_sha = test_evidence()
    is_select = role == 'select'
    dev_sha = None
    if is_select:
        accept = load(DEV_RECEIPT)
        require(accept['status'] == 'G3_DEV_COLD_AND_LOCKED_SCORING_PASSED' and accept['candidate_id'] == METHOD
                and accept['registration_sha256'] == digest(REG) and accept['tests_sha256'] == test_sha
                and accept['terminal_counts'] == {'candidate': 2} and accept['development_exact'] == 1
                and accept['no_formal_payload_opened'] is True and accept['full_dev_score_unchanged'] is True
                and accept['prediction_lock_sha256'] == digest(DEV_RUN / chain.LOCK)
                and accept['evaluation_sha256'] == digest(DEV_RUN / 'score/evaluation.json'), 'Current DEV acceptance missing')
        dev_sha = digest(DEV_RECEIPT)
    return {'status': 'G2_G3_SELECT_ONLY_ONE_LOCAL_METHOD' if is_select else 'CONSUMED_DEV_PROOF_NO_FORMAL_GRANT',
            'role': role, 'family_count': 20 if is_select else 2, 'candidate_id': METHOD, 'registration_sha256': digest(REG),
            'g1_sha256': digest(sealed.PUBLIC_RECEIPT), 'g2_view_preflight_sha256': digest(G2), 'dev_acceptance_sha256': dev_sha,
            'regression_sha256': test_sha, 'release_authorized': is_select, 'scoring_authorized_before_role_lock': False,
            'check_or_test_authorized': False, 'public_release': False, 'human_signoff_claimed': False}


def bind_run(run, reg, grant):
    sealed._private_dir(run)
    require(load(run / 'grant.json') == grant and load(run / 'registration.json') == reg
            and not (run / 'stopped.json').exists(), 'Unregistered or stopped run')
    check_hashes(run / 'app', {p: reg['sources_sha256'][p] for p in chain.APP})


def score_dev(reg, grant):
    from v4_1_select_score import evaluate_locked

    inputs = dev_inputs()
    bind_run(DEV_RUN, reg, grant)
    doc = evaluate_locked(DEV_RUN, inputs, 'score')
    check_hashes(ROOT, reg['baseline_dev_result_sha256'])
    reference = load(dev.RUN / 'evaluation.json')
    expected = {r['opaque_id']: r['score'] for r in reference['scenes']}
    require(expected == {r['opaque_id']: r['score'] for r in doc['rows']}, 'Old dev scoring changed')
    old_dev_reg = dev.require_registered()
    for sid in inputs.rows:
        old, new = (load(r / f'cold/{sid}/payload/result.json') for r in (dev.RUN, DEV_RUN))
        require(all(old[k] == new[k] for k in ('arrays', 'tracking', 'admission'))
                and prediction_without_clock(old['prediction']) == prediction_without_clock(new['prediction']),
                'Exact backend changed consumed dev output')
    summary = doc['aggregate']['all']
    require(summary['terminal_counts'] == {'candidate': 2} and summary['scene_exact'] == 1 and len(dev.roster(old_dev_reg)) == 2,
            'Dev cold run was not operational or changed the reference result')
    tests, test_sha = test_evidence()
    sealed.dump(DEV_RECEIPT, {'status': 'G3_DEV_COLD_AND_LOCKED_SCORING_PASSED', 'candidate_id': METHOD,
                              'registration_sha256': digest(REG), 'prediction_lock_sha256': doc['prediction_lock_sha256'],
                              'evaluation_sha256': digest(DEV_RUN / 'score/evaluation.json'), 'tests_sha256': test_sha,
                              'focused_tests_passed': tests['focus_passed'], 'source_only_tests_passed': tests['full_passed'],
                              'terminal_counts': summary['terminal_counts'], 'development_exact': summary['scene_exact'],
                              'on_time_verified_commit_wall_s': summary['on_time_verified_commit_wall_s'],
                              'full_dev_score_unchanged': True, 'no_formal_payload_opened': True,
                              'formal_release_authorized_by_this_receipt_alone': False})
    print('DEV cold, non-timing equivalence and locked score: passed (1/2 exact as before)', flush=True)


def score_select(reg, grant, phase):
    from v4_1_select_score import evaluate_locked

    bind_run(SELECT_RUN, reg, grant)
    inputs = formal_inputs()
    if phase == 'replay':
        original = load(SELECT_RUN / 'score/evaluation.json')
    doc = evaluate_locked(SELECT_RUN, inputs, phase)
    if phase == 'score':
        print('select: score completed; independent replay pending', flush=True)
        return
    require(doc == original and reg == reg_hashes(), 'Independent replay or registration drift; no aggregate release')
    score = doc['aggregate']
    n_exact = score['all']['scene_exact']
    require(score['all']['families'] == 20 and all(s['families'] == 10 for s in score['design_strata'].values()),
            'Select role denominator drifted')
    disposition = 'SEPARATE_CHECK_GATE_ELIGIBLE_NOT_AUTHORIZED' if n_exact else 'STOP_BEFORE_CHECK_NO_EXACT'
    sealed.dump(RECEIPT, {'status': 'SELECT_COMPLETE_REPLAY_MATCHED', 'screen': os.environ['STY'], 'candidate_id': METHOD,
                          'registration_sha256': digest(REG), 'grant_sha256': digest(SELECT_RUN / 'grant.json'),
                          'prediction_lock_sha256': doc['prediction_lock_sha256'], 'dev_acceptance_sha256': digest(DEV_RECEIPT),
                          'private_evaluation_sha256': digest(SELECT_RUN / 'score/evaluation.json'), 'selection_disposition': disposition,
                          'method_comparison': False, 'training': False, 'check_authorized': False, 'test_authorized': False,
                          'assigned_role_of_all_formal_payload_access': 'select', 'candidate_only': True,
                          **load(SELECT_RUN / 'role_wall.json'),
                          'scoring_wall_s': load(SELECT_RUN / 'score/wall.json')['lock_verification_and_scoring_s'],
                          'scoring_replay_wall_s': load(SELECT_RUN / 'replay/wall.json')['lock_verification_and_scoring_s'],
                          'aggregate': score})
    print(f'select replay matches: {n_exact}/20 scene_exact; {disposition}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('prepare', 'regressions', 'dev-run', 'dev-score', 'select-run', 'select-score', 'select-replay'))
    step = parser.parse_args().step
    require(sys.executable == sealed.PYTHON and os.environ.get('STY', '').endswith('.' + NAME), 'Use the registered screen and shuangxing runtime')
    os.umask(0o077)
    if step == 'prepare':
        require(not SELECT_RUN.exists() and not DEV_RUN.exists() and not RECEIPT.exists(), 'Existing role attempt or result; no rerun')
        subprocess.run(['/usr/bin/sha256sum', '--check', '--status', '--', OLD_LIST], check=True, cwd=ROOT)
        require(shutil.disk_usage(ROOT / 'data').free >= 2**30, 'Need at least 1 GiB for run artifacts')
        PARENT.mkdir(mode=0o700, exist_ok=True)
        sealed._private_dir(PARENT)
        sealed.dump(REG, registration())
        print(f'Registration frozen: {REG.name}', flush=True)
        return
    sealed._private_dir(PARENT)
    reg = reg_hashes()
    if step == 'regressions':
        regressions(reg)
        return
    role = 'dev_only' if step.startswith('dev-') else 'select'
    grant = role_grant(role)
    if step == 'dev-run':
        chain.run_role(DEV_RUN, dev_inputs(), reg, grant)
    elif step == 'dev-score':
        score_dev(reg, grant)
    elif step == 'select-run':
        require(not SELECT_RUN.exists() and not SELECT_RUN.is_symlink(), 'Select already attempted; no replacements or retuning')
        chain.run_role(SELECT_RUN, formal_inputs(), reg, grant)
    else:
        score_select(reg, grant, 'score' if step == 'select-score' else 'replay')


if __name__ == '__main__':
    main()
