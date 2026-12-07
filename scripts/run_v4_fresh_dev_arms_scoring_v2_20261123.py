"""Repair the three-epoch eligibility check and score the original frozen predictions."""

from collections import Counter
import os
from pathlib import Path
import sys
import time

from dualstar.io.v4_reader import _camera, read_public_sequence
import run_v4_fresh_dev_arms_20261123 as runner
from run_v4_fresh_dev_arms_scoring_20261123 import (
    _comparisons, _read_truth, _summary, _verified_result, score_terminal,
)
from v4_candidate_artifacts import digest, load, require, write
import v4_fresh_dev_arm_scoring as contract
import v4_fresh_dev_arms as arms

REPAIR = runner.RUN / 'scoring_repair_v2'
REGISTRATION = REPAIR / 'registration.json'
REPAIR_SOURCES = (
    'scripts/run_v4_fresh_dev_arms_scoring_v2_20261123.py',
    'dualstar_assoc/tests/test_v4_fresh_dev_scoring_repair.py',
    'scripts/run_v4_fresh_dev_arms_score_fix_v2_screen_20261123.sh',
    'scripts/run_v4_fresh_dev_arms_score_fix_v2_regression_screen_20261123.sh',
)
FAILED_LOG = runner.ROOT / 'runs/logs/20261123_v4_fresh_dev_arms_scoring_screen.log'


def _three_epoch_eligibility(results, camera, config):
    if any(results[arm] is None for arm in arms.ARMS):
        return False, 'missing_validated_tracking'
    track = results['C']['tracking']
    if any(results[arm]['tracking'] != track for arm in arms.ARMS):
        return False, 'tracking_differs_between_arms'
    batch, decision = runner.dev.admitted(track, camera, config)
    if batch is None:
        return False, 'two_epoch_admission_failed'
    document, missing = arms.middle_document(batch, track, camera)
    if document is None:
        return False, 'missing_middle_observations'
    require(decision['admitted'] and not any(missing.values()), 'Inconsistent three-epoch eligibility')
    return True, 'complete'


def _public_receipts(sid):
    folders = {arm: runner.RUN / arm / sid for arm in arms.ARMS}
    terminals = {arm: load(folder / 'terminal.json') for arm, folder in folders.items()}
    results = {arm: _verified_result(folder, terminals[arm]) for arm, folder in folders.items()}
    return terminals, results


def public_eligibility(reg):
    return {sid: _three_epoch_eligibility(_public_receipts(sid)[1],
                                         _camera(runner.PUBLIC / sid / 'algorithm_input/camera.json'),
                                         reg['jobs']['C'])[1]
            for sid in reg['roster']}


def evaluate(*, record_contacts):
    reg = load(runner.REG)
    require(runner._source_hashes() == reg['source_sha256']
            and reg['scoring'] == contract.configuration(arms.ARMS), 'Scoring source or contract changed')
    runner._verify()
    lock = digest(runner.RUN / runner.LOCK)
    eligibility_preflight = load(REGISTRATION)['public_eligibility']
    generation = load(runner.DATA / 'private/generation_qa.json')
    require(digest(runner.DATA / 'private/generation_qa.json') == load(runner.ROOT /
            'runs/20261123_v4_fresh_dev_v1/generation_receipt.json')['generation_qa_sha256'],
            'Generation QA metadata changed')
    private = runner.DATA / 'private'
    truth_root = runner.DATA / 'payload/private_truth'
    require(private.resolve() == private and not private.is_symlink()
            and {p.name for p in private.iterdir()} == {'root_key.bin', 'lineage.json', 'generation_qa.json'}
            and truth_root.resolve() == truth_root and not truth_root.is_symlink()
            and {p.name for p in truth_root.iterdir()} == set(reg['roster']),
            'Private truth inventory differs from the registered roster')
    for sid in reg['roster']:
        folder = truth_root / sid
        require(folder.is_dir() and not folder.is_symlink()
                and {p.name for p in folder.iterdir()} == {'A_truth.npz', 'B_truth.npz'},
                'Unexpected private truth files')
    rows = {arm: [] for arm in arms.ARMS}
    conditional = {arm: [] for arm in arms.ARMS}
    eligibility = {}
    contact_root = REPAIR / 'label_access'
    if record_contacts:
        contact_root.mkdir(mode=0o700)
    for ordinal, scene in enumerate(reg['scenes'], 1):
        sid = scene['opaque_id']
        require(digest(runner.RUN / runner.LOCK) == lock, 'Prediction lock changed before truth access')
        terminals, results = _public_receipts(sid)
        sequence = read_public_sequence(runner.PUBLIC, sid)
        eligible, reason = _three_epoch_eligibility(results, sequence.camera, reg['jobs']['C'])
        require(reason == eligibility_preflight[sid], 'Eligibility differs from the truth-free preflight')
        eligibility[sid] = reason
        if record_contacts:
            contact = {'purpose': 'score_locked_fresh_development_predictions', 'opaque_id': sid,
                       'ordinal': ordinal, 'prediction_lock_sha256': lock,
                       'registration_sha256': digest(runner.REG),
                       'truth_sha256': {side: generation['payload_files'][
                           f'private_truth/{sid}/{side}_truth.npz'] for side in ('A', 'B')},
                       'recorded_at_unix_s': time.time()}
            write(contact_root / f'{ordinal:03}_{sid}.json', contact)
        require(digest(runner.RUN / runner.LOCK) == lock, 'Prediction lock changed before opening truth')
        truth = _read_truth(sid, scene['n'], sequence, generation['payload_files'])
        for arm in arms.ARMS:
            base = {'opaque_id': sid, 'n': scene['n'], 'baseline_km': scene['baseline_km'],
                    'terminal': terminals[arm]['status']}
            rows[arm].append({**base, 'score': score_terminal(terminals[arm], results[arm], truth,
                                                               contract.PRIMARY_EXPOSURES)})
            if eligible:
                conditional[arm].append({**base, 'score': score_terminal(terminals[arm], results[arm], truth,
                                                                        contract.THREE_EPOCH_EXPOSURES)})
    require(digest(runner.RUN / runner.LOCK) == lock, 'Prediction lock changed during scoring')
    return {'prediction_lock_sha256': lock, 'registration_sha256': digest(runner.REG),
            'primary': {arm: _summary(rows[arm]) for arm in arms.ARMS},
            'primary_comparisons': _comparisons(rows),
            'conditional_three_epoch': {arm: _summary(conditional[arm]) for arm in arms.ARMS},
            'conditional_comparisons': _comparisons(conditional),
            'combined_mechanism_screening': {
                'L_vs_C': bool(conditional['L'] and
                               _comparisons(rows)['L_vs_C']['local_screening_conditions_met'] and
                               _comparisons(conditional)['L_vs_C']['local_screening_conditions_met']),
                'R_vs_J_and_C': bool(conditional['R'] and
                                     all(_comparisons(rows)[name]['local_screening_conditions_met']
                                         for name in ('R_vs_J', 'R_vs_C')) and
                                     all(_comparisons(conditional)[name]['local_screening_conditions_met']
                                         for name in ('R_vs_J', 'R_vs_C'))),
                'promotion_authorized': False,
            },
            'three_epoch_eligibility': eligibility,
            'three_epoch_eligibility_counts': dict(sorted(Counter(eligibility.values()).items())),
            'rows': rows, 'conditional_rows': conditional}


def repair_registration():
    original = load(runner.REG)
    prior_authorization = runner.RUN / 'score_authorization.json'
    failure_log = FAILED_LOG.read_text(encoding='utf-8')
    require('ValueError: Inconsistent three-epoch eligibility' in failure_log
            and (Path(str(FAILED_LOG) + '.exit')).read_text().strip() == '1'
            and (runner.RUN / 'label_access').is_dir()
            and not list((runner.RUN / 'label_access').iterdir())
            and not (runner.RUN / 'evaluation.json').exists()
            and not (runner.RUN / 'evaluation_lock.json').exists(),
            'Original scoring attempt did not stop before truth access')
    prior = load(prior_authorization)
    require(prior['prediction_lock_sha256'] == digest(runner.RUN / runner.LOCK)
            and prior['registration_sha256'] == digest(runner.REG)
            and prior['scoring_contract'] == original['scoring'], 'Original authorization differs')
    return {
        'kind': 'fresh_dev_scoring_repair_v2',
        'reason': 'complete middle-observation dictionaries contain two empty lists and are truthy',
        'change': 'check that neither camera has missing middle observations',
        'prediction_lock_sha256': digest(runner.RUN / runner.LOCK),
        'original_registration_sha256': digest(runner.REG),
        'original_scoring_authorization_sha256': digest(prior_authorization),
        'failed_scoring_log_sha256': digest(FAILED_LOG),
        'scoring_contract': original['scoring'],
        'public_eligibility': public_eligibility(original),
        'repair_source_sha256': {path: digest(runner.ROOT / path) for path in REPAIR_SOURCES},
        'prior_truth_contacts': 0,
        'predictions_recomputed': False,
        'release_authorized': False,
    }


def main():
    require(sys.executable == '/home/ps/anaconda3/envs/shuangxing/bin/python', 'Use the shuangxing environment')
    require(len(sys.argv) == 2 and sys.argv[1] in ('register', 'score', 'verify'),
            'Expected register, score or verify')
    step = sys.argv[1]
    runner._verify()
    if step == 'register':
        require(not os.path.lexists(REPAIR), 'Repair registration already exists')
        registration = repair_registration()
        REPAIR.mkdir(mode=0o700)
        write(REGISTRATION, registration)
        print(f'SCORING_REPAIR_REGISTERED: {digest(REGISTRATION)}', flush=True)
        return
    require(load(REGISTRATION) == repair_registration(), 'Scoring repair registration changed')
    output = REPAIR / 'evaluation.json'
    authorization = REPAIR / 'score_authorization.json'
    if step == 'score':
        require(os.environ.get('STY', '').partition('.')[2] == 'shuangxing_v4_fresh_dev_arms_score_fix_v2_20261123',
                'Use the dedicated repair scoring screen')
        require(not output.exists() and not authorization.exists() and not (REPAIR / 'label_access').exists(),
                'Repair scoring has already started')
        write(authorization, {'purpose': 'score_original_locked_predictions_with_corrected_eligibility',
                              'prediction_lock_sha256': digest(runner.RUN / runner.LOCK),
                              'registration_sha256': digest(runner.REG),
                              'repair_registration_sha256': digest(REGISTRATION),
                              'scoring_contract': runner.load(runner.REG)['scoring'],
                              'release_authorized': False})
        document = evaluate(record_contacts=True)
        write(output, document)
        contacts = sorted((REPAIR / 'label_access').glob('*.json'))
        write(REPAIR / 'evaluation_lock.json', {
            'prediction_lock_sha256': digest(runner.RUN / runner.LOCK),
            'registration_sha256': digest(runner.REG),
            'repair_registration_sha256': digest(REGISTRATION),
            'authorization_sha256': digest(authorization),
            'contact_sha256': {p.name: digest(p) for p in contacts},
            'evaluation_sha256': digest(output),
            'source_sha256': runner.load(runner.REG)['source_sha256'],
            'release_authorized': False,
        })
        print(f'FOUR_ARM_REPAIRED_EVALUATION_WRITTEN: {output}; sha256={digest(output)}', flush=True)
    else:
        lock = load(REPAIR / 'evaluation_lock.json')
        contacts = {p.name: digest(p) for p in sorted((REPAIR / 'label_access').glob('*.json'))}
        expected_contacts = {f'{i:03}_{sid}.json' for i, sid in enumerate(runner.load(runner.REG)['roster'], 1)}
        auth = load(authorization)
        require(lock['prediction_lock_sha256'] == digest(runner.RUN / runner.LOCK)
                and lock['registration_sha256'] == digest(runner.REG)
                and lock['repair_registration_sha256'] == digest(REGISTRATION)
                and lock['authorization_sha256'] == digest(authorization)
                and lock['contact_sha256'] == contacts and lock['evaluation_sha256'] == digest(output)
                and lock['source_sha256'] == runner.load(runner.REG)['source_sha256']
                and set(contacts) == expected_contacts
                and auth['prediction_lock_sha256'] == digest(runner.RUN / runner.LOCK)
                and auth['registration_sha256'] == digest(runner.REG)
                and auth['repair_registration_sha256'] == digest(REGISTRATION)
                and auth['scoring_contract'] == runner.load(runner.REG)['scoring'],
                'Repaired scoring artifacts or their registration changed')
        require(load(output) == evaluate(record_contacts=False), 'Independent scoring replay differs')
        print(f'FOUR_ARM_REPAIRED_EVALUATION_REPLAY_VERIFIED: {digest(output)}', flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    main()
