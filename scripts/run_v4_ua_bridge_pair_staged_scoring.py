"""Score and independently reproduce the locked synthetic UA/UAB benchmark."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess

from dualstar.io.v4_reader import read_public_sequence
import run_v4_fresh_dev_arms_scoring_20261123 as metrics
import run_v4_ua_bridge_pair as pair
import run_v4_ua_bridge_pair_staged as staged
import v4_ua_bridge_pair_generation as generation
import v4_ua_bridge_pair_scoring as scoring
from v4_candidate_artifacts import digest, require


SELF = Path(__file__).resolve()
VERIFY = 'prediction_verification.json'
AUTH = 'score_authorization.json'
EVALUATION = 'initial_evaluation.json'
SEAL = 'evaluation_lock.json'
REPLAY = 'evaluation_replay.json'
SUMMARY = 'summary.json'
# Include the evaluator sources even if already covered by the prediction contract.
SCORE_SOURCES = (
    'scripts/run_v4_ua_bridge_pair_staged_scoring.py',
    'scripts/run_v4_ua_bridge_pair_staged.py',
    'scripts/v4_ua_bridge_pair_scoring.py',
    'scripts/v4_static_pose_append_scoring_20261126.py',
    'scripts/score_v4_static_pose_dev_20261126.py',
    'scripts/run_v4_fresh_dev_arms_scoring_20261123.py',
    'scripts/audit_v4_fresh_dev_arms_20261123.py',
    'scripts/v4_1_full_dev_worker.py',
    'scripts/v4_1_dev_evaluate.py',
    'scripts/v4_1_g1_entry_qa.py',
    'scripts/v4_fresh_dev_arm_scoring.py',
    'scripts/v4_candidate_artifacts.py',
    'dualstar_assoc/dualstar/evaluation/v4_candidate_metrics.py',
    'dualstar_assoc/dualstar/evaluation/metrics.py',
    'dualstar_assoc/dualstar/io/v4_reader.py',
)


def _save(path, value):
    pair._publish_bytes(path, pair._bytes(value))


def _locked(exp):
    reg = staged.checked_registration(exp)
    manifest = pair._fresh_manifest(reg)
    lock, receipts = pair._verify_lock(pair.PRED, reg, manifest, data=pair.DATA, public=pair.PUBLIC)
    require(lock['kind'] == pair.LOCK_KIND and lock['terminal_rows'] == 2 * len(pair.SLOTS)
            and lock['truth_opened'] is False and lock['output_policy'] == 'candidate_only',
            'Expected a complete, public-only candidate prediction lock')
    verification = {
        'kind': staged.VERIFY_KIND,
        'prediction_registration_sha256': digest(pair.REG),
        'prediction_lock_sha256': digest(pair.PRED / pair.LOCK),
        'presampling_sha256': reg['presampling_sha256'],
        'generation_receipt_sha256': reg['generation_receipt_sha256'],
        'prediction_adapter_sha256': reg['prediction_adapter_sha256'],
        'families': len(reg['roster']),
        'tasks': sum(len(receipts[arm]) for arm in pair.ARMS),
        'truth_opened': False,
        'output_policy': 'candidate_only',
    }
    return reg, lock, receipts, verification


def _independent_verify():
    entry = pair.ROOT / 'scripts/run_v4_ua_bridge_pair_staged.py'
    result = subprocess.run([generation.PY, '-B', '-u', str(entry), 'verify'], cwd=pair.ROOT,
                            stdout=subprocess.PIPE, check=True)
    return result.stdout


def _truth_manifest(reg):
    """Validate label *metadata* only. Access to archive bytes is logged per scene."""
    qa_path = pair.DATA / 'private/generation_qa.json'
    require(generation.regular_artifact(qa_path), 'Invalid generation QA artifact')
    raw = qa_path.read_bytes()
    require(sha256(raw).hexdigest() == reg['generation_qa_sha256'], 'Generation QA pin changed')
    qa = json.loads(raw)
    label_root = pair.DATA / 'payload/private_truth'
    require(qa['registration_sha256'] == reg['generation_registration_sha256']
            and pair._names(label_root) == set(reg['roster']), 'Truth roster differs from registered generation')
    files = {key: pin for key, pin in qa['payload_files'].items() if key.startswith('private_truth/')}
    expected = {f'private_truth/{sid}/{side}_truth.npz' for sid in reg['roster'] for side in ('A', 'B')}
    require(set(files) == expected and all(isinstance(pin, str) and re.fullmatch(r'[0-9a-f]{64}', pin)
                                           for pin in files.values()), 'Incomplete or invalid truth manifest')
    for sid in reg['roster']:
        require(pair._names(label_root / sid) == {'A_truth.npz', 'B_truth.npz'}
                and all(generation.regular_artifact(label_root / sid / f'{side}_truth.npz') for side in ('A', 'B')),
                f'Unexpected truth directory entries for {sid}')
    return files


def _authorization(reg, verification, files):
    require(SELF == pair.ROOT / SCORE_SOURCES[0], 'Unexpected scoring adapter location')
    return {
        'kind': 'ua_bridge_pair_locked_synthetic_scoring_v1',
        'batch_id': pair.ID,
        **{k: v for k, v in verification.items() if k.endswith('_sha256')},
        'prediction_verification_sha256': sha256(pair._bytes(verification)).hexdigest(),
        'experiment_contract_sha256': reg['experiment_contract_sha256'],
        'generation_qa_sha256': reg['generation_qa_sha256'],
        'public_manifest_sha256': reg['public_manifest_sha256'],
        'scoring_source_sha256': {p: digest(pair.ROOT / p) for p in SCORE_SOURCES},
        'truth_files_sha256': files,
        'roster': reg['roster'],
        'allowed_scope': 'this_verified_new_synthetic_development_batch_only',
        'formal_truth_permitted': False,
        'confirmation_authorized': False,
    }


def _register(exp, independent):
    reg, _, _, verification = _locked(exp)
    require(independent == pair._bytes(verification), 'Independent read-only prediction verification differs')
    auth = _authorization(reg, verification, _truth_manifest(reg))
    pair.SCORE.mkdir(mode=0o700)
    _save(pair.SCORE / VERIFY, verification)
    _save(pair.SCORE / AUTH, auth)
    print('UA_BRIDGE_PAIR_SCORE_AUTHORIZED', digest(pair.SCORE / AUTH), flush=True)


def _contacts(path, roster):
    expected = {f'{i:03}.json' for i in range(1, len(roster) + 1)}
    require(pair._names(path) == expected, 'Incomplete or unexpected label-access records')
    return {name: digest(path / name) for name in sorted(expected)}


def _score_rows(reg, lock, receipts, auth, phase, contact_path):
    rows = {arm: [] for arm in pair.ARMS}
    lock_path = pair.PRED / pair.LOCK
    files = auth['truth_files_sha256']
    contact_path.mkdir(mode=0o700)  # Write once. Interrupted evidence must not be overwritten.
    with generation.gen._bind(metrics.runner, DATA=pair.DATA):
        for i, scene in enumerate(reg['scenes'], 1):
            sid = scene['opaque_id']
            require(digest(lock_path) == auth['prediction_lock_sha256'], 'Prediction lock changed during scoring')
            sequence = read_public_sequence(pair.PUBLIC, sid)
            pins = {f'private_truth/{sid}/{a}_truth.npz': files[f'private_truth/{sid}/{a}_truth.npz']
                    for a in ('A', 'B')}
            _save(contact_path / f'{i:03}.json', {
                'phase': phase, 'opaque_id': sid, 'ordinal': i,
                'event': 'before_truth_archive_access',
                'authorization_sha256': digest(pair.SCORE / AUTH),
                'prediction_lock_sha256': auth['prediction_lock_sha256'],
                'truth_files_sha256': pins,
            })
            # _read_truth checks each NPZ SHA-256 before parsing and again after parsing.
            truth = metrics._read_truth(sid, scene['n'], sequence, pins)
            for arm in pair.ARMS:
                terminal, result, _ = receipts[arm][sid]
                rows[arm].append(scoring.scored_row(scene, terminal, result, sequence, reg['jobs'][arm], truth))
    require(digest(lock_path) == auth['prediction_lock_sha256'], 'Prediction lock changed during scoring')
    arms, paired = scoring.reduce_scores(rows, lock['shared_tracking_sha256'], reg['scoring'],
                                         expected_roster=reg['scenes'])
    return {
        'kind': 'ua_bridge_pair_locked_synthetic_evaluation_v1',
        'batch_id': pair.ID,
        'prediction_lock_sha256': auth['prediction_lock_sha256'],
        'authorization_sha256': digest(pair.SCORE / AUTH),
        'roster': reg['roster'],
        'output_policy': 'candidate_only',
        'confirmation_risk': None,
        'formal_results_modified': False,
        'arms': arms, 'paired': paired, 'rows': rows,
    }


def _score(exp, phase):
    expected = {AUTH, VERIFY} if phase == 'initial' else {AUTH, VERIFY, 'label_access_initial', EVALUATION, SEAL}
    require(pair._names(pair.SCORE) == expected, f'Unexpected scoring artifacts before {phase}; preserve existing evidence')
    reg, lock, receipts, verification = _locked(exp)
    require(pair._matches(pair.SCORE / VERIFY, verification), 'Missing or changed independent prediction replay')
    auth = _authorization(reg, verification, _truth_manifest(reg))
    require(pair._matches(pair.SCORE / AUTH, auth), 'Missing or changed scoring authorization')

    evaluation, seal = pair.SCORE / EVALUATION, pair.SCORE / SEAL
    initial_contacts = pair.SCORE / 'label_access_initial'
    def seal_value():
        return {'evaluation_sha256': digest(evaluation),
                'authorization_sha256': digest(pair.SCORE / AUTH),
                'prediction_lock_sha256': auth['prediction_lock_sha256'],
                'initial_contacts': _contacts(initial_contacts, reg['roster'])}

    if phase == 'replay':
        require(pair._matches(seal, seal_value()), 'Missing or changed initial evaluation lock')

    contact_path = pair.SCORE / f'label_access_{phase}'
    report = _score_rows(reg, lock, receipts, auth, phase, contact_path)
    require(pair._matches(pair.SCORE / AUTH, _authorization(reg, verification, _truth_manifest(reg))),
            'Scoring authorization changed during evaluation')
    pair.affine.formal_unchanged()
    if phase == 'initial':
        _save(evaluation, report)
        _save(seal, seal_value())
        print('UA_BRIDGE_PAIR_SCORE_LOCKED', digest(evaluation), flush=True)
    else:
        require(pair._matches(seal, seal_value()) and pair._matches(evaluation, report),
                'Independent score pass did not reproduce the exact locked evaluation bytes')
        replay = pair.SCORE / REPLAY
        _save(replay, {'replayed_equal': True, 'evaluation_sha256': digest(evaluation),
                       'evaluation_lock_sha256': digest(seal),
                       'authorization_sha256': digest(pair.SCORE / AUTH),
                       'prediction_lock_sha256': auth['prediction_lock_sha256'],
                       'paired_runs_verified': 2 * len(reg['roster']),
                       'replay_contacts': _contacts(contact_path, reg['roster'])})
        summary = pair.SCORE / SUMMARY
        _save(summary, {k: v for k, v in report.items() if k != 'rows'} |
              {'evaluation_sha256': digest(evaluation), 'evaluation_replay_sha256': digest(replay)})
        print('UA_BRIDGE_PAIR_SCORE_REPLAY_VERIFIED', report['paired']['decision'], digest(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('register', 'score', 'verify'))
    args = parser.parse_args()
    generation.require_host(writer=True)
    pair.affine.formal_unchanged()
    independent = _independent_verify() if args.step == 'register' else None
    with generation.batch_guard(pair.RUN, write=True):
        exp = pair.execution_contract()
        if args.step == 'register':
            _register(exp, independent)
        else:
            _score(exp, 'initial' if args.step == 'score' else 'replay')
    pair.affine.formal_unchanged()


if __name__ == '__main__':
    os.umask(0o077)
    main()
