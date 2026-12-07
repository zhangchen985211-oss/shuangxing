"""Freeze a scoring-only execution erratum after the immutable public prediction lock."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import audit_v4_c_ua_generated_roster_current_v4_20261201 as corrected_catalog
import run_v4_c_ua_independent_replication_scoring_v4_20261201 as scoring
import run_v4_c_ua_independent_replication_v4_20261201 as runner
from v4_candidate_artifacts import digest, load, require

RUN = runner.RUN
AMENDMENT = RUN / 'scoring_execution_amendment.json'
SIDECAR = RUN / 'scoring_execution_amendment.sha256'
DOC = runner.ROOT / 'docs/审查附件/v4_C_UA生成后目录名审计勘误_评分执行勘误_v1.0.md'
WRAPPER = runner.ROOT / 'scripts/run_v4_c_ua_independent_replication_v4_scoring_amendment_20261201.py'
HELPER = runner.ROOT / 'scripts/run_v4_c_ua_independent_replication_v4_scoring_verify_helper_20261201.py'
AUDITOR = runner.ROOT / 'scripts/audit_v4_c_ua_generated_roster_current_v4_20261201.py'
VERIFIER = runner.ROOT / 'scripts/verify_v4_c_ua_independent_prediction_lock_after_audit_erratum_20261201.py'
VERIFY_LOG = runner.ROOT / 'runs/logs/v4_c_ua_independent_replication_v4_prediction_lock_verification_20261201.log'
LOCK_SHA = '10dac9d842cbf9b1bed67287a54a5114e85fd81087aad58af28516969588e835'
PRED_REG_SHA = 'edd5b3702f6a10616bb0c872e317d9a736213550d62bf88db4db2029037ad3a1'
PRECHECK_SHA = '62b2718d6977e52bc5e3893c3e906f831c67248d4b732f2471742fab329f940f'
PRESAMPLING_SHA = 'c97ed95503ebcb615bb0a879a03c27b882a2d4f90ebee33c81714091317d1fc0'
GEN_RECEIPT_SHA = 'f2702fbbfc8cbdb989508ee6324293f200bc858afe3b77796507e0eb78ee2a88'
LINEAGE_SHA = '5c65a4734b6ba5e1f2c4e53b89a5abe3cd348d63c8d04b0050ef01ff7fe2bea5'
PRED_AMENDMENT_SHA = '754ec0087259ae805046999b18fb6b35f00d145e23c02fabb9ec796cb95b0463'


def value():
    require(all(p.is_file() for p in (DOC, WRAPPER, HELPER, AUDITOR, VERIFIER, VERIFY_LOG)),
            'Missing scoring amendment source/evidence')
    require(runner.generation.PY == __import__('sys').executable
            and all(os.environ.get(k) == '1' for k in
                    ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')),
            'Scoring amendment must be verified in the registered single-thread environment')
    require(digest(runner.PRED / runner.LOCK) == LOCK_SHA and digest(runner.REG) == PRED_REG_SHA
            and digest(runner.PRECHECK) == PRECHECK_SHA and digest(runner.PRESAMPLING) == PRESAMPLING_SHA
            and digest(RUN / runner.bridge.GEN_RECEIPT) == GEN_RECEIPT_SHA
            and digest(runner.DATA / 'private/lineage.json') == LINEAGE_SHA,
            'Frozen prediction/generation artifacts differ')
    require(not runner.SCORE.exists(), 'Scoring artifacts already exist; amendment must precede authorization')
    verify_text = VERIFY_LOG.read_text('utf-8')
    require('PASS_PREDICTION_LOCK_VERIFIED_READ_ONLY' in verify_text
            and 'truth_contents_read' in verify_text and 'false' in verify_text.lower(),
            'Read-only verification log does not prove the truth-free lock gate')

    # This updated audit retains the exact registered 508-family summary while accepting
    # the already-locked prediction directory and the later scoring directory.
    catalog_summary = corrected_catalog.audit()
    require(catalog_summary == runner._protocol_record()['catalog_audit'],
            'Current corrected audit differs from the frozen baseline catalog record')
    runner.catalog.audit = corrected_catalog.audit
    with runner.staged_runner():
        exp = runner._checked_experiment(runner.execution_contract())
        pre = load(runner.PRECHECK)
        require(runner.artifacts._sha(exp) == pre['experiment_contract_sha256'],
                'Scoring amendment changed the frozen experiment contract')
        checked, pins, checked_preflight = runner._verified_presampling(exp)
        require(runner.artifacts._bytes(checked) == runner.artifacts._bytes(exp)
                and pins == {'engineering_preflight.json': PRECHECK_SHA,
                             'presampling_registration.json': PRESAMPLING_SHA}
                and runner.artifacts._sha(checked_preflight) == runner.artifacts._sha(pre),
                'Original presampling/preflight contract does not rebuild')
        reg, lock, receipts, verification = runner.locked(exp)
        require(digest(runner.PRED / runner.LOCK) == LOCK_SHA
                and verification['prediction_lock_sha256'] == LOCK_SHA,
                'Locked prediction run differs')
        require(verification['truth_opened'] is False and verification['tasks'] == 64,
                'Prediction verification opened truth or has incomplete terminal rows')
    return {
        'kind': 'v4_c_ua_scoring_execution_amendment_v1',
        'registered_on': '2026-12-01',
        'batch_id': runner.ID,
        'scope': 'score_authorization_initial_evaluation_and_independent_replay_only',
        'prediction_lock_sha256': LOCK_SHA,
        'prediction_registration_sha256': PRED_REG_SHA,
        'read_only_verification_log_sha256': digest(VERIFY_LOG),
        'read_only_verifier_sha256': digest(VERIFIER),
        'original_scoring_adapter_sha256': digest(runner.ROOT / runner.SCORER),
        'score_reduction_contract': exp['scoring'],
        'solver_jobs': exp['jobs'],
        'resources': exp['resources'],
        'experiment_contract_sha256': runner.artifacts._sha(exp),
        'engineering_preflight_sha256': PRECHECK_SHA,
        'presampling_registration_sha256': PRESAMPLING_SHA,
        'generation_receipt_sha256': GEN_RECEIPT_SHA,
        'lineage_sha256': LINEAGE_SHA,
        'prediction_execution_amendment_sha256': PRED_AMENDMENT_SHA,
        'original_catalog_audit_sha256': digest(runner.ROOT / runner.CATALOG_AUDIT),
        'post_prediction_catalog_auditor_sha256': digest(AUDITOR),
        'scoring_verification_helper_sha256': digest(HELPER),
        'scoring_runtime_wrapper_sha256': digest(WRAPPER),
        'amendment_document_sha256': digest(DOC),
        'registrar_sha256': digest(Path(__file__).resolve()),
        'truth_contents_read_before_authorization': False,
        'formal_scoring_authorized': False,
        'truth_files_content_parsed_before_score': False,
        'formal_select_check_test_modified': False,
        'output_policy': 'candidate_only',
        'required_before_label_access': [
            'verify this amendment and the immutable prediction lock',
            'authorize scoring only from the verified lock and frozen truth metadata manifest',
            'write per-scene pre-access authorization receipts before opening each truth archive',
            'leave formal truth and select/check/test paths untouched',
        ],
        'required_after_initial_score': [
            'seal and freeze initial evaluation bytes before replay',
            'replay independently and require byte-identical evaluation',
            'do not tune or replace any family based on the result',
        ],
    }


def encode(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + '\n').encode('utf-8')


def write_exclusive(path, data):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0), 0o600)
    try:
        with os.fdopen(fd, 'wb', closefd=False) as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
    finally:
        os.close(fd)


def register():
    require(not os.path.lexists(AMENDMENT) and not os.path.lexists(SIDECAR),
            'Scoring amendment already exists; never overwrite')
    data = encode(value())
    write_exclusive(AMENDMENT, data)
    sha = hashlib.sha256(data).hexdigest()
    write_exclusive(SIDECAR, f'{sha}  scoring_execution_amendment.json\n'.encode('ascii'))
    fd = os.open(RUN, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return sha


def verify():
    require(AMENDMENT.is_file() and SIDECAR.is_file(), 'Scoring amendment is not registered')
    raw = AMENDMENT.read_bytes()
    saved = json.loads(raw)
    require(raw == encode(saved) and saved == value(), 'Scoring amendment differs from rebuilt evidence')
    require(SIDECAR.read_text('ascii') == f'{hashlib.sha256(raw).hexdigest()}  scoring_execution_amendment.json\n',
            'Scoring amendment sidecar digest differs')
    return hashlib.sha256(raw).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('register', 'verify'))
    step = parser.parse_args(argv).step
    sha = register() if step == 'register' else verify()
    print(json.dumps({'status': 'SCORING_AMENDMENT_REGISTERED_NOT_YET_AUTHORIZED'
                      if step == 'register' else 'SCORING_AMENDMENT_VERIFIED_NOT_YET_AUTHORIZED',
                      'amendment_sha256': sha}, sort_keys=True))


if __name__ == '__main__':
    main()
