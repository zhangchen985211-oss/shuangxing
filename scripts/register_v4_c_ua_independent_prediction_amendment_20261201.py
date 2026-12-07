"""Register/verify a prediction-only path-name audit erratum; never scores or reads labels."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat

import audit_v4_c_ua_generated_roster_v4_20261201 as corrected_catalog
import run_v4_c_ua_independent_replication_v4_20261201 as runner
from v4_candidate_artifacts import ROOT, check_hashes, digest, load, require

RUN = runner.RUN
AMENDMENT = RUN / 'prediction_execution_amendment.json'
SIDECAR = RUN / 'prediction_execution_amendment.sha256'
DOC = ROOT / 'docs/审查附件/v4_C_UA独立复验生成后目录名审计勘误_v1.0.md'
WRAPPER = ROOT / 'scripts/run_v4_c_ua_independent_replication_v4_prediction_amendment_20261201.py'
AUDITOR = ROOT / 'scripts/audit_v4_c_ua_generated_roster_v4_20261201.py'
LAUNCHER = ROOT / 'scripts/run_v4_c_ua_independent_replication_v4_prediction_amendment_screen_20261201.sh'
PRECHECK_SHA = '62b2718d6977e52bc5e3893c3e906f831c67248d4b732f2471742fab329f940f'
PRESAMPLING_SHA = 'c97ed95503ebcb615bb0a879a03c27b882a2d4f90ebee33c81714091317d1fc0'
GENERATION_RECEIPT_SHA = 'f2702fbbfc8cbdb989508ee6324293f200bc858afe3b77796507e0eb78ee2a88'
LINEAGE_SHA = '5c65a4734b6ba5e1f2c4e53b89a5abe3cd348d63c8d04b0050ef01ff7fe2bea5'


def value():
    require(DOC.is_file() and WRAPPER.is_file() and AUDITOR.is_file() and LAUNCHER.is_file(),
            'Missing amendment documentation or execution tools')
    require(runner.generation.PY == __import__('sys').executable,
            'Use the registered Python environment')
    require(digest(runner.PRECHECK) == PRECHECK_SHA and digest(runner.PRESAMPLING) == PRESAMPLING_SHA,
            'Original v4 engineering preflight/presampling hashes differ')
    require(not runner.STAGE.exists() and not any(p.exists() for p in (runner.PRED, runner.REG, runner.SCORE)),
            'Amendment is only allowed before prediction/scoring output')

    # Replace only the false-positive path-name audit in this process. The replacement
    # independently replays every frozen historical row and the current committed receipt.
    audit_value = corrected_catalog.audit()
    require(audit_value == runner._protocol_record()['catalog_audit'],
            'Corrected directory audit does not exactly reproduce the frozen baseline audit')
    runner.catalog.audit = corrected_catalog.audit
    with runner.staged_runner():
        exp = runner._checked_experiment(runner.execution_contract())
        pre = load(runner.PRECHECK)
        require(runner.artifacts._sha(exp) == pre['experiment_contract_sha256'],
                'Corrected read-only audit changed the frozen execution contract')
        verified, pins, checked_preflight = runner._verified_presampling(exp)
        require(runner.artifacts._bytes(verified) == runner.artifacts._bytes(exp)
                and pins == {'engineering_preflight.json': PRECHECK_SHA,
                             'presampling_registration.json': PRESAMPLING_SHA}
                and runner.artifacts._sha(checked_preflight) == runner.artifacts._sha(pre),
                'Original preflight/presampling gate did not independently rebuild')
        generation_registration = load(RUN / runner.bridge.GEN_REG)
        receipt = runner.generation._state(generation_registration)
        require(receipt is not None and digest(RUN / runner.bridge.GEN_RECEIPT) == GENERATION_RECEIPT_SHA
                and receipt['lineage_sha256'] == LINEAGE_SHA and receipt['solver_invoked'] is False
                and receipt['scoring_authorized'] is False and receipt['release_authorized'] is False,
                'Committed v4 roster does not match the amendment-pinned generation state')

    return {
        'kind': 'v4_c_ua_prediction_execution_amendment_v1',
        'registered_on': '2026-12-01',
        'batch_id': runner.ID,
        'namespace': runner.NAMESPACE,
        'scope': 'prediction_and_lock_only',
        'prediction_only': True,
        'scoring_authorized': False,
        'truth_contents_read': False,
        'sample_regeneration_authorized': False,
        'formal_select_check_test_modified': False,
        'reason': 'Date-prefixed RUN directory compared with logical batch_id in frozen post-generation catalog allowlist',
        'corrected_catalog_audit_matches_frozen_summary': True,
        'experiment_contract_sha256': runner.artifacts._sha(exp),
        'engineering_preflight_sha256': PRECHECK_SHA,
        'presampling_registration_sha256': PRESAMPLING_SHA,
        'generation_receipt_sha256': GENERATION_RECEIPT_SHA,
        'lineage_sha256': LINEAGE_SHA,
        'solver_jobs': exp['jobs'],
        'resources': exp['resources'],
        'original_catalog_audit_sha256': digest(ROOT / runner.CATALOG_AUDIT),
        'corrected_read_only_auditor_sha256': digest(AUDITOR),
        'prediction_wrapper_sha256': digest(WRAPPER),
        'screen_launcher_sha256': digest(LAUNCHER),
        'amendment_document_sha256': digest(DOC),
        'registrar_sha256': digest(Path(__file__).resolve()),
        'output_policy': 'candidate_only',
        'required_before_prediction': [
            'independent catalog audit equals the frozen 508-family catalog summary',
            'execution contract SHA equals frozen engineering preflight',
            'original presampling pins rebuild exactly',
            'generation receipt/lineage verify and prediction/scoring outputs are absent',
        ],
        'required_after_prediction': [
            'freeze all 64 C/UA terminal rows and prediction lock',
            'run independent read-only prediction verification before scoring authorization',
        ],
    }


def encode(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + '\n').encode('utf-8')


def write_exclusive(path, content):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0), 0o600)
    try:
        with os.fdopen(fd, 'wb', closefd=False) as f:
            f.write(content)
            f.flush()
            os.fsync(fd)
    finally:
        os.close(fd)


def register():
    require(not os.path.lexists(AMENDMENT) and not os.path.lexists(SIDECAR),
            'Prediction amendment already exists; never overwrite')
    data = encode(value())
    write_exclusive(AMENDMENT, data)
    sha = hashlib.sha256(data).hexdigest()
    write_exclusive(SIDECAR, f'{sha}  prediction_execution_amendment.json\n'.encode('ascii'))
    fd = os.open(RUN, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return sha


def verify():
    require(AMENDMENT.is_file() and SIDECAR.is_file(), 'Prediction amendment not registered')
    raw = AMENDMENT.read_bytes()
    saved = json.loads(raw)
    require(raw == encode(saved) and saved == value(), 'Prediction amendment differs from rebuilt evidence')
    require(SIDECAR.read_text('ascii') == f'{hashlib.sha256(raw).hexdigest()}  prediction_execution_amendment.json\n',
            'Prediction amendment sidecar hash differs')
    return hashlib.sha256(raw).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('register', 'verify'))
    step = parser.parse_args(argv).step
    sha = register() if step == 'register' else verify()
    print(json.dumps({'status': 'AMENDMENT_REGISTERED_PREDICTION_ONLY_NOT_SCORED'
                      if step == 'register' else 'AMENDMENT_VERIFIED_PREDICTION_ONLY_NOT_SCORED',
                      'amendment_sha256': sha}, sort_keys=True))


if __name__ == '__main__':
    main()
