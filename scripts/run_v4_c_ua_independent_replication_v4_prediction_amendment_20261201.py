"""Versioned, prediction-only wrapper for the frozen v4 batch after a catalog path-name erratum."""

import argparse
import json
import os
import sys

import audit_v4_c_ua_generated_roster_v4_20261201 as corrected_catalog
import run_v4_c_ua_independent_replication_v4_20261201 as runner
from v4_candidate_artifacts import digest, load, require

AMENDMENT = runner.RUN / 'prediction_execution_amendment.json'
AMENDMENT_SHA = runner.RUN / 'prediction_execution_amendment.sha256'
AMENDMENT_KIND = 'v4_c_ua_prediction_execution_amendment_v1'


def _bind_corrected_catalog():
    rebuilt = corrected_catalog.audit()
    protocol = runner._protocol_record()
    require(rebuilt == protocol['catalog_audit'],
            'Corrected catalog audit does not reproduce the frozen 508-family summary')
    candidate = corrected_catalog.candidate_summary()
    require(candidate['batch_id'] == runner.ID and candidate['solver_invoked'] is False
            and candidate['scoring_authorized'] is False and candidate['release_authorized'] is False,
            'Generated roster is not at the prediction-only boundary')
    runner.catalog.audit = corrected_catalog.audit
    return candidate


def verify():
    require(runner.generation.PY == sys.executable, 'Use the registered Python environment')
    require(all(os.environ.get(k) == '1' for k in
                ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')),
            'Use the registered single-thread numerical environment')
    require(all(runner.bridge.regular_artifact(p) for p in (AMENDMENT, AMENDMENT_SHA)),
            'Missing prediction-only amendment registration')
    amendment_hash = digest(AMENDMENT)
    require(AMENDMENT_SHA.read_text('ascii') == f'{amendment_hash}  prediction_execution_amendment.json\n',
            'Prediction amendment sidecar differs')
    amendment = load(AMENDMENT)
    require(amendment['kind'] == AMENDMENT_KIND and amendment['batch_id'] == runner.ID
            and amendment['prediction_only'] is True and amendment['scoring_authorized'] is False,
            'Unexpected prediction amendment record')

    candidate = _bind_corrected_catalog()
    with runner.staged_runner():
        exp = runner._checked_experiment(runner.execution_contract())
        require(runner.artifacts._sha(exp) == amendment['experiment_contract_sha256'],
                'Execution contract differs from the frozen preflight/amendment')
        preflight = runner._verified_preflight(exp)
        verified, pins, checked_preflight = runner._verified_presampling(exp)
        require(runner.artifacts._bytes(verified) == runner.artifacts._bytes(exp)
                and pins['engineering_preflight.json'] == amendment['engineering_preflight_sha256']
                and pins['presampling_registration.json'] == amendment['presampling_registration_sha256']
                and runner.artifacts._sha(checked_preflight) == runner.artifacts._sha(preflight),
                'Frozen preflight/presampling verification differs')
        generation_registration = load(runner.RUN / runner.bridge.GEN_REG)
        receipt = runner.generation._state(generation_registration)
        require(receipt is not None and digest(runner.RUN / runner.bridge.GEN_RECEIPT)
                == amendment['generation_receipt_sha256']
                and receipt['lineage_sha256'] == amendment['lineage_sha256'],
                'Generated roster differs from the amendment-pinned receipt')
        require(not any(os.path.lexists(p) for p in (runner.PRED, runner.REG, runner.SCORE)),
                'Prediction/scoring output exists before amended verification')
    return {'status': 'PASS_PREDICTION_ONLY_AMENDMENT_VERIFIED',
            'batch_id': runner.ID, 'candidate': candidate,
            'experiment_contract_sha256': amendment['experiment_contract_sha256'],
            'presampling_registration_sha256': amendment['presampling_registration_sha256'],
            'generation_receipt_sha256': amendment['generation_receipt_sha256'],
            'truth_contents_read': False, 'prediction_artifacts_created': False}


def predict():
    before = verify()
    require(not before['prediction_artifacts_created'], 'Predictions already exist; refusing rerun')
    _bind_corrected_catalog()
    runner.main(['predict'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('verify', 'predict'))
    step = parser.parse_args(argv).step
    if step == 'verify':
        print(json.dumps(verify(), sort_keys=True, indent=2))
    else:
        runner.generation.require_host(writer=True)
        predict()


if __name__ == '__main__':
    main()
