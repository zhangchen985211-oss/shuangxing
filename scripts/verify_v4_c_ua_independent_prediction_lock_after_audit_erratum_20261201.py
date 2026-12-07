"""Run the frozen read-only prediction-lock verifier under the registered catalog erratum."""

import hashlib
import os

import audit_v4_c_ua_generated_roster_after_prediction_v4_20261201 as corrected_catalog
import run_v4_c_ua_independent_replication_v4_20261201 as runner
from v4_candidate_artifacts import digest, load, require


def main():
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        require(os.environ.get(key) == '1', f'{key} differs from the registered runtime')
    amendment_path = runner.RUN / 'prediction_execution_amendment.json'
    sidecar = runner.RUN / 'prediction_execution_amendment.sha256'
    require(digest(amendment_path) == sidecar.read_text('ascii').split()[0],
            'Prediction amendment checksum differs')
    amendment = load(amendment_path)
    require(amendment['prediction_only'] is True and amendment['scoring_authorized'] is False
            and digest(runner.PRED / runner.LOCK) != '',
            'Prediction amendment/lock is not in the expected state')
    require(corrected_catalog.audit() == runner._protocol_record()['catalog_audit'],
            'Corrected catalog audit does not reproduce the frozen baseline')
    require((runner.PRED / runner.LOCK).is_file(), 'Prediction lock is missing')
    runner.catalog.audit = corrected_catalog.audit
    lock_path = runner.PRED / runner.LOCK
    before = digest(lock_path)
    require(not runner.SCORE.exists(), 'Scoring artifacts exist before read-only verification')
    runner.main(['verify'])
    after = digest(lock_path)
    require(after == before and not runner.SCORE.exists(),
            'Read-only prediction verification changed the lock or created scoring output')
    print({'status': 'PASS_PREDICTION_LOCK_VERIFIED_READ_ONLY', 'batch_id': runner.ID,
           'prediction_lock_sha256': after, 'terminal_rows': 64,
           'truth_contents_read': False, 'scoring_created': False})


if __name__ == '__main__':
    main()
