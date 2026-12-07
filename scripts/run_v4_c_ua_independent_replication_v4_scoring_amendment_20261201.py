"""Run only the amended, registered scoring steps for the already prediction-locked v4 batch."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import audit_v4_c_ua_generated_roster_current_v4_20261201 as corrected_catalog
import run_v4_c_ua_independent_replication_scoring_v4_20261201 as scoring
import run_v4_c_ua_independent_replication_v4_20261201 as runner
from v4_candidate_artifacts import digest, load, require

AMENDMENT = runner.RUN / 'scoring_execution_amendment.json'
AMENDMENT_SHA = runner.RUN / 'scoring_execution_amendment.sha256'
HELPER = 'scripts/run_v4_c_ua_independent_replication_v4_scoring_verify_helper_20261201.py'
WRAPPER = 'scripts/run_v4_c_ua_independent_replication_v4_scoring_amendment_20261201.py'
AMENDMENT_KIND = 'v4_c_ua_scoring_execution_amendment_v1'
_ORIGINAL_RUN = subprocess.run


def _check_amendment():
    require(runner.bridge.regular_artifact(AMENDMENT) and runner.bridge.regular_artifact(AMENDMENT_SHA),
            'Missing frozen scoring execution amendment')
    raw = AMENDMENT.read_bytes()
    actual = digest(AMENDMENT)
    require(AMENDMENT_SHA.read_text('ascii') == f'{actual}  scoring_execution_amendment.json\n',
            'Scoring amendment sidecar differs')
    saved = load(AMENDMENT)
    require(saved['kind'] == AMENDMENT_KIND and saved['batch_id'] == runner.ID
            and saved['truth_contents_read_before_authorization'] is False
            and saved['formal_scoring_authorized'] is False,
            'Unexpected scoring amendment scope')
    return saved


def _bind_catalog():
    rebuilt = corrected_catalog.audit()
    require(rebuilt == runner._protocol_record()['catalog_audit'],
            'Post-prediction catalog audit differs from frozen 508-family summary')
    candidate = corrected_catalog.candidate_summary()
    require(candidate['batch_id'] == runner.ID and candidate['solver_invoked'] is False
            and candidate['scoring_authorized'] is False and candidate['release_authorized'] is False,
            'Generated roster state differs before scoring authorization')
    runner.catalog.audit = corrected_catalog.audit


def verify_pre_score():
    amendment = _check_amendment()
    _bind_catalog()
    lock_path = runner.PRED / runner.LOCK
    require(digest(lock_path) == amendment['prediction_lock_sha256']
            and digest(runner.REG) == amendment['prediction_registration_sha256'],
            'Prediction registration/lock differs from scoring amendment')
    require(not runner.SCORE.exists(), 'Scoring output exists before authorization')
    with runner.staged_runner():
        exp = runner._checked_experiment(runner.execution_contract())
        require(runner.artifacts._sha(exp) == amendment['experiment_contract_sha256'],
                'Experiment contract changed before score authorization')
        verified, pins, preflight = runner._verified_presampling(exp)
        require(runner.artifacts._bytes(verified) == runner.artifacts._bytes(exp)
                and pins['engineering_preflight.json'] == amendment['engineering_preflight_sha256']
                and pins['presampling_registration.json'] == amendment['presampling_registration_sha256'],
                'Original preflight/presampling registration differs')
    return {'status': 'PASS_SCORE_GATE_PRECHECK_NO_LABEL_CONTENTS_READ',
            'batch_id': runner.ID, 'prediction_lock_sha256': digest(lock_path),
            'prediction_registration_sha256': digest(runner.REG),
            'scoring_directory_absent': True, 'truth_contents_read': False}


def _patched_subprocess_run(command, *args, **kwargs):
    expected = [runner.generation.PY, '-B', '-u', str(runner.ROOT / runner.ENTRY), 'verify']
    if isinstance(command, (list, tuple)) and list(command) == expected:
        replacement = [runner.generation.PY, '-B', '-u', str(runner.ROOT / HELPER)]
        return _ORIGINAL_RUN(replacement, *args, **kwargs)
    return _ORIGINAL_RUN(command, *args, **kwargs)


def run_step(step):
    require(step in ('authorize', 'score', 'replay'), 'Unknown scoring step')
    runner.generation.require_host(writer=True)
    _check_amendment()
    _bind_catalog()
    verify_pre_score() if step == 'authorize' else None
    previous_subprocess = scoring.previous.subprocess.run
    scoring.previous.subprocess.run = _patched_subprocess_run
    old_argv = sys.argv
    try:
        with runner.patched_bridge_guard(), scoring.scoring_scope():
            sys.argv = [scoring.trial.SCORER, step]
            scoring.previous.main()
    finally:
        sys.argv = old_argv
        scoring.previous.subprocess.run = previous_subprocess


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('check', 'authorize', 'score', 'replay'))
    step = parser.parse_args(argv).step
    if step == 'check':
        print(json.dumps(verify_pre_score(), sort_keys=True, indent=2))
    else:
        run_step(step)


if __name__ == '__main__':
    main()
