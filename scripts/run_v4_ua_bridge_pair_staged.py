"""Run and independently verify the registered UA/UAB paired predictions.

The preregistered runner remains unchanged. This post-generation adapter binds
its own hash into the prediction registration before any worker is launched.
It never opens truth or performs scoring.
"""

import argparse
import os
from pathlib import Path
import re

import run_v4_ua_bridge_pair as pair
import v4_ua_bridge_pair_generation as generation
from v4_candidate_artifacts import digest, load, require


SELF = Path(__file__).resolve()
VERIFY_KIND = 'ua_bridge_pair_readonly_prediction_verification_v1'


def _preflight_and_generation(exp):
    """Replay all presampling and generation evidence without opening labels."""
    smoke_reg, smoke_manifest = pair._smoke_manifest(exp)
    preflight = pair._preflight_value(exp, smoke_reg, smoke_manifest)
    require(pair._matches(pair.PRECHECK, preflight), 'Engineering preflight differs from replay')
    presampling = pair._registration_value(exp, preflight)
    pair._validate_registration(presampling)
    pins = {
        pair.GEN_CHECK.name: presampling['engineering_generation_sha256'],
        pair.PRECHECK.name: presampling['engineering_preflight_sha256'],
        pair.PRESAMPLING.name: digest(pair.PRESAMPLING),
    }
    generation_registration = pair._read(pair.RUN / generation.GEN_REG)
    _, expected = generation._inputs(generation_registration['screen'], experiment=exp, preflight=pins)
    receipt = generation._generation_state(expected)
    require(receipt is not None and not os.path.lexists(generation.STAGE), 'Generation is not complete')
    return presampling, receipt


def registration(exp):
    """Reconstruct the prediction registration from previously committed inputs."""
    require(SELF == pair.ROOT / 'scripts/run_v4_ua_bridge_pair_staged.py', 'Unexpected adapter location')
    presampling, receipt = _preflight_and_generation(exp)
    scenes = pair._read(pair.DATA / 'public_roster.json')
    require(isinstance(scenes, list) and len(scenes) == len(pair.SLOTS), 'Incorrect scene count')
    require(all(set(scene) == {'opaque_id', 'n', 'index', 'baseline_km'} for scene in scenes)
            and [tuple(scene[key] for key in ('n', 'index', 'baseline_km')) for scene in scenes] == list(pair.SLOTS),
            'Scene roster differs from registered slots')
    ids = [scene['opaque_id'] for scene in scenes]
    require(len(ids) == len(set(ids)) and all(re.fullmatch(r'S[0-9]{4}', sid) for sid in ids),
            'Invalid anonymous scene identifiers')
    require(presampling['experiment_contract_sha256'] == pair._sha(exp), 'Presampling contract differs')
    return {
        **pair._base_registration(pair.ID, exp, scenes),
        'generation_registration_sha256': digest(pair.RUN / generation.GEN_REG),
        'generation_receipt_sha256': digest(pair.RUN / generation.GEN_RECEIPT),
        'generation_qa_sha256': receipt['generation_qa_sha256'],
        'public_roster_sha256': receipt['public_roster_sha256'],
        'public_manifest_sha256': receipt['anonymous_manifest_sha256'],
        'presampling_sha256': digest(pair.PRESAMPLING),
        'prediction_adapter_sha256': digest(SELF),
        'scoring': dict(exp['scoring']),
    }


def checked_registration(exp):
    reg = registration(exp)
    require(pair._matches(pair.REG, reg), 'Prediction registration differs from replay')
    return reg


def predict(exp):
    generation.require_host(writer=True)
    with generation.batch_guard(pair.RUN, write=True):
        exp = pair._checked_experiment(exp)
        if not os.path.lexists(pair.REG):
            # Enforce the original boundary before the first prediction artifact.
            pair._verify_presampling_registration(exp, generation_started=True)
            require(not os.path.lexists(pair.PRED) and not os.path.lexists(pair.SCORE),
                    'Prediction or scoring exists without registration')
            reg = registration(exp)
            pair._publish_bytes(pair.REG, pair._bytes(reg))
        else:
            reg = checked_registration(exp)
        require(not os.path.lexists(pair.SCORE), 'Scoring exists during prediction')
        pair.affine.old.runner._host_resources(exp['max_parallel_tasks'])
        manifest = pair._fresh_manifest(reg)
        lock, _ = pair._publish_predictions(pair.PRED, reg, manifest, data=pair.DATA, public=pair.PUBLIC)
        require(lock['terminal_rows'] == 32 and lock['truth_opened'] is False,
                'Unexpected prediction lock')
        print('UA_BRIDGE_PAIR_PREDICTIONS_LOCKED', digest(pair.PRED / pair.LOCK), flush=True)


def verify(exp):
    """Replay the prediction lock without writing or reading truth."""
    generation.require_host()
    with generation.batch_guard(pair.RUN, write=False):
        exp = pair._checked_experiment(exp)
        reg = checked_registration(exp)
        manifest = pair._fresh_manifest(reg)
        lock, receipts = pair._verify_lock(pair.PRED, reg, manifest, data=pair.DATA, public=pair.PUBLIC)
        require(lock['kind'] == pair.LOCK_KIND and lock['terminal_rows'] == 32
                and lock['truth_opened'] is False and lock['output_policy'] == 'candidate_only',
                'Unexpected locked prediction set')
        report = {
            'kind': VERIFY_KIND,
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
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('predict', 'verify'))
    args = parser.parse_args()
    exp = pair.execution_contract()
    pair.affine.formal_unchanged()
    if args.step == 'predict':
        predict(exp)
    else:
        print(pair._bytes(verify(exp)).decode(), end='', flush=True)
    pair.affine.formal_unchanged()


if __name__ == '__main__':
    os.umask(0o077)
    main()
