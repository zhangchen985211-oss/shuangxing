"""Freeze the G28 development protocol without sampling or running predictors."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/20261130_v4_c_ua_gap_validation_v1'
DATA = ROOT / 'data/v4_fresh_dev/v4_c_ua_gap_validation_v1'
PROTOCOL = ROOT / 'docs/审查附件/v4_C_UA_gap阈值独立开发验证协议_v1.0.md'
ENTRY = Path(__file__).resolve()
REGISTRATION = RUN / 'registration.json'
REGISTRATION_SHA = RUN / 'registration.sha256'

PINS = {
    'docs/审查附件/v4端到端C与UA配对开发协议_v1.0.md':
        'd9f0ed5b3af3482bf3a38e8540b07b779aacb4f2b6459ac14ea08a3e7f1fe882',
    'runs/v4_c_ua_pair_v1/presampling_registration.json':
        '96776b52977304fffd6431808ef5b2c24ba27bed8d5c18cfbcb8e9ba10efe470',
    'runs/v4_c_ua_pair_v1/generation_receipt.json':
        '1be771b20a3bba66a246b2012ebd2cb3dc70c04fa6333ac98ff7532be1267e43',
    'runs/v4_c_ua_pair_v1/predictions/predictions_frozen.json':
        'c9e59827b3bb1081788f330b7e1b165249212a3f8da2ab517c04442646a8d1cf',
    'runs/v4_c_ua_pair_v1/scoring/evaluation_replay.json':
        '55f913bb8494a81092eb6d643ed68718ac35ceac3a296d51a7e3681f03a16b83',
    'runs/v4_c_ua_pair_v1/scoring/summary.json':
        '79691d8036f0b208b6835d34f584e1ae586e3c5cfb2d597be3a811fff670a33f',
    'runs/20261130_v4_c_ua_gap_shadow_v1/registration.json':
        '23888e2b79fb2b0cb35ff1ad0d4be507f8d93249469c8e0ac2071749293819f5',
    'runs/20261130_v4_c_ua_gap_shadow_v1/result.json':
        '0d47704c8adb8e300dc9299fa8fb848829307e0c47054903ee4b0928363ea3b4',
    'runs/20261130_v4_c_ua_gap_shadow_v1/manifest.json':
        '0effb5d42b8c5962f1d5f93f3897936414ffdf87bd2498ee4045f56fa5511d0b',
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_json(relative_path):
    path = ROOT / relative_path
    require(path.resolve() == path and path.is_file(), f'Invalid evidence path: {relative_path}')
    require(sha256(path) == PINS[relative_path], f'Evidence hash changed: {relative_path}')
    return json.loads(path.read_bytes())


def inspect_evidence(*, allow_registered_output=False):
    prior_protocol = ROOT / 'docs/审查附件/v4端到端C与UA配对开发协议_v1.0.md'
    presampling = checked_json('runs/v4_c_ua_pair_v1/presampling_registration.json')
    generation = checked_json('runs/v4_c_ua_pair_v1/generation_receipt.json')
    prediction_lock = checked_json('runs/v4_c_ua_pair_v1/predictions/predictions_frozen.json')
    replay = checked_json('runs/v4_c_ua_pair_v1/scoring/evaluation_replay.json')
    summary = checked_json('runs/v4_c_ua_pair_v1/scoring/summary.json')
    shadow_registration = checked_json('runs/20261130_v4_c_ua_gap_shadow_v1/registration.json')
    shadow = checked_json('runs/20261130_v4_c_ua_gap_shadow_v1/result.json')
    manifest = checked_json('runs/20261130_v4_c_ua_gap_shadow_v1/manifest.json')

    require(sha256(prior_protocol) == PINS['docs/审查附件/v4端到端C与UA配对开发协议_v1.0.md'],
            'Prior protocol hash changed')
    require(presampling['execution_contract']['batch_id'] == 'v4_c_ua_pair_v1'
            and presampling['execution_contract']['families'] == 32,
            'Unexpected source batch contract')
    require(generation['batch_id'] == 'v4_c_ua_pair_v1' and generation['families'] == 32
            and generation['dedup']['known_families'] == 444
            and generation['dedup']['new_families'] == 32,
            'Source generation receipt differs from the expected exclusion base')
    require(prediction_lock['terminal_rows'] == 64 and prediction_lock['truth_opened'] is False,
            'Source prediction lock is incomplete or truth-contaminated')
    require(replay['replayed_equal'] is True and replay['paired_runs_verified'] == 64,
            'Source score replay is not verified')
    require(summary['paired']['decision'] == 'STOP_END_TO_END_UA_REPLACEMENT',
            'Frozen source decision differs')
    require(shadow_registration['threshold'] == 28.0
            and shadow['threshold'] == 28.0
            and shadow['scope'] == 'posthoc_shadow_rescoring_only_not_independent_validation'
            and shadow['threshold_rule'] == 'shadow-refuse a locked UA candidate iff top2_gap < threshold; no solver rerun'
            and manifest['registration_sha256'] == PINS['runs/20261130_v4_c_ua_gap_shadow_v1/registration.json']
            and manifest['result_sha256'] == PINS['runs/20261130_v4_c_ua_gap_shadow_v1/result.json'],
            'G28 proposal is not bound to the expected post-hoc evidence')
    require(not os.path.lexists(DATA), 'Refuse to register over existing experiment data')
    if os.path.lexists(RUN):
        require(allow_registered_output or
                (RUN.is_dir() and not RUN.is_symlink() and stat.S_IMODE(RUN.stat().st_mode) == 0o700
                 and not any(RUN.iterdir())), 'Refuse to register over existing experiment artifacts')

    return {
        **PINS,
        'docs/审查附件/v4_C_UA_gap阈值独立开发验证协议_v1.0.md': sha256(PROTOCOL),
    }


def registration_value(evidence_sha256):
    slots = [
        {'n': n, 'index': index, 'baseline_km': 0.3 if index < 8 else 3.0}
        for n in (6, 8)
        for index in range(16)
    ]
    return {
        'kind': 'v4_c_ua_gap_independent_development_protocol_registration_v1',
        'local_date': '2026-11-30',
        'timezone': 'Asia/Shanghai',
        'batch_id': 'v4_c_ua_gap_validation_v1',
        'namespace': 'shuangxing/v4/fresh-dev/c-ua-gap-validation/v1',
        'status': 'PROTOCOL_REGISTERED_NOT_READY_TO_SAMPLE',
        'scope': 'synthetic_development_candidate_only',
        'threshold_rule': {
            'field': 'UA.prediction.top2_gap',
            'operator': '<',
            'threshold': 28.0,
            'unit': 'raw objective difference; uncalibrated',
            'solver_rerun': False,
            'candidate_missing_or_invalid_gap': 'integrity_failure_before_scoring',
        },
        'design': {
            'families': 32,
            'slots': slots,
            'families_per_n_baseline_km': {
                '6': {'0.3': 8, '3.0': 8},
                '8': {'0.3': 8, '3.0': 8},
            },
            'replacement_or_enrichment': False,
            'arms': ['C', 'UA'],
            'paired_prediction_tasks': 64,
            'derived_scoring_view': 'UA_G28',
            'minimum_prior_exclusion_families': 476,
            'unknown_history_excluded': False,
        },
        'primary_contrast': {
            'left': 'C',
            'right': 'UA_G28',
            'scene_denominator': 'all_32_registered_families_including_refusals_and_failures',
            'refusal_edge_score': 'TP=0; FP=0; FN=all_reference_edges_in_scene',
            'pass': {
                'minimum_net_exact_scene_gain': 2,
                'maximum_loss_of_C_exact_scenes': 0,
                'minimum_net_tp_gain': 1,
                'maximum_total_fp_increase': 0,
                'maximum_per_scene_fp_increase': 0,
                'maximum_new_runtime_or_numeric_failures': 0,
                'require_shared_inputs_and_valid_prediction_and_policy_locks': True,
                'require_independent_score_replay_equal': True,
                'decision': 'RETAIN_G28_CANDIDATE_ONLY_FOR_FURTHER_DEV',
            },
            'fail_decision': 'STOP_G28_POLICY_DEV',
        },
        'secondary_contrasts': ['C_vs_UA_raw', 'UA_G28_vs_UA_raw'],
        'prohibited_after_registration': [
            'threshold_sweep_or_change_using_this_batch',
            'redraw_or_replace_registered_families',
            'rerun_same_batch_after_label_access',
            'modify_prior_prediction_or_scoring_locks',
            'formal_or_real_world_deployment_claim',
        ],
        'prior_decision_unchanged': 'STOP_END_TO_END_UA_REPLACEMENT',
        'execution_ready': False,
        'next_required_before_sampling': [
            'implement_and_freeze_new_batch_generation_and_exclusion adapter',
            'implement scoped runner and raw prediction lock',
            'implement deterministic UA_G28 policy lock before truth access',
            'add fixture tests for threshold boundaries, refusal accounting, and lock binding',
            'complete isolated engineering smoke and full known-catalog reconciliation',
            'freeze code/environment/resource/order presampling registration',
        ],
        'evidence_sha256': evidence_sha256,
        'registration_writer_sha256': sha256(ENTRY),
    }


def encode(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + '\n').encode('utf-8')


def write_exclusive(path, contents):
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0)
    fd = os.open(path, flags, 0o600)
    try:
        with os.fdopen(fd, 'wb', closefd=False) as handle:
            handle.write(contents)
            handle.flush()
            os.fsync(fd)
    finally:
        os.close(fd)


def register():
    evidence = inspect_evidence()
    payload = encode(registration_value(evidence))
    RUN.mkdir(mode=0o700, exist_ok=True)
    write_exclusive(REGISTRATION, payload)
    digest = hashlib.sha256(payload).hexdigest()
    write_exclusive(REGISTRATION_SHA, f'{digest}  registration.json\n'.encode('ascii'))
    dir_fd = os.open(RUN, os.O_RDONLY | os.O_DIRECTORY | getattr(os, 'O_NOFOLLOW', 0))
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)
    return digest


def verify():
    require(RUN.is_dir() and not RUN.is_symlink(), 'Missing canonical registration directory')
    require(stat.S_IMODE(RUN.stat().st_mode) == 0o700, 'Registration directory permissions differ')
    evidence = inspect_evidence(allow_registered_output=True)
    raw = REGISTRATION.read_bytes()
    saved = json.loads(raw)
    require(raw == encode(saved), 'Registration JSON is not canonical')
    require(saved == registration_value(evidence), 'Registration differs from the frozen protocol/evidence')
    require(REGISTRATION_SHA.read_text('ascii') == f'{hashlib.sha256(raw).hexdigest()}  registration.json\n',
            'Registration sidecar digest differs')
    require(not os.path.lexists(DATA), 'Sampling data exists before execution preflight')
    return hashlib.sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('register', 'verify'))
    step = parser.parse_args().step
    os.umask(0o077)
    result = register() if step == 'register' else verify()
    print(json.dumps({'status': 'PROTOCOL_REGISTERED_NOT_READY_TO_SAMPLE' if step == 'register'
                      else 'REGISTRATION_VERIFIED_NOT_READY_TO_SAMPLE',
                      'registration_sha256': result}, sort_keys=True))


if __name__ == '__main__':
    main()
