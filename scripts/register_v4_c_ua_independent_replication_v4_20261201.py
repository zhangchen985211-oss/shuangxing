"""Freeze the new-roster C/UA protocol and evidence without sampling."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat

import audit_v4_c_ua_independent_catalog_v4_20261201 as catalog
from v4_candidate_artifacts import ROOT, load, require

ID = 'v4_c_ua_independent_replication_v4'
NAMESPACE = 'shuangxing/v4/fresh-dev/c-ua-independent-replication/v4'
RUN = ROOT / 'runs/20261201_v4_c_ua_independent_replication_v4'
DATA = ROOT / 'data/v4_fresh_dev' / ID
STAGE = DATA.with_name(f'.{ID}.incomplete')
PROTOCOL = ROOT / 'docs/审查附件/v4_C_UA全流程新名册独立复验协议_v4.0.md'
ENTRY = Path(__file__).resolve()
REGISTRATION = RUN / 'registration.json'
REGISTRATION_SHA = RUN / 'registration.sha256'

PINS = {
    'docs/审查附件/v4端到端C与UA配对开发协议_v1.0.md':
        'd9f0ed5b3af3482bf3a38e8540b07b779aacb4f2b6459ac14ea08a3e7f1fe882',
    'runs/v4_c_ua_pair_v1/presampling_registration.json':
        '96776b52977304fffd6431808ef5b2c24ba27bed8d5c18cfbcb8e9ba10efe470',
    'runs/v4_c_ua_pair_v1/generation_registration.json':
        'acaa2f6cb551f477abeb4589335d90d9e53f51c930a490f56866830af94416fb',
    'runs/v4_c_ua_pair_v1/generation_receipt.json':
        '1be771b20a3bba66a246b2012ebd2cb3dc70c04fa6333ac98ff7532be1267e43',
    'runs/v4_c_ua_pair_v1/predictions/predictions_frozen.json':
        'c9e59827b3bb1081788f330b7e1b165249212a3f8da2ab517c04442646a8d1cf',
    'runs/v4_c_ua_pair_v1/scoring/evaluation_replay.json':
        '55f913bb8494a81092eb6d643ed68718ac35ceac3a296d51a7e3681f03a16b83',
    'runs/v4_c_ua_pair_v1/scoring/summary.json':
        '79691d8036f0b208b6835d34f584e1ae586e3c5cfb2d597be3a811fff670a33f',
    'runs/20261130_v4_c_ua_gap_validation_v1/registration.json':
        'deb506e077af103b1f09a1ea76910e5d66963677e614425ca3e6dde7bfdfb925',
    'runs/20261130_v4_c_ua_gap_validation_v1/presampling_registration.json':
        '404b2399580071dbee24f0d9254fae18366181a0ab62e106d492fe40a38f45c8',
    'runs/20261130_v4_c_ua_gap_validation_v1/generation_registration.json':
        '104e7e3b2708d5d7c39480c7aa37669eb3868913e1ff44794c3585f249a604b7',
    'runs/20261130_v4_c_ua_gap_validation_v1/generation_receipt.json':
        'a88a58c7d0811b60f2ec6ce23322ad1408c85f86ae46942b589cbe631d91114f',
    'runs/20261130_v4_c_ua_gap_validation_v1/predictions/predictions_frozen.json':
        '76ce7544226fe2df83e0b756fba18fc4976b024520f501917f68b5e371ed6da5',
    'runs/20261130_v4_c_ua_gap_validation_v1/scoring/evaluation_replay.json':
        '3e58e870ae4aeb1380649e4bfe6e891587fa7c6828bf872ff693dfa0e489e2f4',
    'runs/20261130_v4_c_ua_gap_validation_v1/scoring/summary.json':
        '77c4c550115654f0c21dd6ab8ddaa899e5c706f53327420b98cb2243577aea5d',
    'reports/v4_G28独立开发验证结果与停走复核_20261130.md':
        'c9135bfdaa0aed17ace020b2807e83f4b8d7a1cb35193e296ad6074171bd0640',
    'runs/20261130_v4_c_ua_independent_replication_v1/registration.json':
        '7c3af8ac255081f416b6f8de3d97c8c65d1e86f9ea508350d06b1d0ef5e25ca6',
    'runs/20261130_v4_c_ua_independent_replication_v1/engineering_preflight.json':
        '1dbfbe3aab4c45bc1f1e1c4a48c43d9ba02e63a0e005699f13d94ae307923d80',
    'runs/20261130_v4_c_ua_independent_replication_v1/presampling_registration.json':
        '74e0659bb4436c3e950af7d6163f7c9fdbd01a71f5946a9f3f86edea9ba37f1c',
    'runs/logs/v4_c_ua_independent_replication_v1_3330471.log':
        '808d809f58bca2e70205349c802be208f12708d03622f9a54ff22227f2a4ddbe',
    'runs/20261130_v4_c_ua_independent_replication_v2/registration.json':
        '787f27b2d0e7ec019263d6929e8003c2c920b240a37631c2d1ebe2f05067ac48',
    'runs/20261130_v4_c_ua_independent_replication_v2/engineering_preflight.json':
        '98378ec3856f0ef1c5934735d248cceaf13511f56845a56c2dcafd2da012d233',
    'runs/20261130_v4_c_ua_independent_replication_v2/presampling_registration.json':
        '1bad27a4da22bf1fc50bfa4b5067e3092942195f315742133a02d10bd99212ee',
    'runs/logs/v4_c_ua_independent_replication_v2_3376824.log':
        '93f5196d0b1387a5a55369fbd0fb0f44a115714deb3eb0ce5ffdfccde3cc7a82',
    'runs/logs/v4_c_ua_independent_replication_v2_3383247.log':
        '5c1a308eea72d1fb3c3b4d4073a099c8fd2d356d079d32323bd7e266aec2f938',
    'reports/v4_C_UA新名册独立复验工程预检与停走复核_20261130.md':
        '0217fbec70f5139b7b41f66f6d9cfafebc1e61059d95d8bdc97b0e12a5e9055d',
    'scripts/run_v4_c_ua_independent_replication_v2_20261130.py':
        '640329a19c7f5d08a14a045d4df8984910d75c813f408713c92c67a66a3dc050',
    'scripts/v4_c_ua_independent_replication_generation_v2_20261130.py':
        'fe95ba19dce5a9f8a03d91c4dcdbd70a46c0ab542a4ffc57eb1357a424d6903e',
    'runs/logs/v4_c_ua_independent_replication_v2_3376824.log.exit':
        '9a271f2a916b0b6ee6cecb2426f0b3206ef074578be55d9bc94f6f3fe3ab86aa',
    'runs/logs/v4_c_ua_independent_replication_v2_3383247.log.exit':
        '9a271f2a916b0b6ee6cecb2426f0b3206ef074578be55d9bc94f6f3fe3ab86aa',
    'scripts/reproduce_v4_c_ua_independent_v2_binding_failure_20261201.py':
        '1fd6d4a0af4318626c72155e0f6a64c46f78dcd75fd5743704d8b63e10b15667',
    'runs/20261201_v4_c_ua_independent_replication_v3/registration.json':
        '537d58a2b3e442e0c77f32ddc66d4a7df4e099e033210a479b0d474bf3b176f2',
    'runs/20261201_v4_c_ua_independent_replication_v3/engineering_preflight.json':
        '1e87bf6b463d2f74011aeb5c83fe37d7902840d22b33d78661169ff0ccc575cb',
    'runs/20261201_v4_c_ua_independent_replication_v3/presampling_registration.json':
        'b15c31cee906f32716a583d54ee7e2cc590e5e2eba335ce39a6e30c3b3255960',
    'runs/logs/v4_c_ua_independent_replication_v3_3697734.log':
        'f7da4fec02e7a1ce62a462a1296cd7d0e0ace85a49dcbee51cd1b08ffd7157e3',
    'runs/logs/v4_c_ua_independent_replication_v3_3697734.log.exit':
        '4355a46b19d348dc2f57c046f8ef63d4538ebb936000f3c9ee954a27460dd865',
    'scripts/run_v4_c_ua_independent_replication_v3_20261201.py':
        'ee442ce4964562162bbb29c6573e1ef8c36b1163a212573de9037a9487a91be2',
    'scripts/v4_c_ua_independent_replication_generation_v3_20261201.py':
        'cc440d27a257ec20b62611fe58b21951de0f693d8739c3a72e90249b0ddbb026',
    'docs/审查附件/v4_C_UA全流程新名册独立复验协议_v3.0.md':
        '005388f3e9a24b561a7c6b5721d4d1cfd95cc026835bb2d580759a0e037fc75f',
    'scripts/reproduce_v4_c_ua_independent_v3_state_failure_20261201.py':
        'e4570e8d2b3705f8bc1c073362f993cb1cfe2cbd2c24a3e3f5e1806e71763037',
    'reports/v4_C_UA新名册独立复验_v1-v3复核与v4方案_20261201.md':
        '8ce72e2f9b7d49330ff6da611c908678aad01ac9e68dd4f342aa0fb42db88c8b',
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked(relative_path, expected):
    path = ROOT / relative_path
    require(path.resolve() == path and path.is_file() and not path.is_symlink(),
            f'Invalid evidence path: {relative_path}')
    actual = sha256(path)
    if expected is not None:
        require(actual == expected, f'Evidence hash changed: {relative_path}')
    return actual


def inspect_evidence():
    evidence = {path: checked(path, expected) for path, expected in PINS.items() if expected is not None}
    g28_presampling_path = ROOT / 'runs/20261130_v4_c_ua_gap_validation_v1/presampling_registration.json'
    evidence['runs/20261130_v4_c_ua_gap_validation_v1/presampling_registration.json'] = checked(
        'runs/20261130_v4_c_ua_gap_validation_v1/presampling_registration.json', None)
    require(evidence['runs/20261130_v4_c_ua_gap_validation_v1/presampling_registration.json']
            == PINS['runs/20261130_v4_c_ua_gap_validation_v1/presampling_registration.json'],
            'G28 presampling registration pin differs')

    old_pre = load(ROOT / 'runs/v4_c_ua_pair_v1/presampling_registration.json')
    old_gen = load(ROOT / 'runs/v4_c_ua_pair_v1/generation_receipt.json')
    old_score = load(ROOT / 'runs/v4_c_ua_pair_v1/scoring/summary.json')
    old_replay = load(ROOT / 'runs/v4_c_ua_pair_v1/scoring/evaluation_replay.json')
    g28_protocol = load(ROOT / 'runs/20261130_v4_c_ua_gap_validation_v1/registration.json')
    v1_registration = load(ROOT / 'runs/20261130_v4_c_ua_independent_replication_v1/registration.json')
    v1_preflight = load(ROOT / 'runs/20261130_v4_c_ua_independent_replication_v1/engineering_preflight.json')
    v1_presampling = load(ROOT / 'runs/20261130_v4_c_ua_independent_replication_v1/presampling_registration.json')
    v1_failure_log = (ROOT / 'runs/logs/v4_c_ua_independent_replication_v1_3330471.log').read_text('utf-8')
    v2_registration = load(ROOT / 'runs/20261130_v4_c_ua_independent_replication_v2/registration.json')
    v2_preflight = load(ROOT / 'runs/20261130_v4_c_ua_independent_replication_v2/engineering_preflight.json')
    v2_presampling = load(ROOT / 'runs/20261130_v4_c_ua_independent_replication_v2/presampling_registration.json')
    v2_preflight_log = (ROOT / 'runs/logs/v4_c_ua_independent_replication_v2_3376824.log').read_text('utf-8')
    v2_register_log = (ROOT / 'runs/logs/v4_c_ua_independent_replication_v2_3383247.log').read_text('utf-8')
    v2_data = ROOT / 'data/v4_fresh_dev/v4_c_ua_independent_replication_v2'
    v2_stage = v2_data.with_name('.' + v2_data.name + '.incomplete')
    v2_run = ROOT / 'runs/20261130_v4_c_ua_independent_replication_v2'
    v2_sampling_outputs = (v2_data, v2_stage, v2_run / 'generation_registration.json',
                           v2_run / 'generation_receipt.json', v2_run / 'predictions', v2_run / 'scoring')
    require(v2_registration['batch_id'] == 'v4_c_ua_independent_replication_v2'
            and v2_registration['execution_ready'] is False
            and v2_preflight['fresh_roster_drawn'] is False
            and v2_presampling['batch_id'] == v2_registration['batch_id']
            and v2_presampling['engineering_preflight_sha256'] == PINS[
                'runs/20261130_v4_c_ua_independent_replication_v2/engineering_preflight.json']
            and '[preflight]' in v2_preflight_log and 'PASS_ENGINEERING_PREFLIGHT' in v2_preflight_log
            and '[register]' in v2_register_log and '[generate]' not in v2_register_log
            and not any(os.path.lexists(path) for path in v2_sampling_outputs),
            'Stopped v2 evidence or no-generation artifact audit differs')
    v2_logs = sorted((ROOT / 'runs/logs').glob('v4_c_ua_independent_replication_v2_*.log'))
    require({path.name for path in v2_logs} == {
                'v4_c_ua_independent_replication_v2_3376824.log',
                'v4_c_ua_independent_replication_v2_3383247.log'},
            'Unexpected v2 generation attempt log exists')
    v2_runner_source = (ROOT / 'scripts/run_v4_c_ua_independent_replication_v2_20261130.py').read_text('utf-8')
    v2_generation_source = (ROOT / 'scripts/v4_c_ua_independent_replication_generation_v2_20261130.py').read_text('utf-8')
    require('PARENT_ID, PARENT_NAMESPACE = parent.ID, parent.generation.NAMESPACE' in v2_runner_source
            and 'import run_v4_c_ua_independent_replication_v2_20261130 as runner' in v2_generation_source,
            'v2 dynamic module binding evidence differs from the audited root cause')
    v3_registration = load(ROOT / 'runs/20261201_v4_c_ua_independent_replication_v3/registration.json')
    v3_preflight = load(ROOT / 'runs/20261201_v4_c_ua_independent_replication_v3/engineering_preflight.json')
    v3_presampling = load(ROOT / 'runs/20261201_v4_c_ua_independent_replication_v3/presampling_registration.json')
    v3_log = (ROOT / 'runs/logs/v4_c_ua_independent_replication_v3_3697734.log').read_text('utf-8')
    v3_data = ROOT / 'data/v4_fresh_dev/v4_c_ua_independent_replication_v3'
    v3_stage = v3_data.with_name('.' + v3_data.name + '.incomplete')
    v3_run = ROOT / 'runs/20261201_v4_c_ua_independent_replication_v3'
    v3_sample_outputs = (v3_data, v3_stage, v3_run / 'generation_registration.json',
                         v3_run / 'generation_receipt.json', v3_run / 'predictions', v3_run / 'scoring')
    require(v3_registration['batch_id'] == 'v4_c_ua_independent_replication_v3'
            and v3_registration['execution_ready'] is False
            and v3_preflight['status'] == 'PASS_ENGINEERING_PREFLIGHT'
            and v3_preflight['fresh_roster_drawn'] is False
            and v3_presampling['batch_id'] == v3_registration['batch_id']
            and '[binding-probe]' in v3_log and 'PASS_CLI_MODULE_BINDING_PROBE' in v3_log
            and '[preflight]' in v3_log and '[register]' in v3_log
            and "AttributeError: module 'v4_c_ua_gap_validation_generation_20261130' has no attribute 'bridge'" in v3_log
            and not any(os.path.lexists(path) for path in v3_sample_outputs),
            'Stopped v3 evidence or no-sample artifact audit differs')
    v3_logs = sorted((ROOT / 'runs/logs').glob('v4_c_ua_independent_replication_v3_*.log'))
    require({path.name for path in v3_logs} == {'v4_c_ua_independent_replication_v3_3697734.log'},
            'Unexpected v3 run log exists')
    v3_generation_source = (ROOT / 'scripts/v4_c_ua_independent_replication_generation_v3_20261201.py').read_text('utf-8')
    require('with gen._bind(prior.bridge, RUN=RUN, DATA=DATA, STAGE=STAGE, PUBLIC=PUBLIC,' in v3_generation_source,
            'v3 frozen state-check defect evidence differs')
    g28_pre = load(g28_presampling_path)
    g28_gen = load(ROOT / 'runs/20261130_v4_c_ua_gap_validation_v1/generation_receipt.json')
    g28_score = load(ROOT / 'runs/20261130_v4_c_ua_gap_validation_v1/scoring/summary.json')
    g28_replay = load(ROOT / 'runs/20261130_v4_c_ua_gap_validation_v1/scoring/evaluation_replay.json')
    require(old_pre['execution_contract']['batch_id'] == 'v4_c_ua_pair_v1'
            and old_gen['dedup']['known_families'] == 444 and old_gen['dedup']['new_families'] == 32
            and old_score['paired']['decision'] == 'STOP_END_TO_END_UA_REPLACEMENT'
            and old_replay['replayed_equal'] is True and old_replay['paired_runs_verified'] == 64,
            'Historical C/UA stop evidence differs')
    require(g28_protocol['batch_id'] == 'v4_c_ua_gap_validation_v1'
            and g28_protocol['execution_ready'] is False
            and g28_pre['execution_contract']['known_exclusion_families'] == 476
            and g28_gen['dedup']['known_families'] == 476 and g28_gen['dedup']['new_families'] == 32
            and g28_score['decision'] == 'RETAIN_G28_CANDIDATE_ONLY_FOR_FURTHER_DEV'
            and g28_score['paired']['comparisons']['C_vs_UA_raw']['net_exact_scene_gain'] == 12
            and 'C_vs_UA_raw' in g28_protocol['secondary_contrasts']
            and g28_replay['replayed_equal'] is True and g28_replay['paired_runs_verified'] == 64,
            'G28 result is not the registered candidate-only secondary comparison')
    evidence['docs/审查附件/v4_C_UA全流程新名册独立复验协议_v4.0.md'] = checked(
        'docs/审查附件/v4_C_UA全流程新名册独立复验协议_v4.0.md', None)
    evidence['scripts/audit_v4_c_ua_independent_catalog_v4_20261201.py'] = checked(
        'scripts/audit_v4_c_ua_independent_catalog_v4_20261201.py', None)
    require(v1_registration['batch_id'] == 'v4_c_ua_independent_replication_v1'
            and v1_registration['execution_ready'] is False
            and v1_preflight['fresh_roster_drawn'] is False
            and v1_presampling['batch_id'] == v1_registration['batch_id']
            and 'Unexpected independent C/UA batch paths' in v1_failure_log,
            'Stopped v1 evidence does not match its documented pre-sampling failure')
    audit = catalog.audit()
    require(audit['known_unique_families'] == 508 and audit['full_source_catalog_coverage'] is False
            and audit['unknown_history_excluded'] is False,
            'Known family catalog audit differs')
    return evidence, audit


def registration_value(evidence, catalog_audit):
    return {
        'kind': f'{ID}_protocol_registration',
        'batch_id': ID,
        'namespace': 'shuangxing/v4/fresh-dev/c-ua-independent-replication/v4',
        'registered_on': '2026-12-01',
        'design': {'families': 32, 'paired_prediction_tasks': 64,
                   'slots': [{'n': n, 'index': i, 'baseline_km': .3 if i < 8 else 3.0}
                             for n in (6, 8) for i in range(16)],
                   'arms': ['C', 'UA'], 'balanced_first_arm_per_cell': 4},
        'known_exclusion_families': 508,
        'full_source_catalog_coverage': False,
        'unknown_history_excluded': False,
        'catalog_audit': catalog_audit,
        'primary_contrast': ['C', 'UA_raw'],
        'secondary_contrast_upgrade_prohibited': True,
        'prior_C_UA_decision_unchanged': 'STOP_END_TO_END_UA_REPLACEMENT',
        'G28_raw_C_UA_was_secondary_descriptive_only': True,
        'output_policy': 'candidate_only',
        'formal_select_check_test_modified': False,
        'presampling_ready': False,
        'execution_ready': False,
        'required_before_sampling': [
            'complete independent generation, runner, scorer and tests',
            'pass cross-module CLI binding and sentinel-intercept generation probes with no data write',
            'pass isolated no-sampling generation and public engineering smoke',
            'freeze source/environment/resource/order presampling registration',
            'rebuild and independently verify presampling registration through the read-only verifier',
        ],
        'evidence_sha256': evidence,
        'registration_writer_sha256': sha256(ENTRY),
    }


def encode(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + '\n').encode('utf-8')


def write_exclusive(path, payload):
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0)
    fd = os.open(path, flags, 0o600)
    try:
        with os.fdopen(fd, 'wb', closefd=False) as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(fd)
    finally:
        os.close(fd)


def register():
    require(not os.path.lexists(DATA) and not os.path.lexists(STAGE), 'Sampling data already exists')
    evidence, audit = inspect_evidence()
    payload = encode(registration_value(evidence, audit))
    RUN.mkdir(mode=0o700, parents=True, exist_ok=True)
    require(stat.S_IMODE(RUN.stat().st_mode) == 0o700 and RUN.resolve() == RUN,
            'Protocol registration directory is not private/canonical')
    require(not REGISTRATION.exists() and not REGISTRATION_SHA.exists(),
            'Protocol registration already exists; never overwrite it')
    write_exclusive(REGISTRATION, payload)
    digest = hashlib.sha256(payload).hexdigest()
    write_exclusive(REGISTRATION_SHA, f'{digest}  registration.json\n'.encode('ascii'))
    fd = os.open(RUN, os.O_RDONLY | os.O_DIRECTORY | getattr(os, 'O_NOFOLLOW', 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return digest


def verify():
    require(RUN.is_dir() and not RUN.is_symlink() and stat.S_IMODE(RUN.stat().st_mode) == 0o700,
            'Missing or nonprivate protocol directory')
    require(not os.path.lexists(DATA) and not os.path.lexists(STAGE),
            'A new sample exists before presampling authorization')
    evidence, audit = inspect_evidence()
    raw = REGISTRATION.read_bytes()
    saved = json.loads(raw)
    require(raw == encode(saved) and saved == registration_value(evidence, audit),
            'Protocol registration differs from the frozen evidence')
    require(REGISTRATION_SHA.read_text('ascii')
            == f'{hashlib.sha256(raw).hexdigest()}  registration.json\n',
            'Protocol registration sidecar digest differs')
    return hashlib.sha256(raw).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('register', 'verify'))
    step = parser.parse_args(argv).step
    os.umask(0o077)
    digest = register() if step == 'register' else verify()
    print(json.dumps({'status': 'PROTOCOL_REGISTERED_NOT_READY_TO_SAMPLE' if step == 'register'
                      else 'REGISTRATION_VERIFIED_NOT_READY_TO_SAMPLE',
                      'registration_sha256': digest}, sort_keys=True))


if __name__ == '__main__':
    main()
