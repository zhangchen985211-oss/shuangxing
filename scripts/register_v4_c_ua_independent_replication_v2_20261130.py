"""Freeze the new-roster C/UA protocol and evidence without sampling."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat

import audit_v4_c_ua_independent_catalog_v2_20261130 as catalog
from v4_candidate_artifacts import ROOT, load, require

ID = 'v4_c_ua_independent_replication_v2'
NAMESPACE = 'shuangxing/v4/fresh-dev/c-ua-independent-replication/v2'
RUN = ROOT / 'runs/20261130_v4_c_ua_independent_replication_v2'
DATA = ROOT / 'data/v4_fresh_dev' / ID
STAGE = DATA.with_name(f'.{ID}.incomplete')
PROTOCOL = ROOT / 'docs/审查附件/v4_C_UA全流程新名册独立复验协议_v2.0.md'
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
    evidence['docs/审查附件/v4_C_UA全流程新名册独立复验协议_v2.0.md'] = checked(
        'docs/审查附件/v4_C_UA全流程新名册独立复验协议_v2.0.md', None)
    evidence['scripts/audit_v4_c_ua_independent_catalog_20261130.py'] = checked(
        'scripts/audit_v4_c_ua_independent_catalog_20261130.py', None)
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
        'namespace': 'shuangxing/v4/fresh-dev/c-ua-independent-replication/v2',
        'registered_on': '2026-11-30',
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
            'pass isolated no-sampling generation and public engineering smoke',
            'freeze source/environment/resource/order presampling registration',
            'independently verify presampling registration',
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
