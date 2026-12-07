"""Register the UA/UAC continuation protocol without sampling a new roster."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat

import audit_v4_ua_uac_adaptive_catalog_20261202 as catalog
import v4_ua_uac_adaptive_replication_generation_20261202 as generation
from v4_candidate_artifacts import ROOT, digest, require


ID = generation.ID
NAMESPACE = generation.NAMESPACE
RUN = generation.RUN
DATA = generation.DATA
STAGE = generation.STAGE
PROTOCOL = ROOT / generation.PROTOCOL
ENTRY = Path(__file__).resolve()
REGISTRATION = RUN / 'registration.json'
REGISTRATION_SHA = RUN / 'registration.sha256'


def _encode(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n').encode('utf-8')


def evidence():
    paths = {
        'consumed_generation_receipt': ROOT / 'runs/20261201_v4_c_ua_independent_replication_v4/generation_receipt.json',
        'consumed_lineage': ROOT / 'data/v4_fresh_dev/v4_c_ua_independent_replication_v4/private/lineage.json',
        'consumed_registration': ROOT / 'runs/20261201_v4_c_ua_independent_replication_v4/registration.json',
        'consumed_summary': ROOT / 'runs/20261201_v4_c_ua_independent_replication_v4/scoring/summary.json',
        'root_cause_report': ROOT / 'reports/V4两例迭代上限根因诊断_20261202.md',
    }
    require(all(path.is_file() and path.resolve() == path for path in paths.values()),
            'Required consumed evidence is missing')
    return {name: digest(path) for name, path in paths.items()}


def registration_value(audit):
    return {
        'kind': f'{ID}_protocol_registration',
        'batch_id': ID,
        'namespace': NAMESPACE,
        'registered_on': '2026-12-02',
        'design': {
            'families': len(generation.SLOTS),
            'paired_prediction_tasks': len(generation.SLOTS) * len(generation.ARMS),
            'slots': [{'n': n, 'index': i, 'baseline_km': b} for n, i, b in generation.SLOTS],
            'arms': list(generation.ARMS),
            'balanced_first_arm_per_cell': 4,
        },
        'known_exclusion_families': generation.KNOWN,
        'full_source_catalog_coverage': False,
        'unknown_history_excluded': False,
        'catalog_audit': audit,
        'primary_contrast': list(generation.ARMS),
        'optimization': {
            'trigger': 'local_stop_success_false_or_nfev_zero',
            'schedule': [80, 200, 600],
            'baseline_budget_s': 43.0,
            'continuation_budget_s': 7.0,
            'outer_deadline_reserve_s': 3.0,
            'acceptance': 'converged_finite_consistent_positive_depth_only',
            'fallback': 'retain_baseline_for_timeout_unresolved_start_or_regression',
        },
        'output_policy': 'candidate_only',
        'formal_results_modified': False,
        'presampling_ready': False,
        'execution_ready': False,
        'required_before_sampling': [
            'complete UA/UAC generation runner scorer and tests',
            'pass source and catalog audit',
            'pass CLI binding and no-write generation probes',
            'pass engineering smoke and presampling registration verification',
            'freeze source environment resource and task-order hashes',
        ],
        'evidence_sha256': evidence(),
        'registration_writer_sha256': digest(ENTRY),
        'protocol_sha256': digest(PROTOCOL),
    }


def _write_exclusive(path, payload):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0), 0o600)
    try:
        os.write(fd, payload)
        os.fsync(fd)
    finally:
        os.close(fd)


def register():
    require(not os.path.lexists(DATA) and not os.path.lexists(STAGE),
            'Sampling data already exists')
    audit = catalog.audit()
    require(audit['known_unique_families'] == generation.KNOWN,
            'UA/UAC catalog audit does not yield the registered exclusion count')
    payload = _encode(registration_value(audit))
    RUN.mkdir(mode=0o700, parents=True, exist_ok=True)
    require(RUN.resolve() == RUN and stat.S_IMODE(RUN.stat().st_mode) == 0o700,
            'Protocol registration directory is not private/canonical')
    require(not REGISTRATION.exists() and not REGISTRATION_SHA.exists(),
            'Protocol registration already exists; never overwrite it')
    _write_exclusive(REGISTRATION, payload)
    sha = hashlib.sha256(payload).hexdigest()
    _write_exclusive(REGISTRATION_SHA, f'{sha}  registration.json\n'.encode('ascii'))
    return sha


def verify():
    require(RUN.is_dir() and not RUN.is_symlink() and stat.S_IMODE(RUN.stat().st_mode) == 0o700,
            'Missing or nonprivate protocol directory')
    require(not os.path.lexists(DATA) and not os.path.lexists(STAGE),
            'A new sample exists before presampling authorization')
    raw = REGISTRATION.read_bytes()
    saved = json.loads(raw)
    expected = registration_value(catalog.audit())
    require(raw == _encode(saved) and saved == expected,
            'UA/UAC protocol registration differs from the frozen evidence')
    sha = hashlib.sha256(raw).hexdigest()
    require(REGISTRATION_SHA.read_text('ascii') == f'{sha}  registration.json\n',
            'UA/UAC registration sidecar digest differs')
    return sha


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('register', 'verify'))
    step = parser.parse_args(argv).step
    os.umask(0o077)
    sha = register() if step == 'register' else verify()
    print(json.dumps({'status': 'PROTOCOL_REGISTERED_NOT_READY_TO_SAMPLE' if step == 'register'
                      else 'REGISTRATION_VERIFIED_NOT_READY_TO_SAMPLE',
                      'registration_sha256': sha}, sort_keys=True))


if __name__ == '__main__':
    main()
