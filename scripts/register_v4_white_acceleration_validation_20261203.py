"""Freeze the new-roster UA versus continuous white-acceleration validation."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat

import v4_white_acceleration_validation_generation_20261203 as generation
from v4_candidate_artifacts import ROOT, digest, require


ID, NAMESPACE, RUN = generation.ID, generation.NAMESPACE, generation.RUN
DATA, STAGE = generation.DATA, generation.STAGE
ENTRY = Path(__file__).resolve()
REGISTRATION = RUN / 'registration.json'
REGISTRATION_SHA = RUN / 'registration.sha256'


def _encode(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n').encode('utf-8')


def evidence():
    paths = {
        'consumed_generation_registration': ROOT / 'runs/20261202_v4_ua_uac_uaf_fallback_replication_v1_1/generation_registration.json',
        'consumed_generation_receipt': ROOT / 'runs/20261202_v4_ua_uac_uaf_fallback_replication_v1_1/generation_receipt.json',
        'consumed_lineage': ROOT / 'data/v4_fresh_dev/v4_ua_uac_uaf_fallback_replication_v1_1/private/lineage.json',
        'validation_protocol': ROOT / generation.PROTOCOL,
        'motion_covariance_probe': ROOT / 'scripts/v4_motion_covariance_probe_20261203.py',
    }
    require(all(path.is_file() and path.resolve() == path for path in paths.values()),
            'Required consumed evidence is missing')
    registration = json.loads(paths['consumed_generation_registration'].read_text())
    receipt = json.loads(paths['consumed_generation_receipt'].read_text())
    lineage = json.loads(paths['consumed_lineage'].read_text())
    require(receipt['registration_sha256'] == digest(paths['consumed_generation_registration'])
            and receipt['batch_id'] == registration['contract']['batch_id']
            and registration['known_exclusion_families'] == 572
            and len(lineage['rows']) == len(generation.SLOTS)
            and lineage['batch_id'] == 'v4_ua_uac_uaf_fallback_replication_v1_1',
            'Consumed validation lineage is incomplete or does not match its receipt')
    return {name: digest(path) for name, path in paths.items()}


def registration_value(audit):
    require(generation.KNOWN == 604 and audit['consumed_generation_registration'],
            'Expected the 572-family prior batch plus its 32-family lineage')
    evidence_pins = evidence()
    return {
        'kind': f'{ID}_protocol_registration',
        'batch_id': ID,
        'namespace': NAMESPACE,
        'registered_on': '2026-12-03',
        'design': {
            'families': len(generation.SLOTS),
            'tasks': len(generation.SLOTS) * len(generation.ARMS),
            'slots': [{'n': n, 'index': i, 'baseline_km': baseline_km}
                      for n, i, baseline_km in generation.SLOTS],
            'arms': list(generation.ARMS),
            'arms_in_slot_order': [list(generation.arm_order(i)) for _, i, _ in generation.SLOTS],
            'strata': {str(n): {'0.3': 8, '3.0': 8} for n in (6, 8)},
        },
        'known_exclusion_families': generation.KNOWN,
        'full_source_catalog_coverage': False,
        'unknown_history_excluded': False,
        'catalog_audit': audit,
        'primary_contrast': ['UA', 'WA'],
        'optimization': {
            'model': 'continuous_white_acceleration',
            'reference_dt_s': 2.0,
            'spectral_density_rad2_s3': 3e-5 ** 2 * 2.0,
            'normalization': 'equal_velocity_process_variance_at_reference_cadence',
            'only_changed_component': 'tracking_process_covariance',
        },
        'scoring_gate': {
            'denominator': 'all_32_registered_families',
            'minimum_wa_exact_scene_gain_vs_ua': 1,
            'maximum_wa_exact_scene_losses_vs_ua': 0,
            'minimum_wa_net_tp_gain_vs_ua': 1,
            'maximum_wa_total_fp_increase_vs_ua': 0,
            'maximum_new_runtime_or_numeric_failures': 0,
            'same_public_inputs_tracking_and_admission_required': True,
        },
        'formal_results_modified': False,
        'presampling_ready': False,
        'execution_ready': False,
        'required_before_sampling': [
            'verify the 604-family exclusion and consumed lineage pins',
            'complete the two-arm runner, scorer, and integration tests',
            'pass CLI binding and no-write generation probes',
            'pass engineering smoke and presampling registration verification',
            'freeze source, runtime, resource, and task-order hashes',
        ],
        'evidence_sha256': evidence_pins,
        'registration_writer_sha256': digest(ENTRY),
        'protocol_sha256': digest(ROOT / generation.PROTOCOL),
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
    audit = evidence()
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
    expected = registration_value(evidence())
    require(raw == _encode(saved) and saved == expected,
            'Fallback protocol registration differs from frozen evidence')
    sha = hashlib.sha256(raw).hexdigest()
    require(REGISTRATION_SHA.read_text('ascii') == f'{sha}  registration.json\n',
            'Fallback registration sidecar digest differs')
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
