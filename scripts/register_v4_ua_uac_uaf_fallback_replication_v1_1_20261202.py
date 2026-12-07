"""Register the UA/UAC/UAF fallback policy before generating a fresh roster."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat

import audit_v4_ua_uaf_fallback_catalog_20261202 as catalog
import v4_ua_uac_uaf_fallback_replication_generation_v1_1_20261202 as generation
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
        'superseded_v1_0_registration': ROOT / 'runs/20261202_v4_ua_uac_uaf_fallback_replication_v1/registration.json',
        'consumed_uac_generation_receipt': ROOT / 'runs/20261202_v4_ua_uac_adaptive_replication_v1/generation_receipt.json',
        'consumed_uac_lineage': ROOT / 'data/v4_fresh_dev/v4_ua_uac_adaptive_replication_v1/private/lineage.json',
        'consumed_uac_registration': ROOT / 'runs/20261202_v4_ua_uac_adaptive_replication_v1/generation_registration.json',
        'consumed_uac_score': ROOT / 'runs/20261202_v4_ua_uac_adaptive_replication_v1/scoring/summary.json',
        'root_cause_report': ROOT / 'reports/v4_UA_UAC续算失效归因与候选策略审查_20261202.md',
        'candidate_policy': ROOT / 'dualstar_assoc/dualstar/baselines/g0_v4_adaptive_baseline_fallback.py',
        'candidate_policy_tests': ROOT / 'dualstar_assoc/tests/test_v4_adaptive_baseline_fallback.py',
    }
    require(all(path.is_file() and path.resolve() == path for path in paths.values()),
            'Required consumed evidence is missing')
    return {name: digest(path) for name, path in paths.items()}


def registration_value(audit):
    require(audit['status'] == 'PASS_KNOWN_CATALOG_RECONCILED'
            and audit['known_unique_families'] == generation.KNOWN == 572
            and audit['unknown_history_excluded'] is False
            and audit['full_source_catalog_coverage'] is False,
            'Exclusion catalog did not reconcile to the required 572 known families')
    evidence_pins = evidence()
    return {
        'kind': f'{ID}_protocol_registration',
        'batch_id': ID,
        'namespace': NAMESPACE,
        'registered_on': '2026-12-02',
        'supersedes_unready_registration_sha256': evidence_pins['superseded_v1_0_registration'],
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
        'primary_contrast': ['UA', 'UAF'],
        'mechanism_contrast': ['UAC', 'UAF'],
        'optimization': {
            'uaf_method': 'restore_only_precontinuation_finite_positive_depth_mapping_rows_when_replay_converges_infeasible',
            'uaf_trigger': 'continuation_trace_outcome_equals_converged_infeasible',
            'local_budget_schedule': [80, 200, 600],
            'baseline_budget_s': 43.0,
            'continuation_budget_s': 7.0,
            'outer_deadline_reserve_s': 3.0,
            'timeout_policy': 'preserve_timeout_terminal_and_reason_codes',
        },
        'scoring_gate': {
            'denominator': 'all_32_registered_families',
            'minimum_uaf_exact_scene_gain_vs_ua': 2,
            'maximum_uaf_exact_scene_losses_vs_ua': 0,
            'minimum_uaf_net_tp_gain_vs_ua': 1,
            'maximum_uaf_total_fp_increase_vs_ua': 0,
            'maximum_new_runtime_or_numeric_failures': 0,
            'same_public_inputs_tracking_and_admission_required': True,
        },
        'formal_results_modified': False,
        'presampling_ready': False,
        'execution_ready': False,
        'required_before_sampling': [
            'verify the 572-family exclusion audit and lineage pins',
            'complete the three-arm runner, scorer, and integration tests',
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
    audit = catalog.audit()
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
