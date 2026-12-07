"""Role-isolated, prediction-first scoring with the already-frozen metric rules."""

from math import comb, isclose
from time import monotonic

import numpy as np

import v4_1_select_chain as chain
from audit_v4_1_g2_preflight import scene_view
from run_v4_1_sealed_batch import dump, sync_dir
from v4_1_dev_evaluate import _camera_checks
from v4_1_g1_entry_qa import _files, _truth
from v4_1_select_inputs import TRUTH_NAMES, checked_file
from v4_1_select_score import read_role_truth, score_terminal, summarize
from v4_1_tail_scope import FAMILIES, PER_STRATUM, ROLES, STRATA
from v4_candidate_artifacts import digest, require

PHASES = ('score', 'replay')
UNCERTAIN_RUNTIME = ('wall_timeout', 'solver_timeout', 'worker_error')


def read_g1_truth(inputs, sid, sequence):
    """Same G1 data contract as the frozen select evaluator, without a role alias."""
    require(inputs.role in ROLES and sid in inputs.rows, 'Truth scene is outside this role')
    row = inputs.rows[sid]
    folder = inputs.private / sid
    _files(folder, TRUTH_NAMES)
    parsed, local = {}, {}
    for side, name, lo in zip(('A', 'B'), TRUTH_NAMES, (101, 201), strict=True):
        exposure = getattr(sequence, side.lower())
        path = checked_file(folder / name, 2**20)
        pin = row['truth_sha256'][name]
        require(digest(path) == pin, 'Pinned G1 label changed')
        fields = _truth(path)
        f, n = len(exposure.timestamps_s), row['n']
        for key, shape in (('observer_velocity_m_s', (f, 3)), ('target_velocity_m_s', (f, n, 3))):
            array = fields[key]
            require(array.shape == shape and array.dtype == np.float64 and np.isfinite(array).all(), 'Invalid G1 velocity field')
        require(digest(path) == pin, 'G1 label changed during read')
        parsed[side], local[side] = _camera_checks(fields, exposure, sequence.camera, n, lo)
    require(parsed['A'].target_ids == parsed['B'].target_ids and not set(local['A']) & set(local['B']), 'Wrong identities for this role')
    return parsed


def aggregate(role, rows):
    layers = {str(n): summarize([r for r in rows if r['n'] == n]) for n in STRATA}
    expected = PER_STRATUM if role in ROLES else 1
    require(role in (*ROLES, 'dev_only') and len(rows) == expected * len(STRATA)
            and all(s['families'] == expected for s in layers.values()), 'Role denominator or stratum coverage differs')
    baselines = {str(b): summarize([r for r in rows if r['baseline_km'] == b]) for b in (0.3, 3.0)} if role in ROLES else None
    return {'assigned_role': role, 'all': summarize(rows), 'design_strata': layers, 'baseline_subgroups_descriptive_only': baselines,
            'equal_stratum_scene_exact_rate': sum(s['scene_exact'] / s['families'] for s in layers.values()) / len(STRATA),
            'confirmed': 0, 'wrong_confirmation_risk': None, 'public_release': False}


def score_authorization(run, inputs, phase, lock):
    return {'assigned_role': inputs.role, 'purpose': f'{phase}_of_locked_predictions', 'prediction_lock_sha256': lock,
            'grant_sha256': digest(run / 'grant.json'), 'family_count': len(inputs.rows), 'scope': 'this_role_only'}


def label_contact(inputs, sid, phase, lock, ordinal):
    entry = inputs.rows[sid]
    return {'assigned_role': inputs.role, 'purpose': f'read_role_labels_for_{phase}', 'opaque_id': sid, 'ordinal': ordinal,
            'prediction_lock_sha256': lock, 'truth_sha256': entry['truth_sha256'], 'public_sha256': entry['public_sha256']}


def evaluate_locked(run, inputs, phase, *, dev_output=None):
    is_dev = inputs.role == 'dev_only'
    require((inputs.role in ROLES and phase in PHASES and dev_output is None) or
            (is_dev and phase == 'score' and dev_output is not None), 'No scoring phase for this role/output')
    start = monotonic()
    lock, predictions = chain.verify_predictions(run, inputs)
    require(list(predictions) == list(inputs.rows), 'Evaluator roster is not the entire locked role')
    output = dev_output if is_dev else run / phase
    output.mkdir(mode=0o700)
    sync_dir(output.parent)
    dump(output / 'authorization.json', {**chain.context(), **score_authorization(run, inputs, phase, lock)})
    rows = []
    for i, (sid, (term, result)) in enumerate(predictions.items(), 1):
        pins = inputs.rows[sid]
        scene_view(inputs.public, sid, pins['public_sha256'])
        seq = chain.public_sequence(inputs, sid)
        require(digest(run / chain.LOCK) == lock, 'Prediction lock changed before label contact')
        dump(output / f'contact_{i:03}.json', {**chain.context(), **label_contact(inputs, sid, phase, lock, i)})
        truth = (read_role_truth if is_dev else read_g1_truth)(inputs, sid, seq)
        terminal = term['status']
        reason = {'wall_timeout': 'WORKER_TIMEOUT', 'solver_timeout': 'SOLVER_TIMEOUT', 'worker_error': 'WORKER_ERROR',
                  'undetermined': 'NO_FEASIBLE_CANDIDATE'}.get(terminal)
        reasons = [] if result is None else result['admission']['reasons']
        rows.append({'opaque_id': sid, 'n': pins['n'], 'baseline_km': pins.get('baseline_km'), 'terminal': terminal,
                     'reason_codes': [*reasons, *([reason] if reason else [])], 'time_s': term['start_to_verified_commit_s'],
                     'score': score_terminal(term, result, truth)})
    require(digest(run / chain.LOCK) == lock, 'Role prediction lock changed during scoring')
    doc = {'prediction_lock_sha256': lock, 'aggregate': aggregate(inputs.role, rows), 'rows': rows}
    dump(output / 'evaluation.json', doc)
    dump(output / 'wall.json', {'lock_verification_and_scoring_s': monotonic() - start})
    return doc


def validate_summary(role, summary):
    layers = summary['design_strata']
    require(role in ROLES and summary['assigned_role'] == role and set(layers) == {str(n) for n in STRATA}
            and summary['all']['families'] == FAMILIES and summary['confirmed'] == 0
            and summary['wrong_confirmation_risk'] is None and summary['public_release'] is False, 'Invalid formal role summary')
    require(all(s['families'] == PER_STRATUM and type(s['scene_exact']) is int and 0 <= s['scene_exact'] <= PER_STRATUM
                for s in layers.values()), 'Invalid stratum denominator or successes')
    exact = sum(s['scene_exact'] for s in layers.values())
    require(summary['all']['scene_exact'] == exact and isclose(summary['equal_stratum_scene_exact_rate'], exact / FAMILIES, rel_tol=0, abs_tol=1e-15),
            'Role totals or equal-weight estimate disagree')
    return layers


def check_decision(summary):
    layers = validate_summary('check', summary)
    failures = [int(n) for n in layers if layers[n]['scene_exact'] < 1]
    return {'status': 'CHECK_PASSED_ELIGIBLE_FOR_SEPARATE_TEST_GRANT' if not failures else 'CHECK_NOT_MET_KEEP_TEST_SEALED',
            'minimum_exact_per_stratum': 1, 'below_minimum_strata': sorted(failures), 'passed': not failures}


def upper_failure(w, n):
    """Invert the predeclared binomial CDF at 0.025 (one stratum)."""
    require(type(w) is int and type(n) is int and n > 0 and 0 <= w <= n, 'Invalid failure count')
    if w == n:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(64):
        p = (lo + hi) / 2
        cdf = sum(comb(n, k) * p**k * (1 - p)**(n-k) for k in range(w + 1))
        if cdf >= .025:
            lo = p
        else:
            hi = p
    return hi


def test_uncertainty(summary, sampling_ok):
    layers = validate_summary('test', summary)
    timeout_or_error = any(summary['all']['terminal_counts'].get(k, 0) for k in UNCERTAIN_RUNTIME)
    if not sampling_ok or timeout_or_error:
        return {'status': 'DESCRIPTIVE_COUNTS_ONLY', 'reason': 'sampling_or_runtime_assumption_not_supported',
                'upper_by_stratum': None, 'equal_weight_upper': None}
    upper = {n: upper_failure(s['families'] - s['scene_exact'], s['families']) for n, s in layers.items()}
    return {'status': 'CONDITIONAL_STRATIFIED_BINOMIAL_UPPER', 'estimand': 'scene_exact_failure_not_confirmation_risk',
            'simultaneous_coverage': .95, 'per_stratum_tail': .025, 'upper_by_stratum': upper,
            'equal_weight_upper': sum(upper.values()) / len(STRATA),
            'assumptions': 'within_each_design_stratum_independent_identically_distributed_families_under_frozen_synthetic_generator'}
