"""Separate scoring process; only opens a role's labels after its complete public lock."""

from collections import Counter
from statistics import median
from time import monotonic

import numpy as np

from dualstar.evaluation.v4_candidate_metrics import score_scene
from run_v4_1_sealed_batch import dump
from v4_1_dev_evaluate import _archive, _camera_checks
from v4_1_g1_entry_qa import _files, _truth
from v4_1_select_chain import LOCK, PAIRS, context, public_sequence, verify_predictions
from v4_1_select_inputs import TRUTH_NAMES, checked_file
from v4_candidate_artifacts import digest, require


def read_role_truth(inputs, sid, seq):
    # inputs is independently derived from committed custody metadata by the trusted entry point.
    row = inputs.rows[sid]
    folder = inputs.private / sid
    n = row['n']
    if inputs.role == 'select':
        _files(folder, TRUTH_NAMES)  # G1 has no render.json; don't look up other scenes.
    cameras, local = {}, {}
    for side, name, lo in zip(('A', 'B'), TRUTH_NAMES, (101, 201), strict=True):
        path = checked_file(folder / name, 2**20)
        exposure = getattr(seq, side.lower())
        pin = row['truth_sha256'][name]
        if inputs.role == 'select':
            require(digest(path) == pin, 'Selected G1 label changed')
            fields = _truth(path)
            for key, shape in (('observer_velocity_m_s', (len(exposure.timestamps_s), 3)),
                                ('target_velocity_m_s', (len(exposure.timestamps_s), n, 3))):
                array = fields[key]
                require(array.shape == shape and array.dtype == np.float64 and np.isfinite(array).all(),
                        'Invalid G1 velocity field')
        else:
            require(inputs.role == 'dev_only', 'No scorer for this role')
            fields = _archive(path, pin)
        require(digest(path) == pin, 'Role label changed during read')
        cameras[side], local[side] = _camera_checks(fields, exposure, seq.camera, n, lo)
    require(cameras['A'].target_ids == cameras['B'].target_ids and not set(local['A']) & set(local['B']), 'Wrong role label identities')
    return cameras


def score_terminal(term, result, truth):
    status = term['status']
    # Only verified, on-time candidate edges may enter scoring. A late/raw
    # worker payload cannot contribute even if it contains a perfect mapping.
    track = result['tracking'] if result is not None and status != 'wall_timeout' else None
    tracks = {s: track['variants'][0]['tracking'][s]['tracks'] if track else [] for s in ('A', 'B')}
    ids = {s: {r['track_id'] for r in tracks[s]} for s in tracks}
    prediction = result['prediction'] if status == 'candidate' else None
    admitted = bool(track is not None and result['admission']['admitted'])
    # The G1 control has a verified full grid even if the worker was killed.
    # Represent only the original frame keys to compute C and edge-level FN;
    # do not attribute a missing worker receipt to F0 or fabricate detection metrics.
    frame_keys = [{'camera': s, 'frame': pair[f'frame_{s.lower()}'], 'timestamp_s': pair[f'time_{s.lower()}_s'], 'peaks': []}
                  for s in tracks for pair in PAIRS] if track is None else track['frames']
    score = score_scene(frames=frame_keys, tracks=tracks, selected_exposures=PAIRS, truth=truth, threshold=5., admitted=admitted,
                        prediction=prediction, frozen_ids=ids)
    if track is None:
        score.update(detections=None, tracks=None, detection_reference_conflicts=None, losses=None)
    require(status == 'candidate' or not score['scene_exact'] and score['declared_edges'] == 0, 'Non-candidate contributed success or edges')
    return score


def summarize(rows):
    reasons = Counter(reason for row in rows for reason in row['reason_codes'])
    clocks = [r['time_s'] for r in rows if r['time_s'] is not None and r['terminal'] != 'wall_timeout']
    used_edges = [r['score']['edges'] for r in rows if r['score']['edges'] is not None]
    measured = [r['score']['losses'] for r in rows if r['score']['losses'] is not None]
    common = Counter('undefined' if r['score']['common_ids'] is None else
                     ('full' if len(r['score']['common_ids']) == r['n'] else 'partial_including_empty') for r in rows)
    return {'families': len(rows), 'scene_exact': sum(r['score']['scene_exact'] for r in rows),
            'candidate_outputs': sum(r['terminal'] == 'candidate' for r in rows), 'admitted': sum(r['score']['admitted'] for r in rows),
            'terminal_counts': dict(sorted(Counter(r['terminal'] for r in rows).items())), 'reason_counts': dict(sorted(reasons.items())),
            'edge_counts': {**{k: sum(s[k] for s in used_edges) for k in ('TP', 'FP', 'FN')}, 'family_denominator': len(used_edges)},
            'attributed_losses': {**{k: sum(s[k] for s in measured) for k in ('front_end', 'admission', 'association_misses', 'extra_edges')},
                                  'family_denominator': len(measured)},
            'common_visible': dict(sorted(common.items())),
            'on_time_verified_commit_wall_s': {'min': min(clocks), 'median': median(clocks), 'max': max(clocks)} if clocks else None}


def evaluate_locked(run, inputs, pass_name):
    require(pass_name in ('score', 'replay'), 'Unknown label-access pass')
    start = monotonic()
    lock, predictions = verify_predictions(run, inputs)
    path = run / pass_name
    path.mkdir(mode=0o700)
    dump(path / 'authorization.json', {**context(), 'assigned_role': inputs.role, 'purpose': pass_name + '_of_locked_predictions',
                                       'prediction_lock_sha256': lock, 'family_count': len(predictions), 'scope': 'this_role_only'})
    rows = []
    for i, (sid, (term, result)) in enumerate(predictions.items(), 1):
        seq = public_sequence(inputs, sid)
        require(digest(run / LOCK) == lock, 'Role prediction lock changed before label access')
        entry = inputs.rows[sid]
        dump(path / f'contact_{i:03}.json', {**context(), 'purpose': 'read_role_labels_for_' + pass_name, 'assigned_role': inputs.role,
                                           'opaque_id': sid, 'prediction_lock_sha256': lock, 'truth_sha256': entry['truth_sha256'],
                                           'public_sha256': entry['public_sha256'], 'ordinal': i})
        truth = read_role_truth(inputs, sid, seq)
        status = term['status']
        reason = {'wall_timeout': 'WORKER_TIMEOUT', 'solver_timeout': 'SOLVER_TIMEOUT', 'worker_error': 'WORKER_ERROR',
                  'undetermined': 'NO_FEASIBLE_CANDIDATE'}.get(status)
        reasons = [] if result is None else result['admission']['reasons']
        rows.append({'opaque_id': sid, 'n': entry['n'], 'baseline_km': entry.get('baseline_km'), 'terminal': status,
                     'reason_codes': [*reasons, *([reason] if reason else [])], 'time_s': term['start_to_verified_commit_s'],
                     'score': score_terminal(term, result, truth)})
    require(digest(run / LOCK) == lock, 'Role lock changed during evaluation')
    all_rows = summarize(rows)
    layers = {str(n): summarize([r for r in rows if r['n'] == n]) for n in (6, 8)}
    baselines = {str(b): summarize([r for r in rows if r['baseline_km'] == b]) for b in (0.3, 3.0)} if inputs.role == 'select' else None
    summary = {'assigned_role': inputs.role, 'all': all_rows, 'design_strata': layers, 'baseline_subgroups_descriptive_only': baselines,
               'equal_stratum_scene_exact_rate': sum(s['scene_exact'] / s['families'] for s in layers.values()) / 2,
               'confirmed': 0, 'wrong_confirmation_risk': None, 'public_release': False}
    doc = {'prediction_lock_sha256': lock, 'aggregate': summary, 'rows': rows}
    dump(path / 'evaluation.json', doc)
    dump(path / 'wall.json', {'lock_verification_and_scoring_s': monotonic() - start})
    return doc
