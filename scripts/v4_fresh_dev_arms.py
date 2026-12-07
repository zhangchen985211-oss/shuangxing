"""Candidate-only development arms operating on public observations."""

from dataclasses import asdict
from hashlib import sha256
from itertools import permutations
import json
import math
import time

import numpy as np

from dualstar.baselines import g0_v4_k3_joint as joint
from dualstar.baselines import g0_v4_rank as rank
from dualstar.io.v4_candidate import CandidateBatch, SUPPORTED_N, THRESHOLD, canonical_json
from dualstar.io.v4_tracklets import _measurement, _reference
from dualstar.geometry.objective_v2 import objective_v2

ARMS = ('C', 'L', 'J', 'R')
ARM_L = 'v4-fresh-loo-hybrid-v1'
ARM_R = 'v4-fresh-k3-incumbent-v1'
PROTECTED_WIDTH = rank.v1.BEAM_WIDTH // 2
RANK_BUDGET_S = 30.


def _matched_bearing(batch, mapping):
    n = len(mapping)
    order = np.arange(2 * n).reshape(2, n)[:, mapping].ravel()
    return batch.rays_b.bearing[order]


def leave_one_track_out_cost(batch, mapping):
    if len(mapping) < 6:
        raise ValueError('LOO ranking requires at least six tracks')
    observations = batch.observations(mapping)
    matched = _matched_bearing(batch, mapping)
    total = 0.
    n = len(mapping)
    for track in range(n):
        held = np.array([track, track + n], dtype=int)
        keep = np.ones(2 * n, dtype=bool)
        keep[held] = False
        a, ta = rank._normalize(batch.rays_a.bearing[keep])
        b, tb = rank._normalize(matched[keep])
        matrix = rank._rank2_matrix(a, ta, b, tb)
        residual = objective_v2(matrix, observations).whitened[held]
        value = float(residual @ residual)
        if not math.isfinite(value) or value < 0.:
            return math.inf
        total += value
    return float(total)


def _bounded_hybrid(base_order, loo_costs, width, protected):
    selected = list(base_order[:protected])
    used = set(selected)
    for order in ((mapping for _, mapping in sorted(loo_costs)), iter(base_order)):
        for mapping in order:
            if len(selected) == width:
                return selected
            if mapping not in used:
                selected.append(mapping)
                used.add(mapping)
    if len(selected) != width:
        raise ValueError('Hybrid shortlist is not fixed-size')
    return selected


def _bounded_loo(n, score, base_order, width, protected, stop, *, clock=time.monotonic):
    base = list(base_order[:width])
    if n < 6:
        return base, 0, 'FALLBACK_N_LT_6', 0.
    costs = []
    for mapping in permutations(range(n)):
        if clock() >= stop:
            return base, len(costs), 'FALLBACK_RANK_BUDGET', 0.
        try:
            cost = score(mapping)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError, OverflowError):
            return base, len(costs), 'FALLBACK_NUMERIC_ERROR', 0.
        if not math.isfinite(cost):
            return base, len(costs), 'FALLBACK_NONFINITE', 0.
        costs.append((cost, mapping))
    before_selection = clock()
    if before_selection >= stop:
        return base, len(costs), 'FALLBACK_RANK_BUDGET', 0.
    selected = _bounded_hybrid(base_order, costs, width, protected)
    finished = clock()
    if finished >= stop:
        return base, len(costs), 'FALLBACK_RANK_BUDGET', finished - before_selection
    return selected, len(costs), 'COMPLETE', finished - before_selection


def configuration(arm):
    if arm == 'C':
        return rank.configuration('norm_r2', 1)
    if arm == 'L':
        return {**rank.configuration('norm_r2', 1), 'method': ARM_L,
                'shortlist': 'norm_r2_top16_then_unselected_loo_top16_then_norm_r2_fill',
                'loo_sort_budget_s': RANK_BUDGET_S,
                'loo_fallback': 'complete_original_top32'}
    if arm == 'J':
        return joint.configuration()
    if arm == 'R':
        return {**joint.configuration(), 'method': ARM_R,
                'incumbents': 'own_k2_fit_rescored_with_all_three_epochs',
                'execution_order': 'per_original_beam_mapping_k2_then_k3',
                'tie_break': 'joint_before_incumbent_then_lexicographic_mapping'}
    raise ValueError('Unknown development arm')


def middle_document(batch, tracking, camera):
    """Rebuild the original middle observations with endpoint provenance checks."""
    if batch.exposures != joint.ENDPOINTS or tracking['opaque_id'] != batch.scene_id:
        raise ValueError('Scene or K=2 exposure changed')
    flags = json.loads(batch.raw_receipt_json)['quality_flags']
    [variant] = [v for v in tracking['variants'] if v['threshold'] == THRESHOLD]
    inverse = np.linalg.inv(camera.intrinsics)
    sides, missing = {}, {}
    for side, ids in (('A', batch.ids_a), ('B', batch.ids_b)):
        frames = [f for f in tracking['frames'] if f['camera'] == side and f['frame'] in (22, 30, 38)]
        by_frame = {f['frame']: f for f in frames}
        if len(by_frame) != len(frames) or any(f['timestamp_s'] != 2*f['frame'] for f in frames):
            raise ValueError('Duplicated or off-grid original exposure')
        tracks = variant['tracking'][side]['tracks']
        by_id = {t['track_id']: t for t in tracks}
        if len(by_id) != len(tracks):
            raise ValueError('Duplicated original track')
        rows, absent, seen = [], [], set()
        originals = flags[f'original_observations_{side.lower()}']
        for col, tid in enumerate(ids):
            track = by_id[tid]
            if track['stable'] is not True:
                raise ValueError('Original admitted track no longer stable')
            refs = track['observations']
            ref_by_frame = {r[0]: r for r in refs}
            if len(refs) != len(ref_by_frame):
                raise ValueError('Multiple original references in one exposure')
            for epoch, frame_id in enumerate((22, 38)):
                i, j, frame, peak = _reference(by_frame, ref_by_frame[frame_id], THRESHOLD)
                _, _, _, _, provenance = _measurement(peak, camera, inverse)
                if originals[epoch][col] != {'frame': i, 'peak': j, 'timestamp_s': frame['timestamp_s'], **provenance}:
                    raise ValueError('Endpoint provenance differs from admitted observations')
            if 30 not in by_frame or 30 not in ref_by_frame:
                absent.append(tid)
                continue
            _, peak_id, _, peak = _reference(by_frame, ref_by_frame[30], THRESHOLD)
            if peak_id in seen:
                raise ValueError('Middle detection is assigned to multiple tracks')
            seen.add(peak_id)
            bearing, covariance, _, _, provenance = _measurement(peak, camera, inverse)
            rows.append({'track_id': tid, 'peak': peak_id,
                         'source_measurement_sha256': sha256(canonical_json(provenance)).hexdigest(),
                         'bearing': bearing.tolist(), 'covariance': covariance.tolist()})
        sides[side], missing[side] = rows, absent
    if any(missing.values()):
        return None, missing
    doc = {'version': joint.VERSION, 'scene_id': batch.scene_id, 'k2_input_sha256': batch.input_hash,
           'exposure': asdict(joint.MIDDLE), 'sides': sides}
    joint.attach_middle(batch, doc)
    return doc, missing


def _diagnostics(n):
    return {'timed_out': False, 'last_phase': 'ranking', 'mappings_possible': math.factorial(n),
            'mappings_started': 0, 'mappings_completed': 0, 'refinement_attempts': 0,
            'refinement_errors': 0, 'mapping_seeds': [], 'rank_wall_s': None}


def _prediction(batch, method, input_hash, diag, ranked, beam, fits, start):
    fits.sort(key=lambda row: (row[0], row[1]))
    mapping, best = fits[0][1:] if fits else ((), {})
    diag.update(mappings_ranked=len(ranked), feasible_mappings=len(fits),
                ranked_beam=[{'mapping_columns': list(p), 'rank_J': cost} for cost, p in beam],
                candidates=[{'mapping_columns': list(p), **row} for _, p, row in fits])
    return {'scene_id': batch.scene_id, 'input_hash': input_hash, 'method': method,
            'objective_version': rank.v1.VERSION, 'confirmation_policy': 'candidate_only',
            'state': 'candidate_only' if fits else 'undetermined',
            'reason_codes': (['SOLVER_TIMEOUT'] if diag['timed_out'] else []) + ([] if fits else ['NO_FEASIBLE_CANDIDATE']),
            'predicted_mapping': [[a, batch.ids_b[j]] for a, j in zip(batch.ids_a, mapping)],
            'J': best.get('J'), 'q': best.get('q'), 'pose': best.get('pose'),
            'top2_gap': fits[1][0] - fits[0][0] if len(fits) > 1 else None,
            'elapsed_s': time.monotonic() - start, 'diagnostics': diag}


def solve_l(batch, *, deadline):
    """Use the fixed hybrid only after complete and finite LOO enumeration."""
    if not isinstance(batch, CandidateBatch) or len(batch.ids_a) not in SUPPORTED_N or len(batch.ids_a) != len(batch.ids_b):
        raise ValueError('Expected an admitted K=2 batch')
    if not math.isfinite(deadline):
        raise ValueError('Expected a finite deadline')
    start = time.monotonic()
    stop = min(deadline, start + rank.v1.BUDGET_S)
    n = len(batch.ids_a)
    diag, ranked, beam, fits = _diagnostics(n), [], [], []
    diag.update(loo_state='NOT_STARTED', loo_mappings_evaluated=0, loo_selection_s=0.)
    try:
        ranked.extend(rank._rankings(batch, 'norm_r2', stop))
        ranked.sort()
        if len(ranked) != math.factorial(n):
            raise ValueError('Original ranking is incomplete')
        original = [mapping for _, mapping in ranked]
        selected, count, state, elapsed = _bounded_loo(
            n, lambda p: leave_one_track_out_cost(batch, p), original,
            rank.v1.BEAM_WIDTH, PROTECTED_WIDTH, min(stop, start + RANK_BUDGET_S))
        diag.update(loo_state=state, loo_mappings_evaluated=count, loo_selection_s=elapsed,
                    last_phase='refinement', rank_wall_s=time.monotonic() - start)
        costs = {mapping: cost for cost, mapping in ranked}
        beam = [(costs[mapping], mapping) for mapping in selected]
        for cost, mapping in beam:
            rank.v1._check(stop)
            diag['mappings_started'] += 1
            fit = rank._fit_mapping(batch, mapping, cost, stop, 1, diag)
            if fit is not None:
                fits.append((fit['J'], mapping, fit))
            diag['mappings_completed'] += 1
        diag['last_phase'] = 'complete'
    except rank.v1.DeadlineExceeded:
        diag['timed_out'] = True
    return _prediction(batch, ARM_L, batch.input_hash, diag, ranked, beam, fits, start)


def rescore_incumbent(fit, observations):
    rotation, translation = (np.asarray(fit['pose'][key], dtype=float) for key in ('R', 't'))
    value, positive, depth = rank.v1._evaluate(rotation, translation, observations)
    if not math.isfinite(value.J) or not math.isfinite(value.q):
        raise ValueError('Non-finite incumbent score')
    if not positive:
        return None
    return rank.v1._pose_row(rotation, translation, value, depth, 'incumbent:' + fit['source'],
                             nfev=fit['nfev'], success=fit['local_stop_success'])


def solve_r(batch, *, deadline):
    """Produce and rescore this process's K=2 fits alongside its K=3 fits."""
    if not isinstance(batch, joint.JointBatch) or not math.isfinite(deadline):
        raise ValueError('Expected registered K=3 observations and a finite deadline')
    start = time.monotonic()
    stop = min(deadline, start + rank.v1.BUDGET_S)
    diag, ranked, beam, winners, traces = _diagnostics(len(batch.ids_a)), [], [], {}, []
    diag.update(incumbents_evaluated=0, incumbents_positive=0, joint_candidates=0)
    try:
        ranked.extend(rank._rankings(batch.k2, 'norm_r2', stop))
        beam = sorted(ranked)[:rank.v1.BEAM_WIDTH]
        diag.update(last_phase='refinement', rank_wall_s=time.monotonic() - start)
        for cost, mapping in beam:
            rank.v1._check(stop)
            diag['mappings_started'] += 1
            old = rank._fit_mapping(batch.k2, mapping, cost, stop, 1, diag)
            if old is not None:
                rank.v1._check(stop)
                diag['incumbents_evaluated'] += 1
                incumbent = rescore_incumbent(old, batch.observations(mapping))
                if incumbent is not None:
                    diag['incumbents_positive'] += 1
                    winners[mapping] = incumbent
            rank.v1._check(stop)
            fitted = joint.fit_mapping(batch, mapping, cost, stop, diag, traces)
            if fitted is not None:
                diag['joint_candidates'] += 1
                if mapping not in winners or fitted['J'] <= winners[mapping]['J']:
                    winners[mapping] = fitted
            diag['mappings_completed'] += 1
        diag['last_phase'] = 'complete'
    except rank.v1.DeadlineExceeded:
        diag['timed_out'] = True
    fits = [(fit['J'], mapping, fit) for mapping, fit in winners.items()]
    return _prediction(batch.k2, ARM_R, batch.input_hash, diag, ranked, beam, fits, start)
