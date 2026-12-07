"""Diagnostic mirror of the frozen norm_r2 single-subset fitter.

The normal solver and its source hashes stay untouched. This path makes the
same numerical calls and records the discarded endpoints as well as the
retained ones. A development run must match every frozen non-timing output.
"""

import math
import time

import numpy as np

from dualstar.baselines import g0_v4_rank as base
from dualstar.io.v4_candidate import CandidateBatch, SUPPORTED_N

VERSION = 'v4-g0-seed-trace-v1'
ARM = 'norm_r2'
v1 = base.v1
NUMERIC_ERRORS = (ValueError, np.linalg.LinAlgError, FloatingPointError)


def configuration():
    return base.configuration(ARM, 1)


def _finite(value):
    return float(value) if math.isfinite(value) else None


def _sample(row):
    return {**row, 'J': _finite(row['J']), 'q': _finite(row['q'])}


def _refine(r, t, obs, source, stop, attempt):
    """Mirror v1._refine, observing its result before the depth filter."""
    basis = v1.tangent_basis(t)

    def residual(z):
        v1._check(stop)
        attempt['residual_calls'] += 1
        rotation, translation = v1._pose(z, r, t, basis)
        return v1.residual_components(v1.essential_from_pose(rotation, translation), obs)[2]

    fit = v1.least_squares(residual, np.zeros(5), method='trf', jac='2-point', max_nfev=v1.MAX_NFEV,
                           ftol=v1.TOL, xtol=v1.TOL, gtol=v1.TOL)
    v1._check(stop)
    attempt.update(scipy_status=int(fit.status), scipy_message=str(fit.message), optimality=_finite(fit.optimality))
    endpoint_r, endpoint_t = v1._pose(fit.x, r, t, basis)
    value, feasible, depth = v1._evaluate(endpoint_r, endpoint_t, obs)
    row = v1._pose_row(endpoint_r, endpoint_t, value, depth, f'refined:{source}',
                       nfev=int(fit.nfev), success=bool(fit.success))
    attempt.update(state='finished', endpoint=_sample(row))
    return row if feasible and np.isfinite(value.J) else None


def _fit_mapping(batch, mapping, cost, stop, diag, traces):
    obs = batch.observations(mapping)
    seeds, info = base.pose_seeds(obs, input_hash=batch.input_hash, global_seed=v1.SEED,
                                seed_family=v1.METHOD, five_point_subsets=1, deadline=stop)
    if info['timed_out']:
        raise v1.DeadlineExceeded
    trace = {'mapping_columns': list(mapping), 'rank_J': cost, 'seeds': [], 'retained': None, 'complete': False}
    traces.append(trace)
    diag['mapping_seeds'].append({'mapping_columns': list(mapping), 'rank_J': cost,
                                 'linear_rank': (info['linear'] or {}).get('rank'),
                                 'five_point_subsets': info['five_point_subsets'], 'roots': info['five_point_roots'],
                                 'seed_count': len(seeds),
                                 'subset_indices': [r['subset'] for r in info['virtual_cameras']]})
    pool = []
    for i, (r, t, source) in enumerate(seeds):
        v1._check(stop)
        value, feasible, depth = v1._evaluate(r, t, obs)
        initial = v1._pose_row(r, t, value, depth, source)
        trace['seeds'].append({'index': i, 'initial': _sample(initial), 'pool_rank': None,
                               'refinement_rank': None, 'refinement': None})
        if math.isfinite(value.J):
            pool.append((not feasible, value.J, i, initial))
    pool.sort()
    for place, (_, _, i, _) in enumerate(pool, 1):
        trace['seeds'][i]['pool_rank'] = place

    fits = []
    for place, (nonpositive, _, i, initial) in enumerate(pool[:v1.REFINE_SEEDS], 1):
        v1._check(stop)
        if not nonpositive:
            fits.append((initial, i, 'initial'))
        diag['refinement_attempts'] += 1
        attempt = {'state': 'in_progress', 'residual_calls': 0}
        trace['seeds'][i].update(refinement_rank=place, refinement=attempt)
        try:
            fit = _refine(*seeds[i][:2], obs, seeds[i][2], stop, attempt)
        except v1.DeadlineExceeded:
            attempt['state'] = 'deadline'
            raise
        except NUMERIC_ERRORS as exc:
            attempt.update(state='numeric_error', error_type=type(exc).__name__)
            diag['refinement_errors'] += 1
            continue
        if fit is not None:
            fits.append((fit, i, 'refined'))

    trace['complete'] = True
    best = min(fits, key=lambda row: row[0]['J'], default=None)
    if best is None:
        return None
    row, i, stage = best
    trace['retained'] = {'seed_index': i, 'stage': stage}
    return row


def solve(batch, *, deadline=None):
    """Return the original prediction schema, exhaustive costs and sidecar traces."""
    if (not isinstance(batch, CandidateBatch) or (n := len(batch.ids_a)) not in SUPPORTED_N
            or n != len(batch.ids_b) or any(len(r.bearing) != 2*n for r in (batch.rays_a, batch.rays_b))):
        raise ValueError('Expected an admitted K=2 v4 CandidateBatch')
    if deadline is not None and not math.isfinite(deadline):
        raise ValueError('Expected a finite monotonic deadline')
    cfg = configuration()
    start = time.monotonic()
    stop = start + v1.BUDGET_S if deadline is None else min(start + v1.BUDGET_S, deadline)
    ranked, fits, beam, traces = [], [], [], []
    diag = {'timed_out': False, 'last_phase': 'ranking', 'mappings_possible': math.factorial(n),
            'mappings_started': 0, 'mappings_completed': 0, 'refinement_attempts': 0, 'refinement_errors': 0,
            'mapping_seeds': [], 'rank_wall_s': None}
    try:
        ranked.extend(base._rankings(batch, ARM, stop))
        beam = sorted(ranked)[:v1.BEAM_WIDTH]
        diag.update(last_phase='refinement', rank_wall_s=time.monotonic() - start)
        for cost, mapping in beam:
            v1._check(stop)
            diag['mappings_started'] += 1
            fit = _fit_mapping(batch, mapping, cost, stop, diag, traces)
            if fit is not None:
                fits.append((fit['J'], mapping, fit))
            diag['mappings_completed'] += 1
        diag['last_phase'] = 'complete'
    except v1.DeadlineExceeded:
        diag['timed_out'] = True
    fits.sort(key=lambda row: (row[0], row[1]))
    mapping, best = fits[0][1:] if fits else ((), {})
    diag.update(mappings_ranked=len(ranked), feasible_mappings=len(fits),
                ranked_beam=[{'mapping_columns': list(p), 'rank_J': cost} for cost, p in beam],
                candidates=[{'mapping_columns': list(p), **row} for _, p, row in fits])
    pred = {'scene_id': batch.scene_id, 'input_hash': batch.input_hash, 'method': cfg['method'],
            'objective_version': cfg['objective_version'], 'confirmation_policy': 'candidate_only',
            'state': 'candidate_only' if fits else 'undetermined',
            'reason_codes': (['SOLVER_TIMEOUT'] if diag['timed_out'] else []) + ([] if fits else ['NO_FEASIBLE_CANDIDATE']),
            'predicted_mapping': [[a, batch.ids_b[j]] for a, j in zip(batch.ids_a, mapping)],
            'J': best.get('J'), 'q': best.get('q'), 'pose': best.get('pose'),
            'top2_gap': fits[1][0] - fits[0][0] if len(fits) > 1 else None,
            'elapsed_s': time.monotonic() - start, 'diagnostics': diag}
    return pred, [float(cost) for cost, _ in ranked], traces
