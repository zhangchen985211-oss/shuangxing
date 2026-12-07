"""Single-factor local-fit variant that retains the best visited feasible pose.

The mapping ranking, seed generation, seed order, four-seed limit, objective and
resource budget are inherited from the frozen norm_r2 path. During each local
fit this module observes only accepted optimizer iterates (not trial points or
finite differences) and can retain a positive-depth intermediate witness.
"""

import math
import time

import numpy as np

from dualstar.baselines import g0_v4_seed_trace as common
from dualstar.io.v4_candidate import CandidateBatch, SUPPORTED_N

VERSION = 'v4-g0-best-feasible-v1'
ARM = 'best_feasible_path'
base = common.base
v1 = common.v1
NUMERIC_ERRORS = (ValueError, np.linalg.LinAlgError, FloatingPointError)


def configuration():
    cfg = common.configuration()
    cfg.update(method='g0-v4-best-feasible-path-v1', local_selection='best_accepted_positive_depth_iterate')
    return cfg


def _finite(value):
    return float(value) if math.isfinite(value) else None


def _sample(row):
    return {**row, 'J': _finite(row['J']), 'q': _finite(row['q'])}


def _refine(r, t, obs, source, stop, attempt):
    basis = v1.tangent_basis(t)
    best = None
    x0 = np.zeros(5)
    previous = x0

    def residual(z):
        v1._check(stop)
        attempt['residual_calls'] += 1
        rotation, translation = v1._pose(z, r, t, basis)
        return v1.residual_components(v1.essential_from_pose(rotation, translation), obs)[2]

    def observe(intermediate_result):
        nonlocal best, previous
        v1._check(stop)
        attempt['callbacks'] += 1
        z = intermediate_result.x
        if np.array_equal(z, previous):
            return  # TRF can call back with an unchanged iterate.
        previous = z.copy()
        attempt['accepted_iterates'] += 1
        white = intermediate_result.fun
        j = float(white @ white)
        rotation, translation = v1._pose(z, r, t, basis)
        positive, _, _, _ = v1.check_positive_depth(rotation, translation, obs)
        nit, nfev = int(intermediate_result.nit), int(intermediate_result.nfev)
        attempt['accepted_path'].append([nit, nfev, _finite(j), positive])
        if positive and math.isfinite(j):
            attempt['feasible_iterates'] += 1
            if best is None or j < best[0]:
                best = (j, rotation, translation, nit, nfev)

    fit = v1.least_squares(residual, x0, method='trf', jac='2-point', max_nfev=v1.MAX_NFEV,
                           ftol=v1.TOL, xtol=v1.TOL, gtol=v1.TOL, callback=observe)
    v1._check(stop)
    endpoint_r, endpoint_t = v1._pose(fit.x, r, t, basis)
    value, feasible, depth = v1._evaluate(endpoint_r, endpoint_t, obs)
    endpoint = v1._pose_row(endpoint_r, endpoint_t, value, depth, f'refined:{source}',
                            nfev=int(fit.nfev), success=bool(fit.success))
    usable = feasible and math.isfinite(value.J)
    path = None
    if best is not None and (not usable or best[0] < value.J):
        j, rotation, translation, nit, nfev = best
        value_at_path, positive, depth_at_path = v1._evaluate(rotation, translation, obs)
        if not positive or value_at_path.J != j:
            raise ValueError('Accepted-iterate witness did not replay')
        path = v1._pose_row(rotation, translation, value_at_path, depth_at_path, f'intermediate:{source}',
                            nfev=int(fit.nfev), success=bool(fit.success))
        attempt['retained_iterate'] = {'iteration': nit, 'nfev_at_iterate': nfev, 'pose_row': path}
    attempt.update(state='finished', scipy_status=int(fit.status), scipy_message=str(fit.message),
                   optimality=_finite(fit.optimality), endpoint=_sample(endpoint))
    return path if path is not None else (endpoint if usable else None)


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
                                 'seed_count': len(seeds), 'subset_indices': [r['subset'] for r in info['virtual_cameras']]})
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
        attempt = {'state': 'in_progress', 'residual_calls': 0, 'callbacks': 0, 'accepted_iterates': 0,
                   'feasible_iterates': 0, 'accepted_path': [], 'retained_iterate': None}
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
            stage = 'refined_path' if attempt['retained_iterate'] is not None else 'refined'
            fits.append((fit, i, stage))

    trace['complete'] = True
    best = min(fits, key=lambda row: row[0]['J'], default=None)
    if best is None:
        return None
    row, i, stage = best
    trace['retained'] = {'seed_index': i, 'stage': stage}
    return row


def solve(batch, *, deadline=None):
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
        ranked.extend(base._rankings(batch, 'norm_r2', stop))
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
