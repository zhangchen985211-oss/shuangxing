"""One covariance-weighted rank-two refit for the v4 shortlist, not a pose bound."""

from itertools import permutations
import math
import time

import numpy as np

from dualstar.baselines import g0_v4_rank as base
from dualstar.geometry.objective_v2 import V_FLOOR, objective_v2
from dualstar.io.v4_candidate import CandidateBatch, SUPPORTED_N

CONTROL = 'norm_r2'
VARIANT = 'norm_r2_cov1_min'
ARMS = (CONTROL, VARIANT)
EPS = np.finfo(float).eps


def configuration(arm):
    cfg = base.configuration(CONTROL, 1)
    if arm == VARIANT:
        cfg.update(method='g0-v4-rank-norm-r2-cov1-min-v1',
                   ranking='min_norm_r2_and_one_frozen_variance_weighted_rank2_refit_objective_v2')
    elif arm != CONTROL:
        raise ValueError('Unknown covariance ranking arm')
    return cfg


def _unit_frobenius(matrix):
    norm = np.linalg.norm(matrix)
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError('Invalid rank-two sorting matrix')
    return matrix * (math.sqrt(2.) / norm)


def _weighted_design(a, b, obs, variances):
    # xhat=T@u/u_z: convert its algebraic residual back to the unit-bearing
    # residual before applying the fixed r2 variance weights. Common scale is free.
    weight = obs.bearing_a[:, 2] * obs.bearing_b[:, 2] / np.sqrt(np.maximum(variances, V_FLOOR))
    if not np.isfinite(variances).all() or not np.isfinite(weight).all() or np.any(weight <= 0):
        raise ValueError('Invalid covariance ranking weights')
    design = (a[:, :, None] * b[:, None, :]).reshape(-1, 9)
    return design * (weight / weight.max())[:, None]


def _weighted_rank2(a, ta, b, tb, obs, variances):
    design = _weighted_design(a, b, obs, variances)
    _, s, vh = np.linalg.svd(design, full_matrices=False)
    tol = EPS * max(design.shape) * s[0]
    if s[-2] <= tol or s[-2] - s[-1] <= tol:
        return None  # no unique, numerically resolved one-dimensional direction
    u, d, v = np.linalg.svd(vh[-1].reshape(3, 3, order='F'))
    if d[1] <= 3 * EPS * d[0]:
        return None  # a numerically rank-one refit is not used
    d[-1] = 0.
    return _unit_frobenius(tb.T @ ((u * d) @ v) @ ta)


def _cost(value):
    if not math.isfinite(value) or value < 0:
        raise ValueError('Invalid proxy cost')
    return value


def rankings(batch, arm, stop):
    if arm == CONTROL:
        yield from base._rankings(batch, CONTROL, stop)
        return
    if arm != VARIANT:
        raise ValueError('Unknown covariance ranking arm')
    a, ta = base._normalize(batch.rays_a.bearing)
    b, tb = base._normalize(batch.rays_b.bearing)
    for mapping in permutations(range(len(batch.ids_a))):
        base.v1._check(stop)
        obs = batch.observations(mapping)
        matched_b = b[obs.order_b]
        f0 = _unit_frobenius(base._rank2_matrix(a, ta, matched_b, tb))
        old = objective_v2(f0, obs)
        score = _cost(old.J)
        f1 = _weighted_rank2(a, ta, matched_b, tb, obs, old.variances)
        if f1 is not None:
            score = min(score, _cost(objective_v2(f1, obs).J))
        yield score, mapping


def solve(batch, arm, *, deadline=None):
    """Use the frozen ranking-ablation control flow and original fitter in both arms.

    The second return item is the exhaustive cost prefix in lexicographic order;
    it is copied outside the solver timer. A timeout is not a completed prediction.
    """
    cfg = configuration(arm)
    if not isinstance(batch, CandidateBatch) or len(batch.ids_a) not in SUPPORTED_N or len(batch.ids_a) != len(batch.ids_b):
        raise ValueError('Expected an admitted v4 CandidateBatch')
    if deadline is not None and not math.isfinite(deadline):
        raise ValueError('Expected a finite monotonic deadline')
    start = time.monotonic()
    stop = start + cfg['budget_s'] if deadline is None else min(start + cfg['budget_s'], deadline)
    ranked, fits, beam = [], [], []
    diag = {'timed_out': False, 'last_phase': 'ranking', 'mappings_possible': math.factorial(len(batch.ids_a)),
            'mappings_started': 0, 'mappings_completed': 0, 'refinement_attempts': 0, 'refinement_errors': 0,
            'mapping_seeds': [], 'rank_wall_s': None}
    try:
        ranked.extend(rankings(batch, arm, stop))
        beam = sorted(ranked)[:cfg['beam_width']]
        diag.update(last_phase='refinement', rank_wall_s=time.monotonic() - start)
        for cost, mapping in beam:
            base.v1._check(stop)
            diag['mappings_started'] += 1
            fit = base._fit_mapping(batch, mapping, cost, stop, cfg['five_point_subsets'], diag)
            if fit is not None:
                fits.append((fit['J'], mapping, fit))
            diag['mappings_completed'] += 1
        diag['last_phase'] = 'complete'
    except base.v1.DeadlineExceeded:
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
    return pred, [value for value, _ in ranked]
