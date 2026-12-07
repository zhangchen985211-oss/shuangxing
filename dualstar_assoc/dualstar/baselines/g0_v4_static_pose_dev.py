"""Development-only G0 variant: change the 32-slot shortlist, not its fitter."""

import math
import time

from dualstar.baselines import g0_v4_pose_assignment_iterative as proposal
from dualstar.baselines import g0_v4_rank as rank
from dualstar.io.v4_candidate import CandidateBatch, SUPPORTED_N


def configuration():
    return {**rank.configuration('norm_r2', 1), 'method': 'g0-v4-static-pose-dev-v1',
            'shortlist': 'static_positive_depth_two_endpoint_assignment',
            'proposal_mappings': proposal.MAPPING_BUDGET, 'pose_branches': proposal.POSE_BUDGET,
            'protected_prefix': proposal.PROTECTED, 'width': proposal.WIDTH}


def solve(batch, *, deadline=None):
    if (not isinstance(batch, CandidateBatch) or (n := len(batch.ids_a)) not in SUPPORTED_N
            or n != len(batch.ids_b) or tuple(e.target_s for e in batch.exposures) != (44., 76.)
            or any(len(r.bearing) != 2*n for r in (batch.rays_a, batch.rays_b))):
        raise ValueError('Expected the admitted two-endpoint CandidateBatch')
    if deadline is not None and not math.isfinite(deadline):
        raise ValueError('Expected a finite deadline')
    start = time.monotonic()
    stop = start + rank.v1.BUDGET_S if deadline is None else min(start + rank.v1.BUDGET_S, deadline)
    diag = {'timed_out': False, 'last_phase': 'ranking', 'mappings_possible': math.factorial(n),
            'mappings_started': 0, 'mappings_completed': 0, 'refinement_attempts': 0, 'refinement_errors': 0,
            'mapping_seeds': [], 'rank_wall_s': None, 'static_pose': None}
    ranked, beam, fits = [], [], []
    try:
        ranked.extend(rank._rankings(batch, 'norm_r2', stop))
        ranked.sort()
        diag['last_phase'] = 'shortlist'
        a, ta = rank._normalize(batch.rays_a.bearing)
        b, tb = rank._normalize(batch.rays_b.bearing)
        all_pairs = proposal.fixed._all_pair_observations(batch)
        pool = proposal._pool(batch, ranked, a, ta, b, tb, all_pairs, feedback=False, deadline=stop)
        cost_by_mapping = {p: cost for cost, p in ranked}
        beam = [(cost_by_mapping[p], p) for p in pool.proposed]
        original = tuple(p for _, p in ranked[:proposal.WIDTH])
        diag['static_pose'] = {'original_beam': [list(p) for p in original],
                               'pose_branches': pool.pose_evaluations, 'feasible_poses': pool.feasible_poses,
                               'mappings_expanded': len(pool.expanded_mappings),
                               'slots_replaced': len(set(pool.proposed) - set(original))}
        diag.update(last_phase='refinement', rank_wall_s=time.monotonic() - start)
        for cost, p in beam:
            rank.v1._check(stop)
            diag['mappings_started'] += 1
            fit = rank._fit_mapping(batch, p, cost, stop, 1, diag)
            if fit is not None:
                fits.append((fit['J'], p, fit))
            diag['mappings_completed'] += 1
        rank.v1._check(stop)
        diag['last_phase'] = 'complete'
    except rank.v1.DeadlineExceeded:
        diag['timed_out'] = True
        fits.clear()  # An incomplete shortlist cannot contribute to the open development score.
    fits.sort(key=lambda row: (row[0], row[1]))
    mapping, best = fits[0][1:] if fits else ((), {})
    cfg = configuration()
    diag.update(mappings_ranked=len(ranked), feasible_mappings=len(fits),
                ranked_beam=[{'mapping_columns': list(p), 'rank_J': cost} for cost, p in beam],
                candidates=[{'mapping_columns': list(p), **row} for _, p, row in fits])
    return {'scene_id': batch.scene_id, 'input_hash': batch.input_hash, 'method': cfg['method'],
            'objective_version': cfg['objective_version'], 'confirmation_policy': 'candidate_only',
            'state': 'candidate_only' if fits else 'undetermined',
            'reason_codes': (['SOLVER_TIMEOUT'] if diag['timed_out'] else []) + ([] if fits else ['NO_FEASIBLE_CANDIDATE']),
            'predicted_mapping': [[a, batch.ids_b[j]] for a, j in zip(batch.ids_a, mapping)],
            'J': best.get('J'), 'q': best.get('q'), 'pose': best.get('pose'),
            'top2_gap': fits[1][0] - fits[0][0] if len(fits) > 1 else None,
            'elapsed_s': time.monotonic() - start, 'diagnostics': diag}
