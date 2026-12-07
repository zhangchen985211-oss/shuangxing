"""Preserve the v4 U beam and fit only the novel fixed-S proposals."""

import math
import time

from dualstar.baselines import g0_v4_pose_assignment_iterative as proposal
from dualstar.baselines import g0_v4_static_pose_dev as static
from dualstar.baselines import g0_v4_uniform_refit as uniform


g0, rank = uniform.g0, uniform.rank
METHOD = 'g0-v4-uniform-refit-static-pose-append-dev-v1'
MAX_APPEND = proposal.WIDTH - proposal.PROTECTED
FALLBACK = ('deadline_fallback', 'numeric_fallback')


def configuration():
    base = uniform.configuration()
    return {**base, 'method': METHOD, 'incumbent_method': base['method'],
            'proposal_method': static.configuration()['method'],
            'proposal_mappings': proposal.MAPPING_BUDGET, 'pose_branches': proposal.POSE_BUDGET,
            'protected_prefix': proposal.PROTECTED, 'max_append': MAX_APPEND,
            'append_policy': 'fixed_S_minus_original_U_atomic',
            'append_failure': 'preserve_U_prediction_and_record_failure'}


def _mapping(row):
    return tuple(row['mapping_columns'])


def _propose(batch, beam, stop, receipt):
    ranked = sorted(rank._rankings(batch, 'norm_r2', stop))
    original = [(row['rank_J'], _mapping(row)) for row in beam]
    if len(original) != proposal.WIDTH or ranked[:proposal.WIDTH] != original:
        raise ValueError('Fixed S and U rankings differ')
    a, ta = rank._normalize(batch.rays_a.bearing)
    b, tb = rank._normalize(batch.rays_b.bearing)
    pairs = proposal.fixed._all_pair_observations(batch)
    pool = proposal._pool(batch, ranked, a, ta, b, tb, pairs, feedback=False, deadline=stop)
    original_mappings = tuple(mapping for _, mapping in original)
    kept = set(original_mappings)
    novel = tuple(mapping for mapping in pool.proposed if mapping not in kept)
    count = len(novel)
    if (count > MAX_APPEND or len(set(novel)) != count or len(kept) != proposal.WIDTH
            or pool.proposed != (*original_mappings[:proposal.PROTECTED], *novel,
                                 *original_mappings[proposal.PROTECTED:proposal.WIDTH-count])
            or pool.pose_evaluations != proposal.POSE_BUDGET
            or len(pool.expanded_mappings) != proposal.MAPPING_BUDGET):
        raise ValueError('Invalid fixed S proposal receipt')
    receipt.update(pose_branches=pool.pose_evaluations, feasible_poses=pool.feasible_poses,
                   mappings_expanded=len(pool.expanded_mappings))
    costs = {mapping: cost for cost, mapping in ranked}
    return [{'mapping_columns': list(mapping), 'rank_J': costs[mapping]} for mapping in novel]


def _fit_additions(batch, proposed, anchor, stop, receipt):
    handoff = [anchor]
    stats = receipt['baseline_fits']
    for row in proposed:
        g0._check(stop)
        fit = rank._fit_mapping(batch, _mapping(row), row['rank_J'], stop, 1, stats)
        if stats['refinement_errors']:
            raise FloatingPointError('Appended mapping seed fit reported an error')
        if fit is not None:
            handoff.append({**fit, 'mapping_columns': row['mapping_columns']})
    # _expand uses handoff[0] as the second center for all mappings. This is
    # the same pre-uniform C incumbent that U used for its own 32 mappings.
    fits = uniform._expand(batch, proposed, handoff, stop, receipt)
    if [row['mapping_columns'] for row in receipt['per_mapping']] != [row['mapping_columns'] for row in proposed]:
        raise ValueError('Append fit receipt does not cover the proposed mappings in order')
    if any(row['starts'] != uniform.STARTS_PER_MAPPING or row['errors'] for row in receipt['per_mapping']):
        raise FloatingPointError('Appended mapping uniform fit did not complete cleanly')
    mapped = {_mapping(row) for row in fits}
    if (len(mapped) != len(fits) or not mapped <= {_mapping(row) for row in proposed}
            or any(not math.isfinite(row['J']) or not math.isfinite(row['q'])
                   or row['depth']['positive_depth'] is not True for row in fits)):
        raise ValueError('Invalid feasible fit from the appended pool')
    return fits


def _publish(batch, base, proposed, fits, receipt):
    diag = base['diagnostics']
    candidates = sorted([*diag['candidates'], *fits], key=lambda row: (row['J'], _mapping(row)))
    winner = candidates[0]
    stats = receipt['baseline_fits']
    return {**base,
            'predicted_mapping': [[a, batch.ids_b[j]] for a, j in zip(batch.ids_a, _mapping(winner), strict=True)],
            'J': winner['J'], 'q': winner['q'], 'pose': winner['pose'],
            'top2_gap': candidates[1]['J'] - winner['J'] if len(candidates) > 1 else None,
            'diagnostics': {**diag, 'ranked_beam': [*diag['ranked_beam'], *proposed], 'candidates': candidates,
                            'mappings_started': diag['mappings_started'] + len(proposed),
                            'mappings_completed': diag['mappings_completed'] + len(proposed),
                            'mapping_seeds': [*diag['mapping_seeds'], *stats['mapping_seeds']],
                            'refinement_attempts': diag['refinement_attempts'] + stats['refinement_attempts'],
                            'feasible_mappings': len(candidates)}}


def solve(batch, *, deadline=None):
    if deadline is not None and not math.isfinite(deadline):
        raise ValueError('Expected a finite monotonic deadline')
    start = time.monotonic()
    stop = min(start + g0.BUDGET_S, deadline) if deadline is not None else start + g0.BUDGET_S
    base = uniform.solve(batch, deadline=stop)
    extension_start = time.monotonic()
    receipt = {'state': 'base_not_candidate', 'phase': 'base', 'exception_type': None,
               'proposed': [], 'committed': [], 'per_mapping': [], 'base_winner_columns': None,
               'pose_branches': 0, 'mappings_expanded': 0, 'feasible_poses': 0,
               'baseline_fits': {'mapping_seeds': [], 'refinement_attempts': 0, 'refinement_errors': 0}}
    output = base
    diag = base['diagnostics']
    if base['state'] == 'candidate_only' and not diag['timed_out']:
        receipt['base_winner_columns'] = diag['candidates'][0]['mapping_columns']
        try:
            receipt['phase'] = 'proposal'
            g0._check(stop)
            proposed = _propose(batch, diag['ranked_beam'], stop, receipt)
            receipt['proposed'] = proposed
            if proposed:
                receipt['phase'] = 'fit'
                anchor = diag['uniform_refit']['baseline_candidates'][0]
                fits = _fit_additions(batch, proposed, anchor, stop, receipt)
                combined = _publish(batch, base, proposed, fits, receipt)
                g0._check(stop)
                output = combined
                receipt.update(state='complete', committed=proposed)
            else:
                g0._check(stop)
                receipt['state'] = 'no_novel'
        except g0.DeadlineExceeded:
            receipt.update(state='deadline_fallback', exception_type='DeadlineExceeded')
        except Exception as error:
            # The optional extension cannot invalidate a completed U. The
            # development gate separately treats every such fallback as a failure.
            receipt.update(state='numeric_fallback', exception_type=type(error).__name__)
    finish = time.monotonic()
    receipt['elapsed_s'] = finish - extension_start
    return {**output, 'method': METHOD, 'elapsed_s': finish - start,
            'diagnostics': {**output['diagnostics'], 'candidate_append': receipt}}
