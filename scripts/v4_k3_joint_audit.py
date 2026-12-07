"""Replay common seed choices, all-epoch feasibility and output selection."""

from collections import Counter
import math

import numpy as np

from dualstar.baselines import g0_v4_k3_joint as method
from v4_candidate_artifacts import require


def replay_pose(row, observations):
    r, t = (np.asarray(row['pose'][k]) for k in ('R', 't'))
    require(r.shape == (3, 3) and t.shape == (3,) and np.allclose(r.T @ r, np.eye(3), rtol=0, atol=1e-12)
            and math.isclose(np.linalg.det(r), 1., rel_tol=0, abs_tol=1e-12)
            and math.isclose(np.linalg.norm(t), 1., rel_tol=0, abs_tol=1e-12), 'Unexpected local pose')
    value, _, depth = method.v1._evaluate(r, t, observations)
    sample = method.control._sample(method.v1._pose_row(r, t, value, depth, row['source'], nfev=row['nfev'],
                                                        success=row['local_stop_success']))
    require(sample == row, 'Joint objective or all-epoch depth witness did not replay')
    return row['J'] is not None and depth['positive_depth']


def audit_trace(batch, pred, traces, ref):
    d, old = pred['diagnostics'], ref['prediction']['diagnostics']
    require(d['mappings_possible'] == old['mappings_possible']
            and (d['ranked_beam'] == old['ranked_beam'] if d['rank_wall_s'] is not None else not d['ranked_beam'])
            and d['mapping_seeds'] == old['mapping_seeds'][:len(traces)]
            and len(traces) == len(d['mapping_seeds']), 'Ranking or five-point subset changed')
    counts, candidates = Counter(), []
    for j, (cur, base) in enumerate(zip(traces, ref['mapping_traces'][:len(traces)], strict=True)):
        mapping = tuple(cur['mapping_columns'])
        obs = batch.observations(mapping)
        complete = j < d['mappings_completed']
        require(cur['complete'] is complete and cur['mapping_columns'] == base['mapping_columns']
                and cur['rank_J'] == base['rank_J'] and len(cur['seeds']) <= len(base['seeds'])
                and (not complete or len(cur['seeds']) == len(base['seeds'])), 'Incomplete or reassigned mapping trace')
        pairs = list(zip(cur['seeds'], base['seeds'][:len(cur['seeds'])], strict=True))
        ready = complete or any(s['pool_rank'] is not None or s['refinement'] is not None for s, _ in pairs)
        require(not ready or len(pairs) == len(base['seeds']), 'Ranked a partial seed pool')
        fits, attempted = [], []
        counts['seeds'] += len(pairs)
        for a, b in pairs:
            require(a['index'] == b['index'] and a['initial'] == b['initial']
                    and a['pool_rank'] == (b['pool_rank'] if ready else None), 'A K=2 seed or its ranking changed')
            attempt, initial = a['refinement'], a['fit_initial']
            if attempt is None:
                require(a['refinement_rank'] is None and initial is None, 'Unselected seed has a K=3 fit')
                continue
            require(a['refinement_rank'] == b['refinement_rank'] and a['refinement_rank'] is not None,
                    'Selected a different seed or refinement order')
            place, idx = a['refinement_rank'], a['index']
            attempted.append(place)
            state = attempt['state']
            require(state in {'finished', 'numeric_error', 'deadline'} and type(attempt['residual_calls']) is int
                    and attempt['residual_calls'] >= 0 and (state != 'deadline' or (not complete and d['timed_out'])),
                    'Invalid local refit terminal')
            counts['attempts'] += 1
            counts['residual_calls'] += attempt['residual_calls']
            if initial is not None:
                require(all(initial[k] == b['initial'][k] for k in ('pose', 'source', 'nfev', 'local_stop_success')),
                        'K=3 initial evaluation changed the K=2 start')
                if replay_pose(initial, obs):
                    fits.append((initial, idx, 'initial', place, 0))
            if state == 'finished':
                end = attempt['endpoint']
                require(initial is not None and 1 <= end['nfev'] <= method.v1.MAX_NFEV
                        and attempt['residual_calls'] >= end['nfev'] and end['source'] == f"refined:{initial['source']}"
                        and end['local_stop_success'] == (attempt['scipy_status'] > 0), 'Invalid endpoint record')
                counts['finished'] += 1
                counts['max_nfev_hits'] += attempt['scipy_status'] == 0 and end['nfev'] == method.v1.MAX_NFEV
                if replay_pose(end, obs):
                    fits.append((end, idx, 'refined', place, 1))
            else:
                require('endpoint' not in attempt, 'Unfinished refit returned an endpoint')
                counts['numeric_errors'] += state == 'numeric_error'
        require(sorted(attempted) == list(range(1, len(attempted) + 1))
                and (not complete or len(attempted) == sum(b['refinement'] is not None for _, b in pairs)), 'Refit budget changed')
        best = min(fits, key=lambda row: (row[0]['J'], row[3], row[4]), default=None) if complete else None
        require(cur['retained'] == ({'seed_index': best[1], 'stage': best[2]} if best else None),
                'Retained fit does not replay from K=3 initial and final points')
        if best:
            candidates.append({'mapping_columns': list(mapping), **best[0]})
    require(sorted(candidates, key=lambda r: (r['J'], r['mapping_columns'])) == d['candidates']
            and counts['attempts'] == d['refinement_attempts'] and counts['numeric_errors'] == d['refinement_errors'],
            'Joint candidates or solver totals do not replay')
    return {k: counts[k] for k in ('seeds', 'attempts', 'finished', 'max_nfev_hits', 'numeric_errors', 'residual_calls')}
