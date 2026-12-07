"""Development-only joint refit; all ranking and seed choices still use K=2."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import math
import time

import numpy as np

from dualstar.baselines import g0_v4_seed_trace as control
from dualstar.geometry.essential import tangent_basis
from dualstar.geometry.objective_v2 import CovariantPairs, CovariantRays
from dualstar.io.v4_candidate import SUPPORTED_N, CandidateBatch, canonical_json
from dualstar.io.v4_reader import ExposurePair

ARM = 'k3_joint'
VERSION = 'v4-fixed-k2-beam-k3-joint-v1'
MIDDLE = ExposurePair(60., 30, 30, 60., 60.)
ENDPOINTS = (ExposurePair(44., 22, 22, 44., 44.), ExposurePair(76., 38, 38, 76., 76.))
v1 = control.v1


def configuration():
    return {**control.configuration(), 'method': VERSION, 'fit_epochs_s': [44., 60., 76.],
            'ranking_and_seed_input': 'original_K2_endpoints_only'}


@dataclass(frozen=True, eq=False)
class JointBatch:
    k2: CandidateBatch
    a: CovariantRays
    b: CovariantRays
    input_hash: str

    @property
    def ids_a(self):
        return self.k2.ids_a

    @property
    def ids_b(self):
        return self.k2.ids_b

    def observations(self, mapping):
        return CovariantPairs(self.a, self.b, tuple(mapping))


def attach_middle(batch, document):
    """Require the original middle exposure and exact K=2 track column order."""
    if (not isinstance(batch, CandidateBatch) or batch.exposures != ENDPOINTS
            or set(document) != {'version', 'scene_id', 'k2_input_sha256', 'exposure', 'sides'}
            or document['version'] != VERSION or document['scene_id'] != batch.scene_id
            or document['k2_input_sha256'] != batch.input_hash or document['exposure'] != asdict(MIDDLE)
            or set(document['sides']) != {'A', 'B'}):
        raise ValueError('Middle receipt is not bound to the registered scene and exposure')
    n = len(batch.ids_a)
    if n not in SUPPORTED_N or len(batch.ids_b) != n:
        raise ValueError('Invalid K=2 track dimensions')
    rays = []
    for side, ids, old in (('A', batch.ids_a, batch.rays_a), ('B', batch.ids_b, batch.rays_b)):
        rows = document['sides'][side]
        if (len(old.bearing) != 2*n or len(rows) != n or
                any(set(r) != {'track_id', 'peak', 'source_measurement_sha256', 'bearing', 'covariance'}
                    or type(r['track_id']) is not int or type(r['peak']) is not int or r['peak'] < 0
                    or not isinstance(r['source_measurement_sha256'], str)
                    or len(r['source_measurement_sha256']) != 64
                    or any(c not in '0123456789abcdef' for c in r['source_measurement_sha256']) for r in rows)
                or tuple(r['track_id'] for r in rows) != ids or len({r['peak'] for r in rows}) != n):
            raise ValueError('Missing, duplicated or reordered middle track observations')
        b = np.asarray([r['bearing'] for r in rows], dtype=float)
        if b.shape != (n, 3) or not np.isfinite(b).all() or np.any(b[:, 2] <= 0):
            raise ValueError('Invalid middle bearings')
        mid = CovariantRays(b, tangent_basis(b), np.asarray([r['covariance'] for r in rows], dtype=float))
        rays.append(CovariantRays(*(np.concatenate((getattr(old, k)[:n], getattr(mid, k), getattr(old, k)[n:]))
                                    for k in ('bearing', 'tangent', 'covariance'))))
    return JointBatch(batch, *rays, sha256(canonical_json(document)).hexdigest())


def fit_mapping(batch, mapping, cost, stop, diag, traces):
    end, obs = batch.k2.observations(mapping), batch.observations(mapping)
    seeds, info = control.base.pose_seeds(end, input_hash=batch.k2.input_hash, global_seed=v1.SEED,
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
    for i, (r, t, src) in enumerate(seeds):
        v1._check(stop)
        value, feasible, depth = v1._evaluate(r, t, end)
        initial = control._sample(v1._pose_row(r, t, value, depth, src))
        trace['seeds'].append({'index': i, 'initial': initial, 'pool_rank': None, 'refinement_rank': None,
                               'refinement': None, 'fit_initial': None})
        if math.isfinite(value.J):
            pool.append((not feasible, value.J, i))
    pool.sort()
    for place, (_, _, i) in enumerate(pool, 1):
        trace['seeds'][i]['pool_rank'] = place

    fits = []
    for place, (_, _, i) in enumerate(pool[:v1.REFINE_SEEDS], 1):
        v1._check(stop)
        r, t, src = seeds[i]
        attempt = {'state': 'in_progress', 'residual_calls': 0}
        row = trace['seeds'][i]
        row.update(refinement_rank=place, refinement=attempt)
        diag['refinement_attempts'] += 1
        try:
            value, positive, depth = v1._evaluate(r, t, obs)
            initial = v1._pose_row(r, t, value, depth, src)
            row['fit_initial'] = control._sample(initial)
            if positive and math.isfinite(value.J):
                fits.append((initial, i, 'initial'))
            fit = control._refine(r, t, obs, src, stop, attempt)
        except v1.DeadlineExceeded:
            attempt['state'] = 'deadline'
            raise
        except control.NUMERIC_ERRORS as exc:
            attempt.update(state='numeric_error', error_type=type(exc).__name__)
            diag['refinement_errors'] += 1
            continue
        if fit is not None:
            fits.append((fit, i, 'refined'))
    trace['complete'] = True
    best = min(fits, key=lambda row: row[0]['J'], default=None)
    if best is None:
        return None
    row, index, stage = best
    trace['retained'] = {'seed_index': index, 'stage': stage}
    return row


def ordered_fits(fits):
    return sorted(fits, key=lambda row: (row[0], row[1]))


def solve(batch, *, deadline=None):
    if not isinstance(batch, JointBatch) or (deadline is not None and not math.isfinite(deadline)):
        raise ValueError('Expected registered K=3 observations and a finite deadline')
    start = time.monotonic()
    stop = start + v1.BUDGET_S if deadline is None else min(start + v1.BUDGET_S, deadline)
    ranked, beam, traces, fits = [], [], [], []
    diag = {'timed_out': False, 'last_phase': 'ranking', 'mappings_possible': math.factorial(len(batch.ids_a)),
            'mappings_started': 0, 'mappings_completed': 0, 'refinement_attempts': 0, 'refinement_errors': 0,
            'mapping_seeds': [], 'rank_wall_s': None}
    try:
        ranked.extend(control.base._rankings(batch.k2, control.ARM, stop))
        beam = sorted(ranked)[:v1.BEAM_WIDTH]
        diag.update(last_phase='refinement', rank_wall_s=time.monotonic() - start)
        for cost, mapping in beam:
            v1._check(stop)
            diag['mappings_started'] += 1
            fit = fit_mapping(batch, mapping, cost, stop, diag, traces)
            if fit is not None:
                fits.append((fit['J'], mapping, fit))
            diag['mappings_completed'] += 1
        diag['last_phase'] = 'complete'
    except v1.DeadlineExceeded:
        diag['timed_out'] = True
    fits = ordered_fits(fits)
    mapping, best = fits[0][1:] if fits else ((), {})
    diag.update(mappings_ranked=len(ranked), feasible_mappings=len(fits),
                ranked_beam=[{'mapping_columns': list(p), 'rank_J': cost} for cost, p in beam],
                candidates=[{'mapping_columns': list(p), **r} for _, p, r in fits])
    pred = {'scene_id': batch.k2.scene_id, 'input_hash': batch.input_hash, 'method': VERSION,
            'objective_version': v1.VERSION, 'confirmation_policy': 'candidate_only',
            'state': 'candidate_only' if fits else 'undetermined',
            'reason_codes': (['SOLVER_TIMEOUT'] if diag['timed_out'] else []) + ([] if fits else ['NO_FEASIBLE_CANDIDATE']),
            'predicted_mapping': [[a, batch.ids_b[j]] for a, j in zip(batch.ids_a, mapping)],
            'J': best.get('J'), 'q': best.get('q'), 'pose': best.get('pose'),
            'top2_gap': fits[1][0] - fits[0][0] if len(fits) > 1 else None,
            'elapsed_s': time.monotonic() - start, 'diagnostics': diag}
    return pred, [float(cost) for cost, _ in ranked], traces
