"""Synthetic-only timing screen for the exact v2 shortlist, not a solver arm."""

import argparse
from itertools import permutations
import json
from math import factorial, isfinite
import resource
from time import monotonic


RANK_BUDGET_S = 30.0  # Screening cap, not the formal full-scene wall contract.
MEMORY_BYTES = 2**31
SEED = 841301


def artificial_batch(n):
    import numpy as np
    from scipy.spatial.transform import Rotation

    from dualstar.geometry.essential import tangent_basis
    from dualstar.geometry.objective_v2 import CovariantRays
    from dualstar.io.v4_candidate import CandidateBatch

    rng = np.random.default_rng(SEED)
    points = rng.uniform([-.08, -.08, 1.], [.08, .08, 2.], (n, 3))
    a = np.concatenate((points, points + rng.uniform(-.02, .02, (n, 3))))
    rotation = Rotation.from_rotvec([.017, -.039, .012]).as_matrix()
    b = (a @ rotation.T + [.13, -.027, .04]).reshape(2, n, 3)
    b = b[:, rng.permutation(n)].reshape(-1, 3)

    def rays(xyz):
        bearing = xyz / np.linalg.norm(xyz, axis=1, keepdims=True)
        basis = tangent_basis(bearing)
        scale = rng.uniform(2e-5, 8e-5, (2*n, 1))
        perturbation = scale * rng.normal(size=(2*n, 2))
        bearing = bearing + np.einsum('mij,mj->mi', basis, perturbation)
        bearing /= np.linalg.norm(bearing, axis=1, keepdims=True)
        return CovariantRays(bearing, tangent_basis(bearing), scale[:, :, None]**2 * np.eye(2))

    return CandidateBatch('S1004', 'b'*64, (), tuple(range(n)), tuple(range(n, 2*n)), rays(a), rays(b), b'')


def _bounded_hybrid(base_order, loo_costs, width, protected):
    """Same frozen v2 ordering, without collecting unused candidates."""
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
        raise ValueError('Hybrid shortlist is not a fixed-size unique shortlist')
    return selected


def _bounded_loo(n, score, base_order, width, protected, stop, *, clock=monotonic):
    base = list(base_order[:width])
    if n < 6:
        return base, 0, 'FALLBACK_N_LT_6', 0.0
    costs = []
    for mapping in permutations(range(n)):
        if clock() >= stop:
            return base, len(costs), 'FALLBACK_RANK_BUDGET', 0.0
        cost = score(mapping)
        if not isfinite(cost):
            return base, len(costs), 'FALLBACK_NONFINITE', 0.0
        costs.append((cost, mapping))
    before_selection = clock()
    if before_selection >= stop:
        return base, len(costs), 'FALLBACK_RANK_BUDGET', 0.0
    selected = _bounded_hybrid(base_order, costs, width, protected)
    finished = clock()
    if finished >= stop:
        return base, len(costs), 'FALLBACK_RANK_BUDGET', finished - before_selection
    return selected, len(costs), 'COMPLETE', finished - before_selection


def probe(n):
    import audit_v4_loo_rank_artificial_20261123 as gate
    from threadpoolctl import threadpool_info

    pools = [pool['num_threads'] for pool in threadpool_info()]
    if not pools or set(pools) != {1}:
        raise ValueError('Resource check requires single-thread numerical libraries')
    batch = artificial_batch(n)
    start = monotonic()
    stop = start + RANK_BUDGET_S
    old = list(gate.baseline._rankings(batch, 'norm_r2', stop))
    if len(old) != factorial(n):
        raise ValueError('Baseline ranking is incomplete; cannot use a partial fallback')
    base_order = [mapping for _, mapping in sorted(old)]
    base = base_order[:gate.BEAM_WIDTH]
    baseline_s = monotonic() - start

    selected, evaluated, state, shortlist_s = _bounded_loo(
        n, lambda mapping: gate.leave_one_track_out_cost(batch, mapping),
        base_order, gate.BEAM_WIDTH, gate.PROTECTED_WIDTH, stop,
    )
    total_s = monotonic() - start
    assert len(selected) == len(set(selected)) == gate.BEAM_WIDTH
    assert selected[:gate.PROTECTED_WIDTH] == base[:gate.PROTECTED_WIDTH]
    if state == 'COMPLETE':
        assert evaluated == len(old)
    else:
        assert selected == base
    return {'N': n, 'seed': SEED, 'state': state, 'baseline_rank_s': baseline_s,
            'total_rank_s': total_s, 'shortlist_s': shortlist_s, 'baseline_mappings': len(old),
            'loo_mappings': evaluated, 'added_mappings': len(set(selected) - set(base)),
            'returned_baseline': selected == base,
            'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            'rank_budget_s': RANK_BUDGET_S, 'address_space_bytes': MEMORY_BYTES, 'library_threads': pools}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('n', type=int, choices=(5, 6, 7, 8))
    args = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY_BYTES, MEMORY_BYTES))
    print(json.dumps(probe(args.n), sort_keys=True, allow_nan=False))
