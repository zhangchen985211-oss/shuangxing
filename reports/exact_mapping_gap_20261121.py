"""Exact global competing-mapping lower bound for small diagnostic scenes.

The numerical proposal supplies only a dyadic shift per wrong permutation.
This module reconstructs the Gram matrices from the public binary64 input.
It neither imports an eigensolver nor assumes the supplied shifts are valid.
"""

from __future__ import annotations

from fractions import Fraction
from itertools import permutations
from pathlib import Path
import hashlib

from dualstar.evaluation.exact_bound_replay import _binary_fraction, _read_raw_scene
from dualstar.evaluation.exact_candidate_replay import _dot, _raw_vectors


SHIFT_BITS = 80
_DIM = 9


def _permutation(mapping, n):
    if (not isinstance(mapping, (list, tuple)) or len(mapping) != n
            or any(type(column) is not int for column in mapping)
            or set(mapping) != set(range(n))):
        raise ValueError("Expected a full permutation of B columns")
    return tuple(mapping)


def _gram_term(a, b):
    # vec(b a^T) in row-major order. Ray normalization radicals cancel.
    design = [b_component * a_component for b_component in b for a_component in a]
    norm_product = _dot(a, a) * _dot(b, b)
    return tuple(tuple(design[i] * design[j] / norm_product for j in range(i + 1))
                 for i in range(_DIM))


def _positive_shift(gram_terms, shift):
    """Test G - shift I by successive exact symmetric Schur complements."""
    lower = [[sum((term[i][j] for term in gram_terms), Fraction(0))
              - (shift if i == j else 0) for j in range(i + 1)] for i in range(_DIM)]
    for k in range(_DIM):
        pivot = lower[k][k]
        if pivot <= 0:
            return False
        for i in range(k + 1, _DIM):
            factor = lower[i][k] / pivot
            for j in range(k + 1, i + 1):
                lower[i][j] -= factor * lower[j][k]
    return True


def replay_competition_lower(public_path: Path, incumbent_columns, shifts, *,
                             expected_input_sha256: str, v_floor: float = 1e-24) -> dict:
    """Recompute every competitor's lower bound, for N=5, K in {2,3}.

    An invalid positive shift and an explicit zero both contribute a safe
    zero. A missing/duplicate/malformed row rejects the whole roster. A
    positive result alone says nothing about incumbent feasibility or cost.
    """
    floor = _binary_fraction(v_floor, "variance floor")
    if floor <= 0:
        raise ValueError("The variance floor must be positive")
    scene = _read_raw_scene(public_path, sqrt_bits=192)
    input_hash = scene["input_sha256"]
    if input_hash != expected_input_sha256:
        raise ValueError("Public input hash differs from the expected frozen input")
    n, k = scene["n"], scene["k"]
    if n != 5:
        raise ValueError("This exhaustive geometry diagnostic is restricted to N=5")
    incumbent = _permutation(incumbent_columns, n)
    competitors = set(permutations(range(n))) - {incumbent}
    if not isinstance(shifts, list) or len(shifts) != len(competitors):
        raise ValueError("Expected one shift for every competing permutation")
    scale = 1 << SHIFT_BITS
    roster = {}
    for row in shifts:
        if not isinstance(row, dict) or set(row) != {"mapping_columns", "shift_numerator"}:
            raise ValueError("Malformed shift row")
        mapping = _permutation(row["mapping_columns"], n)
        numerator = row["shift_numerator"]
        if (mapping not in competitors or mapping in roster
                or type(numerator) is not int or not 0 <= numerator <= k*n*scale):
            raise ValueError("Invalid or duplicate competitor shift")
        roster[mapping] = numerator
    raw = _raw_vectors(public_path, scene)
    ids_a, ids_b = scene["ids_a"], scene["ids_b"]
    terms = [[[_gram_term(raw[e, "A", i], raw[e, "B", j]) for j in ids_b]
              for i in ids_a] for e in range(k)]
    # ||E||_2 = 1 and ||E||_F^2 = 2 for E=[unit t]_x R. Each projected
    # gradient norm is at most 1, so every safe variance is <= v_max.
    v_max = max(2*scene["sigma_a"][0][0]**2, floor)
    results = []
    min_pair = None
    for mapping, numerator in sorted(roster.items()):
        shift = Fraction(numerator, scale)
        proved = shift > 0 and _positive_shift(
            [terms[e][i][j] for e in range(k) for i, j in enumerate(mapping)], shift)
        lower = 2*shift / v_max if proved else Fraction(0)
        results.append({"mapping_columns": list(mapping), "shift_numerator": numerator,
                        "positive_shift_proved": proved, "lower_exact": str(lower)})
        pair = (lower, mapping)
        min_pair = pair if min_pair is None else min(pair, min_pair)
    if hashlib.sha256(Path(public_path).read_bytes()).hexdigest() != input_hash:
        raise ValueError("Public input changed during exact competition replay")
    lower, weakest = min_pair
    return {"schema_version": "exact-gram-competition-replay-v1", "input_sha256": input_hash,
            "n": n, "k": k, "incumbent_columns": list(incumbent), "shift_bits": SHIFT_BITS,
            "variance_upper_exact": str(v_max), "v_floor_exact": str(floor),
            "permutation_count": len(results), "positive_count": sum(r["positive_shift_proved"] for r in results),
            "rejected_positive_shift_count": sum(r["shift_numerator"] > 0 and not r["positive_shift_proved"]
                                                 for r in results),
            "minimum_lower_exact": str(lower), "weakest_bound_mapping_columns": list(weakest),
            "competitors": results}
