"""Exact-integer Hungarian relaxation; missing edges have a structural None."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from numbers import Integral
import sys
from typing import Iterable, Sequence

import numpy as np


@dataclass(frozen=True)
class AssignmentResult:
    feasible: bool
    mapping: tuple[int, ...] | None
    integer_cost: int | None
    row_potentials: tuple[int, ...] | None
    column_potentials: tuple[int, ...] | None
    dual_verified: bool


def _matrix(costs: Sequence[Sequence[int | None]]) -> tuple[tuple[int | None, ...], ...]:
    rows = tuple(tuple(row) for row in costs)
    if not rows or any(len(row) != len(rows) for row in rows):
        raise ValueError("Assignment requires a nonempty square cost matrix")
    if any(value is not None and (isinstance(value, bool) or not isinstance(value, Integral))
           for row in rows for value in row):
        raise ValueError("Costs must be exact integers or None for deleted edges")
    return tuple(tuple(None if x is None else int(x) for x in row) for row in rows)


def _hungarian_core(matrix: Sequence[Sequence[int | None]]) -> AssignmentResult:
    matrix = [list(row) for row in matrix]
    n = len(matrix)
    # One-based primal-dual shortest augmenting-path Hungarian algorithm.
    # None means unreachable. No numeric sentinel represents a forbidden edge.
    u, v, p, way = [0]*(n+1), [0]*(n+1), [0]*(n+1), [0]*(n+1)
    for row in range(1, n+1):
        p[0] = row
        column0 = 0
        minimum: list[int | None] = [None]*(n+1)
        used = [False]*(n+1)
        while True:
            used[column0] = True
            row0 = p[column0]
            delta, column1 = None, None
            for column in range(1, n+1):
                if used[column]:
                    continue
                cost = matrix[row0-1][column-1]
                if cost is not None:
                    reduced = cost - u[row0] - v[column]
                    if minimum[column] is None or reduced < minimum[column]:
                        minimum[column] = reduced
                        way[column] = column0
                if minimum[column] is not None and (delta is None or minimum[column] < delta):
                    delta, column1 = minimum[column], column
            if delta is None or column1 is None:
                return AssignmentResult(False, None, None, None, None, False)
            for column in range(n+1):
                if used[column]:
                    u[p[column]] += delta
                    v[column] -= delta
                elif minimum[column] is not None:
                    minimum[column] -= delta
            column0 = column1
            if p[column0] == 0:
                break
        while True:
            column1 = way[column0]
            p[column0] = p[column1]
            column0 = column1
            if column0 == 0:
                break
    mapping = [-1]*n
    for column in range(1, n+1):
        mapping[p[column]-1] = column-1
    if sorted(mapping) != list(range(n)) or any(matrix[i][j] is None for i, j in enumerate(mapping)):
        raise AssertionError("Hungarian returned an invalid primal assignment")
    total = sum(matrix[i][j] for i, j in enumerate(mapping))
    dual_feasible = all(u[i+1]+v[j+1] <= matrix[i][j] for i in range(n) for j in range(n)
                        if matrix[i][j] is not None)
    tight = all(u[i+1]+v[j+1] == matrix[i][j] for i, j in enumerate(mapping))
    if not dual_feasible or not tight or total != sum(u[1:])+sum(v[1:]):
        raise AssertionError("Hungarian exact primal-dual verification failed")
    return AssignmentResult(True, tuple(mapping), total, tuple(u[1:]), tuple(v[1:]), True)


def integer_assignment(costs: Sequence[Sequence[int | None]], *,
                       forbidden: Iterable[tuple[int, int]] = ()) -> AssignmentResult:
    """Solve an exact integer assignment; ties select the lexicographically first map.

    Two Hungarian solves determine the ordinary optimum and a canonical
    representative. Exact integer place values encode a secondary mapping
    objective smaller than one primary cost unit. The original unperturbed
    primal/dual conditions are rechecked for the representative.
    """
    matrix = [list(row) for row in _matrix(costs)]
    n = len(matrix)
    for row, column in forbidden:
        if type(row) is not int or type(column) is not int or not (0 <= row < n and 0 <= column < n):
            raise ValueError("Forbidden edge indices are out of range")
        matrix[row][column] = None
    optimum = _hungarian_core(matrix)
    if not optimum.feasible:
        return optimum
    target = optimum.integer_cost
    base = max(n, 2)
    multiplier = base**n
    canonical_costs = [[None if cost is None else cost*multiplier + column*base**(n-1-row)
                        for column, cost in enumerate(matrix[row])] for row in range(n)]
    canonical = _hungarian_core(canonical_costs)
    if not canonical.feasible:
        raise AssertionError("Tie canonicalization removed a feasible assignment")
    mapping = canonical.mapping
    if sum(matrix[i][column] for i, column in enumerate(mapping)) != target:
        raise AssertionError("Lexicographic assignment changed the optimum")
    u, v = optimum.row_potentials, optimum.column_potentials
    dual_feasible = all(u[i]+v[j] <= matrix[i][j] for i in range(n) for j in range(n)
                        if matrix[i][j] is not None)
    tight = all(u[i]+v[column] == matrix[i][column] for i, column in enumerate(mapping))
    if not dual_feasible or not tight or sum(u)+sum(v) != target:
        raise AssertionError("Canonical primal failed exact dual verification")
    return AssignmentResult(True, mapping, target, u, v, True)


def quantize_lower_costs(costs, *, scale_bits: int = 32) -> tuple[tuple[int, ...], ...]:
    """Down-quantize each exact binary64 input without rounded float scaling."""
    if type(scale_bits) is not int or not 0 <= scale_bits <= 64:
        raise ValueError("scale_bits must be an integer between 0 and 64")
    matrix = np.asarray(costs, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Expected a nonempty square matrix")
    if not np.all(np.isfinite(matrix)) or np.any(matrix < 0):
        raise ValueError("Lower costs must be finite and nonnegative")
    result = []
    for row in matrix:
        quantized = []
        for value in row:
            numerator, denominator = float(value).as_integer_ratio()
            quantized.append((numerator << scale_bits) // denominator)
        result.append(tuple(quantized))
    return tuple(result)


def lower_cost_float(integer_cost: int, *, scale_bits: int = 32) -> float:
    """Return a binary64 value no greater than an exact nonnegative scaled cost."""
    if type(integer_cost) is not int or integer_cost < 0 or type(scale_bits) is not int or not 0 <= scale_bits <= 64:
        raise ValueError("Expected a nonnegative integer cost and scale_bits in [0,64]")
    exact = Fraction(integer_cost, 1 << scale_bits)
    try:
        value = float(exact)
    except OverflowError:
        return sys.float_info.max
    if not math.isfinite(value):
        return sys.float_info.max
    if Fraction.from_float(value) > exact:
        value = math.nextafter(value, -math.inf)
    return value


@dataclass(frozen=True)
class CompetitionResult:
    ordinary: AssignmentResult
    competing: AssignmentResult
    forbidden_edge_results: tuple[AssignmentResult, ...]


def competition_assignment(costs, incumbent: Sequence[int]) -> CompetitionResult:
    """Minimize over all mappings other than incumbent by deleting each edge."""
    matrix = _matrix(costs)
    n = len(matrix)
    incumbent = tuple(incumbent)
    if any(isinstance(x, bool) or not isinstance(x, Integral) for x in incumbent):
        raise ValueError("Incumbent must be a permutation")
    incumbent = tuple(int(x) for x in incumbent)
    if len(incumbent) != n or sorted(incumbent) != list(range(n)):
        raise ValueError("Incumbent must be a permutation")
    ordinary = integer_assignment(matrix)
    banned = tuple(integer_assignment(matrix, forbidden=((i, j),)) for i, j in enumerate(incumbent))
    feasible = [result for result in banned if result.feasible]
    competing = min(feasible, key=lambda result: (result.integer_cost, result.mapping)) if feasible else AssignmentResult(False, None, None, None, None, False)
    return CompetitionResult(ordinary, competing, banned)
