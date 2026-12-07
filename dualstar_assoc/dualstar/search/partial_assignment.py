"""One-to-one partial assignment with explicit per-vertex penalties."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
import math
from numbers import Real

from .assignment import integer_assignment

Edge = tuple[int, int]


@dataclass(frozen=True)
class PartialAssignment:
    edges: tuple[Edge, ...]
    J: Fraction | None
    alternative_edges: tuple[Edge, ...] | None = None

    @property
    def feasible(self) -> bool:
        return self.J is not None

    @property
    def tied(self) -> bool:
        return self.alternative_edges is not None

    @property
    def association_state(self) -> str:
        return "candidate_only" if self.edges else "undetermined"


def _ratio(value: Real) -> tuple[int, int]:
    if isinstance(value, bool) or not isinstance(value, Real) or value < 0:
        raise ValueError("Costs and penalties must be finite nonnegative binary64 values")
    try:
        cost = float(value)
    except OverflowError as exc:
        raise ValueError("Cost or penalty exceeds binary64 range") from exc
    if not math.isfinite(cost):
        raise ValueError("Costs and penalties must be finite nonnegative binary64 values")
    return cost.as_integer_ratio()


def solve_partial_assignment(costs: Mapping[Edge, float], penalties_a: Mapping[int, float],
                             penalties_b: Mapping[int, float], *, require_full: bool = False) -> PartialAssignment:
    """Minimize summed edge costs plus both sides' unselected penalties.

    The penalty keys are the complete vertex sets; absent edges are forbidden.
    J is the exact sum of the converted binary64 inputs, not a pose or identity
    certificate. In the full-bijection control no vertex can pay a penalty.
    Sorted IDs make the representative stable; an A vertex's unselected
    column sorts before every B column, so an optimal empty mapping stays empty.
    """
    if any(type(i) is not int or i < 0 for side in (penalties_a, penalties_b) for i in side):
        raise ValueError("Track IDs must be nonnegative integers")
    ids_a, ids_b = tuple(sorted(penalties_a)), tuple(sorted(penalties_b))
    na, nb = len(ids_a), len(ids_b)
    penalties = [_ratio(penalties_a[i]) for i in ids_a] + [_ratio(penalties_b[j]) for j in ids_b]
    ratios = {}
    for edge, cost in costs.items():
        if (not isinstance(edge, tuple) or len(edge) != 2 or any(type(i) is not int for i in edge)
                or edge[0] not in penalties_a or edge[1] not in penalties_b):
            raise ValueError("Every edge must join complete A and B vertices")
        ratios[edge] = _ratio(cost)
    if require_full and na != nb:
        return PartialAssignment((), None)
    if not na and not nb:
        return PartialAssignment((), Fraction(0))

    # Binary64 denominators are powers of two. A common exact scale avoids
    # quantization, rounding the objective sum, or using a tie tolerance.
    scale = max((d for _, d in (*penalties, *ratios.values())), default=1)
    integer_penalties = [n * (scale // d) for n, d in penalties]
    edge_costs = {edge: n * (scale // d) for edge, (n, d) in ratios.items()}
    real_rows = [[edge_costs.get((a, b)) for b in ids_b] for a in ids_a]
    if require_full:
        matrix, offset = real_rows, 0
    else:
        # Columns: one private dummy per A, then the real B vertices. Rows:
        # real A vertices, then one private dummy per B. A selected edge frees
        # a pair of dummy vertices that can be joined at zero cost.
        matrix = [[integer_penalties[i] if j == i else None for j in range(na)] + row
                  for i, row in enumerate(real_rows)]
        matrix += [[0] * na + [integer_penalties[na + i] if j == i else None for j in range(nb)]
                   for i in range(nb)]
        offset = na

    def real_edges(mapping: tuple[int, ...]) -> tuple[Edge, ...]:
        return tuple((a, ids_b[j - offset]) for a, j in zip(ids_a, mapping) if j >= offset)

    best = integer_assignment(matrix)
    if not best.feasible:
        return PartialAssignment((), None)
    chosen = real_edges(best.mapping)
    cost = Fraction(best.integer_cost, scale)
    # Any different real edge set changes at least one real A row, including
    # transitions from that row's unmatched dummy to a real B column. Only
    # deleting selected real edges would miss ties with strict supersets.
    for i, j in enumerate(best.mapping[:na]):
        alternative = integer_assignment(matrix, forbidden=((i, j),))
        if alternative.feasible and alternative.integer_cost == best.integer_cost:
            return PartialAssignment(chosen, cost, real_edges(alternative.mapping))
    return PartialAssignment(chosen, cost)
