"""Independent exact-integer assignment verifier using bitmask DP.

This evaluator-only module imports no solver or search code. It provides an
independent minimum and canonical mapping for N<=8, including structural
missing edges and competition against an incumbent mapping.
"""

from __future__ import annotations

from numbers import Integral


def assignment_dp(costs, *, forbidden=(), exclude_mapping=None):
    matrix = tuple(tuple(row) for row in costs)
    n = len(matrix)
    if n < 1 or n > 8 or any(len(row) != n for row in matrix):
        raise ValueError("Independent assignment DP supports square matrices with N in [1,8]")
    if any(v is not None and (isinstance(v, bool) or not isinstance(v, Integral))
           for row in matrix for v in row):
        raise ValueError("DP costs must be integers or None")
    banned = set()
    for row, column in forbidden:
        if type(row) is not int or type(column) is not int or not (0 <= row < n and 0 <= column < n):
            raise ValueError("Invalid forbidden edge")
        banned.add((row, column))
    if exclude_mapping is not None:
        incumbent = tuple(exclude_mapping)
        if (len(incumbent) != n or any(isinstance(v, bool) or not isinstance(v, Integral) for v in incumbent)
                or sorted(incumbent) != list(range(n))):
            raise ValueError("exclude_mapping must be a permutation")
    else:
        incumbent = None
    # An additional Boolean tracks whether the prefix differs from incumbent.
    # This checks competition directly instead of reproducing N banned-edge solves.
    state = {(0, False): (0, ())}
    for row in range(n):
        next_state = {}
        for (mask, differs), (total, mapping) in state.items():
            for column in range(n):
                value = matrix[row][column]
                if mask & (1 << column) or (row, column) in banned or value is None:
                    continue
                new_differs = differs or (incumbent is not None and column != incumbent[row])
                key = (mask | (1 << column), new_differs)
                proposal = (total + int(value), mapping + (column,))
                if key not in next_state or proposal < next_state[key]:
                    next_state[key] = proposal
        state = next_state
    candidates = [value for (mask, differs), value in state.items()
                  if mask == (1 << n)-1 and (incumbent is None or differs)]
    if not candidates:
        return {"feasible": False, "integer_cost": None, "mapping": None}
    cost, mapping = min(candidates)
    return {"feasible": True, "integer_cost": cost, "mapping": mapping}
