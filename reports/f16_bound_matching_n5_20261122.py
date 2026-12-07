"""Exact integer maximum matching for the N<=5 artificial search extension."""
from functools import lru_cache


@lru_cache(maxsize=4096)
def maximum_matching(shape, graph):
    """Return the maximum-cardinality matching, breaking ties lexicographically.

    The row-by-row bitmask DP is independent of numerical pose proposals.
    Edges may be missing and the two sides need not have the same size.
    """
    n_a, n_b = shape
    if not (1 <= n_a <= 5 and 1 <= n_b <= 5):
        raise ValueError("Bound matching only supports 1..5 tracks per side")
    rows = [0] * n_a
    for i, j in graph:
        if not (0 <= i < n_a and 0 <= j < n_b):
            raise ValueError("Edge outside the registered F16 graph")
        rows[i] |= 1 << j

    @lru_cache(maxsize=None)
    def visit(i, used):
        if i == n_a:
            return ()
        best = visit(i + 1, used)
        available = rows[i] & ~used
        while available:
            bit = available & -available
            candidate = ((i, bit.bit_length() - 1),) + visit(i + 1, used | bit)
            if (-len(candidate), candidate) < (-len(best), best):
                best = candidate
            available ^= bit
        return best

    return visit(0, 0)
