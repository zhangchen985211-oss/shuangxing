"""Exact local zero witnesses for aligned, normalized-ray joint bounds.

Reuses the evaluator's validated dyadic input, not solver coefficients. A
failed search for corner signs is inconclusive and needs full rational replay.
"""

from __future__ import annotations

import hashlib
from itertools import combinations, product
from pathlib import Path

from .assignment_verifier import assignment_dp
from .exact_bound_replay import _binary_fraction, _cell_fractions
from .exact_coverage_replay import DyadicPublicScene, _cross, _dot, _dyadic_exponent, _rotation_tilde_integer


_CORNERS = tuple(product((0, 1), repeat=5))


def _sign(value):
    return (value > 0) - (value < 0)


def _normalized_sum_sign(left, norm2_left, right, norm2_right, right_sign):
    """Sign of left/sqrt(norm2_left) + right_sign*right/sqrt(norm2_right)."""
    p, q = _sign(left), right_sign * _sign(right)
    if p == 0 or p == q:
        return q
    if q == 0:
        return p
    # Compare absolute values only after identifying opposite signs. All inputs
    # to this internal path are exact and both norm products are positive.
    return p * _sign(left*left*norm2_right - right*right*norm2_left)


def _two_sided(signs):
    nonpositive = nonnegative = None
    for i, value in enumerate(signs):
        if nonpositive is None and value <= 0:
            nonpositive = i
        if nonnegative is None and value >= 0:
            nonnegative = i
        if nonpositive is not None and nonnegative is not None:
            return [nonpositive, nonnegative]
    return None


class JointCornerScene(DyadicPublicScene):
    """Read and validate one frozen public input, then reuse it across cells."""

    def __init__(self, path: Path, *, expected_input_sha256: str):
        super().__init__(path, expected_input_sha256=expected_input_sha256)
        self._a = [[self.raw[epoch, 'A', track] for track in self.scene['ids_a']]
                   for epoch in range(self.scene['k'])]
        self._b = [[self.raw[epoch, 'B', track] for track in self.scene['ids_b']]
                   for epoch in range(self.scene['k'])]
        self._squared_norms = []
        for aa, bs in zip(self._a, self._b, strict=True):
            self._squared_norms.append([[_dot(a, a)*_dot(b, b) for b in bs] for a in aa])

    def zero_witness(self, cell: dict, incumbent, *, v_floor=1e-24, scale_bits=32):
        """Search for sufficient local signs. No coverage or pose is certified."""
        n, k = self.scene['n'], self.scene['k']
        if (not isinstance(incumbent, (list, tuple)) or len(incumbent) != n
                or any(type(i) is not int for i in incumbent) or sorted(incumbent) != list(range(n))):
            raise ValueError('Incumbent must be a complete permutation')
        floor = _binary_fraction(v_floor, 'v_floor')
        if floor <= 0 or type(scale_bits) is not int or not 0 <= scale_bits <= 64:
            raise ValueError('Invalid variance floor or quantization scale')
        chart, axis, sign, lower, upper = _cell_fractions(cell)
        q_bits = max(_dyadic_exponent(x) for x in (*lower[:3], *upper[:3]))
        t_bits = max(_dyadic_exponent(x) for x in (*lower[3:], *upper[3:]))
        pairs = tuple(combinations(range(k), 2))
        # The geometric scale is shared across epochs and corners. Positive
        # raw ray scale factors cancel against the per-edge norm products.
        residuals = [[[[] for _ in range(k)] for _ in range(n)] for _ in range(n)]
        for corner in _CORNERS:
            point = tuple(upper[i] if corner[i] else lower[i] for i in range(5))
            q, t = self._chart_integer_vectors(cell, point, q_bits, t_bits)
            rotation_tilde = _rotation_tilde_integer(q)
            for epoch, (aa, bs) in enumerate(zip(self._a, self._b, strict=True)):
                for i, a in enumerate(aa):
                    ea = _cross(t, tuple(_dot(row, a) for row in rotation_tilde))
                    for j, b in enumerate(bs):
                        residuals[i][j][epoch].append(_dot(b, ea))
        costs = [[None for _ in range(n)] for _ in range(n)]
        edge_witnesses = {}
        for i in range(n):
            for j in range(n):
                r = residuals[i][j]
                singles = [_two_sided(values) for values in r]
                if any(w is None for w in singles):
                    continue
                signs = []
                for p, q in pairs:
                    np, nq = self._squared_norms[p][i][j], self._squared_norms[q][i][j]
                    witnesses = [
                        _two_sided(_normalized_sum_sign(u, np, v, nq, s)
                                   for u, v in zip(r[p], r[q], strict=True))
                        for s in (1, -1)
                    ]
                    if any(w is None for w in witnesses):
                        break
                    signs.append({'epochs': [p, q], 'sum': witnesses[0], 'difference': witnesses[1]})
                else:
                    costs[i][j] = 0
                    edge_witnesses[f'{i},{j}'] = {'singles': singles, 'pairs': signs}
        ordinary = assignment_dp(costs)
        competition = assignment_dp(costs, exclude_mapping=incumbent)
        if hashlib.sha256(self.path.read_bytes()).hexdigest() != self.scene['input_sha256']:
            raise ValueError('Public input changed during exact joint corner-sign replay')
        return {
            'method': 'exact_dyadic_joint_zero_corner_v1',
            'input_sha256': self.scene['input_sha256'],
            'objective': 'objective_v1_normalized_binary64_rays',
            'cell': {'rotation_chart': chart, 'translation_axis': axis, 'translation_sign': sign,
                     'lower_exact': [str(x) for x in lower], 'upper_exact': [str(x) for x in upper]},
            'v_floor_exact': str(floor), 'scale_bits': scale_bits,
            'incumbent_mapping_columns': list(incumbent), 'corner_count': len(_CORNERS),
            'corner_encoding': 'lexicographic lower=0 upper=1 in five dimensions',
            'zero_edge_count': len(edge_witnesses), 'edge_witnesses': edge_witnesses,
            'ordinary_zero_witness': ordinary, 'competition_zero_witness': competition,
            'local_competition_exact_zero': competition['feasible'],
            'cell_local_only': True, 'interval_certified': False,
        }
