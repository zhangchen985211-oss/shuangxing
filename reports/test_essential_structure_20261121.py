"""Exact arithmetic, independent coordinate conventions, and fixed artificial controls."""

from fractions import Fraction as F

import pytest

from audit_essential_structure_20261121 import _gram, _terms
from essential_structure_bound_20261121 import CONSTRAINT_FORMS, _certificate_matrix, check_certificate
from essential_structure_protocol_20261121 import COMPETITORS, HARD_UPPER, ROOT, SWAP_01, anchor_contract
from replay_essential_structure_20261121 import (
    _certificate_multipliers, _column_gram, _gram_minus_threshold, _positive_leading_minors,
    _read_scene, _structured_matrix,
)


# When E is row-major in production and column-major in replay, gather with this order.
TO_COLUMN = (0, 3, 6, 1, 4, 7, 2, 5, 8)
BITS = 32
LAMBDA = (F(7, 16), F(3, 16), F(0), F(0), F(-11, 32), F(0), F(-11, 32))
NUMS = [int(x*(1 << BITS)) for x in LAMBDA]


def _diag(diagonal):
    return [[F(x if i == j else 0) for i in range(9)] for j, x in enumerate(diagonal)]


def _quadratic_form(matrix, x):
    return sum(x[i]*F(int(matrix[i][j]) if hasattr(matrix[i][j], "dtype") else matrix[i][j])*x[j]
               for i in range(len(x)) for j in range(len(x)))


def _reordered(matrix):
    order = (*TO_COLUMN, *range(9, len(matrix)))
    return [[matrix[i][j] for j in order] for i in order]


@pytest.fixture(scope="module")
def cases():
    return anchor_contract(ROOT)


@pytest.mark.parametrize("scale", [F(1), F(2), F(-1, 7)])
def test_all_constraints_vanish_exactly_for_scaled_nontrivial_pose(scale):
    # t = (3/5,4/5,0), R cycles coordinates, c = 1 before scaling.
    t = (F(3, 5), F(4, 5), F(0))
    skew = ((0, -t[2], t[1]), (t[2], 0, -t[0]), (-t[1], t[0], 0))
    rotation = ((0, 0, 1), (1, 0, 0), (0, 1, 0))
    e = [sum(skew[i][k]*rotation[k][j] for k in range(3)) for i in range(3) for j in range(3)]
    x = [scale*v for v in (*e, *t, 1)]
    assert sum(v*v for v in x[:9]) == 2*scale*scale
    assert [_quadratic_form(h, x) for h in CONSTRAINT_FORMS] == [0] * 7


def test_structure_can_exclude_when_unconstrained_gram_cannot():
    gram = _diag([0]+[1]*8)
    h = F(1, 4)
    assert not _positive_leading_minors(_gram_minus_threshold(gram, h))
    assert check_certificate(gram, h, NUMS, BITS)
    assert _positive_leading_minors(_structured_matrix(_reordered(gram), h, LAMBDA))


def test_strict_boundary_not_rounded_up_to_positive():
    gram = _diag([0]+[1]*8)
    boundary = F(5,16)
    delta = F(1, 1 << 110)
    assert float(boundary - delta) == float(boundary + delta)
    for test_value, expected in [(boundary - delta, True), (boundary, False), (boundary + delta, False)]:
        assert check_certificate(gram, test_value, NUMS, BITS) == expected
        q = _structured_matrix(_reordered(gram), test_value, LAMBDA)
        assert _positive_leading_minors(q) == expected


@pytest.mark.parametrize("bits,nums", [(33, NUMS), (32, NUMS[:-1]), (32, [True]+NUMS[1:]),
                                      (32, [float(NUMS[0])]+NUMS[1:])])
def test_invalid_proof_encoding_rejected(bits, nums):
    with pytest.raises(ValueError):
        check_certificate(_diag([0]+[1]*8), F(1,4), nums, bits)
    with pytest.raises(ValueError):
        _certificate_multipliers({"multiplier_bits": bits, "multiplier_numerators": nums})


def test_asymmetric_gram_or_inexact_shift_fails_closed():
    gram = _diag([0]+[1]*8)
    with pytest.raises(ValueError):
        check_certificate(gram, .25, NUMS, BITS)
    gram[0][1] = F(1,100)
    with pytest.raises(ValueError):
        check_certificate(gram, F(1,4), NUMS, BITS)


def test_independent_block_layout_matches_production():
    g = [[F(1, 1+i+j) for j in range(9)] for i in range(9)]
    nums = [13, -101, 22, -39, -58, 61, 73]
    mul = _certificate_multipliers({"multiplier_bits": BITS, "multiplier_numerators": nums})
    h = F(3,11)
    assert _structured_matrix(_reordered(g), h, mul) == _reordered(_certificate_matrix(g, h, nums, BITS))


def test_registered_competitors_fixed_at_83_plus_36(cases):
    target = cases["target"]
    assert F(target["upper_exact"]) == HARD_UPPER
    assert target["gram_excluded"] == 83 and len(target["gram_unexcluded_mappings"]) == 36
    assert sorted(target["gram_unexcluded_mappings"]) == target["gram_unexcluded_mappings"]
    assert len({tuple(p) for p in target["gram_unexcluded_mappings"]}) == 36
    assert all(m in COMPETITORS for m in target["gram_unexcluded_mappings"])
    assert cases["unique_control"]["gram_excluded"] == 119


def test_known_ambiguous_witness_forbids_any_strict_certificate(cases):
    case = cases["ambiguity_control"]
    terms, vmax = _terms(case)
    observed, epochs, vmax_independent = _read_scene(case)
    assert vmax == vmax_independent
    gram = _gram(terms, SWAP_01)
    assert _column_gram(observed, epochs, SWAP_01) == _reordered(gram)
    x = (0, 0, 0, 0, 0, -1, 0, 1, 0, 1, 0, 0, 1)
    for nums in ([0]*7, NUMS, [1, -1, 2, -2, 3, -3, 4]):
        q = _certificate_matrix(gram, F(0), nums, BITS)
        assert _quadratic_form(q, x) == 0
        assert not check_certificate(gram, F(0), nums, BITS)
