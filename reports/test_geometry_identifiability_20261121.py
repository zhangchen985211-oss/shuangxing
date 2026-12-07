"""Diagnostic verifier unit tests, independent of any saved scene or run."""

from fractions import Fraction as F
from itertools import permutations
import json

import pytest

from audit_geometry_identifiability_20261121 import _case_catalogue, _rows, _sha
from exact_mapping_gap_20261121 import SHIFT_BITS, _gram_term, _positive_shift, replay_competition_lower
from replay_geometry_identifiability_20261121 import _bareiss_positive_definite


@pytest.mark.parametrize("shift,expected", [(F(1, 2), True), (F(1), False), (F(2), False)])
def test_agree_on_positive_definite_boundary(shift, expected):
    matrix = [[F(int(i == j)) for j in range(9)] for i in range(9)]
    assert _positive_shift([[row[:i+1] for i, row in enumerate(matrix)]], shift) is expected
    assert _bareiss_positive_definite(matrix, shift)[0] is expected


def test_agree_on_dense_rational_example():
    # G = I + u u^T with rational u and lambda_min(G) = 1.
    u = [F(i+1, i+2) for i in range(9)]
    matrix = [[F(int(i == j)) + u[i]*u[j] for j in range(9)] for i in range(9)]
    for shift in (F(19, 20), F(1), F(21, 20)):
        assert _positive_shift([[row[:i+1] for i, row in enumerate(matrix)]], shift) == (shift < 1)
        assert _bareiss_positive_definite(matrix, shift)[0] == (shift < 1)


def test_exact_gram_term_matches_residual_and_is_invariant_to_ray_scale():
    a, b = (F(2), F(-3), F(1)), (F(-4), F(2), F(3))
    lower = _gram_term(a, b)
    assert lower == _gram_term(tuple(3*x for x in a), tuple(x/7 for x in b))
    e = [F(i-3, i+1) for i in range(9)]
    residual = sum(e[3*i+j]*b[i]*a[j] for i in range(3) for j in range(3))
    cost = sum(e[i]*e[j]*lower[max(i, j)][min(i, j)] for i in range(9) for j in range(9))
    assert cost == residual**2 / (sum(x*x for x in a)*sum(x*x for x in b))


@pytest.fixture
def planar(tmp_path):
    path = tmp_path/"public.jsonl"
    rows = _rows("coplanar_multi_feasible_k2", 2)
    path.write_text("".join(json.dumps(row)+"\n" for row in rows), encoding="utf-8")
    incumbent = list(range(5))
    shifts = [{"mapping_columns": list(p), "shift_numerator": 0}
              for p in permutations(range(5)) if list(p) != incumbent]
    return path, incumbent, shifts


def test_false_positive_shift_falls_back_to_zero(planar):
    path, mapping, roster = planar
    roster[0]["shift_numerator"] = 1 << (SHIFT_BITS - 10)
    record = replay_competition_lower(path, mapping, roster, expected_input_sha256=_sha(path), v_floor=.01)
    assert record["permutation_count"] == 119
    assert record["positive_count"] == 0
    assert record["rejected_positive_shift_count"] == 1
    assert record["minimum_lower_exact"] == "0"
    assert F(record["variance_upper_exact"]) == F(.01)


@pytest.mark.parametrize("defect", ["missing", "duplicate", "incumbent", "bool_numerator", "stale_hash"])
def test_malformed_or_stale_evidence_is_rejected(planar, defect):
    path, mapping, roster = planar
    sha = _sha(path)
    if defect == "missing":
        roster.pop()
    elif defect == "duplicate":
        roster[0] = roster[1]
    elif defect == "incumbent":
        roster[0]["mapping_columns"] = mapping
    elif defect == "bool_numerator":
        roster[0]["shift_numerator"] = True
    else:
        sha = "0"*64
    with pytest.raises(ValueError):
        replay_competition_lower(path, mapping, roster, expected_input_sha256=sha)


def test_catalogue_controlled_variations():
    cases = _case_catalogue()
    generated = [_rows(case["case_id"], case["k"]) for case in cases]
    assert [len(rows) for rows in generated] == [20, 20, 30, 30]
    assert generated[1] == generated[2][:20]
    changed = [(a, b) for a, b in zip(*generated[2:], strict=True) if a != b]
    assert len(changed) == 1
    a, b = changed[0]
    assert {k for k in a if a[k] != b[k]} == {"bearing"}
    assert (a["epoch"], a["camera"], a["tracklet"]) == (1, "B", 102)
