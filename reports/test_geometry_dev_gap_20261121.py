"""Synthetic exact-arithmetic, coverage, and fail-closed protocol tests."""

from fractions import Fraction as F
import hashlib
from itertools import permutations
import json
import math
from pathlib import Path

import pytest

from exact_mapping_gap_20261121 import _gram_term, _positive_shift
from geometry_dev_gap_protocol_20261121 import SHIFT_BITS, checked
from replay_geometry_dev_gap_20261121 import (
    _independent_terms, _integer_gram, _integer_ray, _mapping_roster, _positive_by_minors, _rank_one,
)


@pytest.mark.parametrize("shift, expected", [(F(0), True), (F(99, 100), True), (F(1), False), (F(2), False)])
def test_bareiss_strict_boundary(shift, expected):
    u = [F(i+1, i+2) for i in range(9)]
    matrix = [[F(i == j) + u[i]*u[j] for j in range(i+1)] for i in range(9)]
    d = math.lcm(*(v.denominator for row in matrix for v in row))
    assert _positive_shift([matrix], shift) is expected
    assert _positive_by_minors([[int(v*d) for v in row] for row in matrix], d, shift) is expected


def test_integer_gram_equals_rational_gram_under_transposed_basis():
    vectors = [((.1, -.4, .9), (.2, .85, .31)), ((.8, .15, -.63), (.132, -.4, .8)),
               ((-.3, .71, .71), (.71, .71, .0))]
    exact = [_gram_term(tuple(map(F, a)), tuple(map(F, b))) for a, b in vectors]
    matrix, d = _integer_gram([_rank_one(_integer_ray(a), _integer_ray(b)) for a, b in vectors])
    transposition = [(i%3)*3 + i//3 for i in range(9)]
    for i in range(9):
        for j in range(i+1):
            ii, jj = sorted((transposition[i], transposition[j]), reverse=True)
            assert F(matrix[i][j], d) == sum(term[ii][jj] for term in exact)
    assert _positive_by_minors(matrix, d, F(0)) is False


def _records(n):
    return [{"mapping_columns": list(p), "shift_numerator": 0, "quarter_pd": False,
             "lower_exact": "0", "threshold_pd": False}
            for p in permutations(range(n)) if p != tuple(range(n))]


@pytest.mark.parametrize("n,k", [(5, 2), (7, 2), (6, 3)])
def test_exact_competitor_count(n, k):
    assert len(list(_mapping_roster(_records(n), list(range(n)), n, k))) == math.factorial(n)-1


@pytest.mark.parametrize("defect", ["missing", "duplicate", "wrong_order", "incumbent", "boolean_shift",
                                    "boolean_column", "integer_claim", "excessive_shift", "malformed_incumbent"])
def test_bad_roster_is_not_certified(defect):
    n, k = 5, 2
    incumbent, rows = list(range(n)), _records(n)
    if defect == "missing":
        rows.pop()
    elif defect == "duplicate":
        rows[1] = rows[0]
    elif defect == "wrong_order":
        rows[0], rows[1] = rows[1], rows[0]
    elif defect == "incumbent":
        rows[0]["mapping_columns"] = incumbent
    elif defect == "boolean_shift":
        rows[0]["shift_numerator"] = False
    elif defect == "boolean_column":
        rows[0]["mapping_columns"][0] = False
    elif defect == "integer_claim":
        rows[0]["threshold_pd"] = 0
    elif defect == "excessive_shift":
        rows[0]["shift_numerator"] = (n*k << SHIFT_BITS)+1
    else:
        incumbent[0] = False
    with pytest.raises(ValueError):
        list(_mapping_roster(rows, incumbent, n, k))


def test_provenance_digest_not_just_filename(tmp_path):
    item = tmp_path/"input"
    item.write_bytes(b"a")
    digest = hashlib.sha256(b"a").hexdigest()
    assert checked(tmp_path, "input", digest) == item
    item.write_bytes(b"b")
    with pytest.raises(ValueError, match="File hash mismatch"):
        checked(tmp_path, "input", digest)
    with pytest.raises(ValueError, match="capsule-relative"):
        checked(tmp_path, Path("../input"), digest)


@pytest.mark.parametrize("defect", ["mixed_sigma", "missing_row", "stale_sha"])
def test_independent_gram_rejects_bad_public_input(tmp_path, defect):
    rows = [{"epoch": e, "camera": c, "tracklet": i, "bearing": [1, 0, 0], "sigma_rad": .001}
            for e in range(2) for c in ("A", "B") for i in range(5)]
    if defect == "mixed_sigma":
        rows[0]["sigma_rad"] = .002
    if defect == "missing_row":
        rows.pop()
    path = tmp_path/"public.jsonl"
    path.write_text("".join(json.dumps(row)+"\n" for row in rows), encoding="utf-8")
    digest = "0"*64 if defect == "stale_sha" else hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        _independent_terms(path, {"input_sha256": digest, "n": 5, "k": 2})
