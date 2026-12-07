from fractions import Fraction as F
import json

import pytest

from audit_quality_ambiguity_20261121_v2 import (
    CASES, HALF_TURN, IDENTITY, _has_zero_objective, _jacobian_at_zero, _rank_competitors, _rational_rank,
    _raw_table, fixture_bytes,
)


@pytest.mark.parametrize("rows, rank", [([[0, 0], [0, 0]], 0),
                                        ([[0, 1], [1, 1], [2, 2]], 2),
                                        ([[1, F(1, 2)], [-2, -1]], 1),
                                        ([[1, 1], [1, 1+F(1, 2**120)]], 2)])
def test_rational_rank_has_no_float_tolerance(rows, rank):
    assert _rational_rank(rows) == rank


def test_control_changes_only_one_ray_per_camera_per_epoch():
    def rows(case):
        return {(r["epoch"], r["camera"], r["tracklet"]): r for r in
                map(json.loads, fixture_bytes(case).splitlines())}

    a, b = map(rows, CASES)
    assert len(a) == len(b) == 30 and a.keys() == b.keys()
    assert {key for key in a if a[key] != b[key]} == {
        (epoch, camera, index) for epoch in range(3) for camera, index in (("A", 10), ("B", 100))}


def test_exact_rank_refuses_nonzero_residual_for_a_claimed_witness(tmp_path):
    path = tmp_path/"mutated.jsonl"
    rows = list(map(json.loads, fixture_bytes("symmetric").splitlines()))
    rows[0]["bearing"][1] += 1/4096
    path.write_text("".join(json.dumps(row)+"\n" for row in rows))
    with pytest.raises(ArithmeticError, match="nonzero"):
        _jacobian_at_zero(_raw_table(path), IDENTITY, "identity")


def test_known_rotation_competitor_cannot_be_rank_nine(tmp_path):
    path = tmp_path/"symmetric.jsonl"
    path.write_bytes(fixture_bytes("symmetric"))
    rows = _rank_competitors(_raw_table(path))
    assert len({tuple(row["mapping_columns"]) for row in rows}) == 119
    assert next(row for row in rows if row["mapping_columns"] == list(HALF_TURN))["epipolar_design_rank"] < 9


def test_zero_objective_uses_exact_endpoint_fields_only():
    zero = {"numerator": "0", "denominator": "1"}
    interval = {"lower": zero, "upper": zero, "float_lower": 0., "float_upper": 0.}
    assert _has_zero_objective(interval)
    assert not _has_zero_objective({**interval, "upper": {"numerator": "1", "denominator": str(2**192)}})
