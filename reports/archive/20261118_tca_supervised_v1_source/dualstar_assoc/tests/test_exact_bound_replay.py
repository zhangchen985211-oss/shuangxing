from __future__ import annotations

from fractions import Fraction
from itertools import product
import ast
import inspect
import json

import numpy as np
import pytest

from dualstar.evaluation.exact_bound_replay import (
    RationalInterval,
    _bernstein_hull,
    _evaluate_polynomial,
    _interval,
    _poly_linear,
    _essential_polynomial,
    _residual_polynomial,
    _rotation_tilde,
    _sqrt_enclosure,
    replay_cell_lower_bound,
)
from dualstar.examples import create_artificial_example
from dualstar.io.v3_reader import read_scene
from dualstar.search.pose_charts import PoseCell, root_cells


def test_rational_sqrt_enclosure_handles_exact_and_inexact_roots():
    exact = _sqrt_enclosure(Fraction(9, 16), bits=16)
    assert exact.lower == exact.upper == Fraction(3, 4)
    inexact = _sqrt_enclosure(Fraction(2), bits=32)
    assert inexact.lower**2 <= 2 <= inexact.upper**2
    assert inexact.upper - inexact.lower == Fraction(1, 1 << 32)


def test_rational_interval_operations_enclose_all_endpoint_products():
    left = RationalInterval(Fraction(-2, 3), Fraction(5, 7))
    right = RationalInterval(Fraction(-4, 5), Fraction(3, 2))
    result = left * right
    endpoints = [a * b for a in (left.lower, left.upper) for b in (right.lower, right.upper)]
    assert result.lower == min(endpoints)
    assert result.upper == max(endpoints)
    positive = RationalInterval(Fraction(3, 4), Fraction(5, 4))
    reciprocal = positive.reciprocal_positive()
    assert reciprocal.lower == Fraction(4, 5)
    assert reciprocal.upper == Fraction(4, 3)


def test_exact_rational_cell_bound_is_below_independently_evaluated_pose_cost(tmp_path):
    create_artificial_example(tmp_path / "fixture")
    public_path = tmp_path / "fixture/public/solver_input/artificial_permuted.jsonl"
    batch = read_scene(public_path)
    root = root_cells()[7]
    coordinates = np.array([.25, -.5, .75, -.125, .375])
    cell = PoseCell(root.rotation_chart, root.translation_axis, root.translation_sign,
                    coordinates, coordinates, cell_id="rational-point")
    record = {
        "cell_id": cell.cell_id, "rotation_chart": cell.rotation_chart,
        "translation_axis": cell.translation_axis, "translation_sign": cell.translation_sign,
        "lower": coordinates.tolist(), "upper": coordinates.tolist(), "incumbent_version": 2,
    }

    replay = replay_cell_lower_bound(public_path, record, incumbent=tuple(range(batch.n_a)))
    assert replay["precision_mode"] == "exact_binary_rational_with_dyadic_sqrt_enclosure"
    assert replay["cell_local_only"] and not replay["coverage_closed"]
    assert not replay["interval_certified"] and not replay["confirmed_match"]
    assert replay["competition"]["feasible"]
    assert replay["competition"]["mapping"] != tuple(range(batch.n_a))

    rows = [json.loads(line) for line in public_path.read_text().splitlines()]
    raw = {(row["epoch"], row["camera"], row["tracklet"]):
           tuple(Fraction.from_float(value) for value in row["bearing"]) for row in rows}
    x = tuple(Fraction.from_float(value) for value in coordinates)
    sigma = Fraction.from_float(rows[0]["sigma_rad"])
    for i, a_id in enumerate(batch.tracklet_ids_a):
        for j, b_id in enumerate(batch.tracklet_ids_b):
            exact_cost = sum(_exact_point_cost(raw[(k, "A", a_id)], raw[(k, "B", b_id)],
                                              record, x, Fraction.from_float(1e-24), sigma=sigma)
                             for k in range(batch.k))
            actual = replay["edge_costs_integer"][i][j]
            assert Fraction(actual, 2**32) <= exact_cost
            assert int(exact_cost * 2**32) - actual <= 1


def test_exact_bound_rejects_invalid_cell_and_scale(tmp_path):
    create_artificial_example(tmp_path / "fixture")
    public_path = tmp_path / "fixture/public/solver_input/artificial_permuted.jsonl"
    record = {"rotation_chart": 0, "translation_axis": 0, "translation_sign": 1,
              "lower": [-1., -1., -1., -1., -1.], "upper": [1., 1., 1., 1., 1.]}
    invalid = {**record, "lower": [0., 0., 0., 0., 0., 0.]}
    try:
        replay_cell_lower_bound(public_path, invalid)
    except ValueError:
        pass
    else:
        raise AssertionError("Malformed pose cell was accepted")

    try:
        replay_cell_lower_bound(public_path, record, scale_bits=65)
    except ValueError:
        pass
    else:
        raise AssertionError("Out-of-range integer scale was accepted")


_AXES = ((1, 0, 0), (0, 1, 0), (0, 0, 1), (-1, 0, 0), (0, 0, -1))


def _axis_public(tmp_path, *, k=2, raw_scale=1.):
    path = tmp_path / "axes.jsonl"
    rows = []
    for epoch in range(k):
        for camera, base, vectors in (("A", 7, _AXES), ("B", 1003, _AXES[::-1])):
            for index, vector in enumerate(vectors):
                rows.append({"epoch": epoch, "camera": camera, "tracklet": base + 3 * index,
                             "bearing": [raw_scale * value for value in vector],
                             "sigma_rad": 2.**-10, "frame_time_s": float(epoch)})
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def _cell(chart, axis, sign, *, width=0., boundary=False):
    center = [1., -1., 1., -1., 1.] if boundary else [.25, -.5, .75, -.125, .375]
    return {"cell_id": "exact-test", "rotation_chart": chart, "translation_axis": axis,
            "translation_sign": sign, "lower": [x - width for x in center],
            "upper": [x + width for x in center], "incumbent_version": 3}


def _cross(left, right):
    return [left[1] * right[2] - left[2] * right[1],
            left[2] * right[0] - left[0] * right[2],
            left[0] * right[1] - left[1] * right[0]]


def _hamilton(left, right):
    scalar = left[0] * right[0] - sum(a * b for a, b in zip(left[1:], right[1:]))
    vector = _cross(left[1:], right[1:])
    return [scalar] + [left[0] * b + right[0] * a + c
                       for a, b, c in zip(left[1:], right[1:], vector)]


def _raw_pose(record, coordinates):
    q, t = [Fraction(1)] * 4, [Fraction(record["translation_sign"])] * 3
    for index, value in zip([i for i in range(4) if i != record["rotation_chart"]], coordinates[:3]):
        q[index] = value
    for index, value in zip([i for i in range(3) if i != record["translation_axis"]], coordinates[3:]):
        t[index] = value
    return q, t


def _exact_point_cost(a, b, record, coordinates, floor, *, sigma=Fraction(1, 2**10)):
    # A rational oracle independent of matrix expansion, chart decode, tangent
    # bases, sqrt, Bernstein coefficients and evaluator polynomial construction.
    q, t = _raw_pose(record, coordinates)
    conjugate = [q[0], *[-value for value in q[1:]]]
    dq, dt = sum(value**2 for value in q), sum(value**2 for value in t)

    def rotate(vector, left, right):
        value = _hamilton(_hamilton(left, [Fraction(0), *vector]), right)
        assert value[0] == 0
        return [component / dq for component in value[1:]]

    ea_raw = _cross(t, rotate(a, q, conjugate))
    etb_raw = rotate(_cross(b, t), conjugate, q)
    alpha, beta = sum(value**2 for value in a), sum(value**2 for value in b)
    residual2 = sum(x * y for x, y in zip(b, ea_raw))**2 / (alpha * beta * dt)
    ga2 = sum(value**2 for value in etb_raw) / (beta * dt) - residual2
    gb2 = sum(value**2 for value in ea_raw) / (alpha * dt) - residual2
    assert ga2 >= 0 and gb2 >= 0
    variance = sigma**2 * (ga2 + gb2)
    return residual2 / max(variance, floor)


@pytest.mark.parametrize("chart,axis,sign", list(product(range(4), range(3), (-1, 1))))
def test_all_24_point_charts_match_exact_hamilton_objective_without_slack(tmp_path, chart, axis, sign):
    path = _axis_public(tmp_path)
    cell = _cell(chart, axis, sign)
    result = replay_cell_lower_bound(path, cell)
    x = tuple(Fraction.from_float(value) for value in cell["lower"])
    for row, a in enumerate(_AXES):
        for column, b in enumerate(_AXES[::-1]):
            cost = 2 * _exact_point_cost(a, b, cell, x, Fraction.from_float(1e-24))
            actual = result["edge_costs_integer"][row][column]
            expected = int(cost * 2**32)
            # A strict rational comparison, with no floating point tolerance.
            assert Fraction(actual, 2**32) <= cost
            assert expected - actual <= 1
    assert result["positive_edge_count"] > 0


@pytest.mark.parametrize("chart,axis,sign", [(0, 0, -1), (1, 2, 1), (2, 1, -1), (3, 0, 1)])
def test_nonzero_cells_bound_exact_corner_costs_and_bernstein_encloses_polynomial(tmp_path, chart, axis, sign):
    path = _axis_public(tmp_path)
    cell = _cell(chart, axis, sign, width=2.**-5)
    result = replay_cell_lower_bound(path, cell)
    corners = list(product(*[(Fraction.from_float(left), Fraction.from_float(right))
                             for left, right in zip(cell["lower"], cell["upper"])]))
    for x in corners:
        for row, a in enumerate(_AXES):
            for column, b in enumerate(_AXES[::-1]):
                cost = 2 * _exact_point_cost(a, b, cell, x, Fraction.from_float(1e-24))
                assert Fraction(result["edge_costs_integer"][row][column], 2**32) <= cost
    assert result["positive_edge_count"] > 0


def test_exact_bernstein_conversion_encloses_independent_hamilton_polynomial():
    # Check the polynomial hull over all 32 corners and selected interior points
    # on every chart, using rational arithmetic throughout.
    for chart, axis, sign in product(range(4), range(3), (-1, 1)):
        cell = _cell(chart, axis, sign, width=2.**-4)
        lo = tuple(Fraction.from_float(value) for value in cell["lower"])
        hi = tuple(Fraction.from_float(value) for value in cell["upper"])
        q, t = [{} for _ in range(4)], [{} for _ in range(3)]
        q[chart] = _poly_linear(Fraction(1), Fraction(0), 0)
        t[axis] = _poly_linear(Fraction(sign), Fraction(0), 0)
        for d, component in enumerate(i for i in range(4) if i != chart):
            q[component] = _poly_linear(lo[d], hi[d] - lo[d], d)
        for d, component in enumerate(i for i in range(3) if i != axis):
            t[component] = _poly_linear(lo[d+3], hi[d+3] - lo[d+3], d+3)
        a, b = (Fraction(3, 5), 0, Fraction(4, 5)), (0, Fraction(-4, 5), Fraction(3, 5))
        poly = _residual_polynomial(tuple(map(_interval, a)), tuple(map(_interval, b)),
                                    _essential_polynomial(t, _rotation_tilde(q)))
        hull = _bernstein_hull(poly)
        points = [*product((Fraction(0), Fraction(1)), repeat=5),
                  (Fraction(1, 2),) * 5, (Fraction(1, 3),) * 5]
        for s in points:
            x = tuple(left + value * (right-left) for left, right, value in zip(lo, hi, s))
            q_raw, t_raw = _raw_pose(cell, x)
            conjugate = [q_raw[0], *[-value for value in q_raw[1:]]]
            rotated = _hamilton(_hamilton(q_raw, [0, *a]), conjugate)[1:]
            expected = sum(u * v for u, v in zip(b, _cross(t_raw, rotated)))
            evaluated = _evaluate_polynomial(poly, s)
            assert evaluated.lower == evaluated.upper == expected
            assert hull.lower <= expected <= hull.upper


@pytest.mark.parametrize("floor", [1e-24, 1., 1e4])
def test_floor_dominance_zero_gradients_and_exact_normalization(tmp_path, floor):
    path = _axis_public(tmp_path, k=3, raw_scale=1. + 2.**-30)
    cell = _cell(0, 0, 1, boundary=True)
    replay = replay_cell_lower_bound(path, cell, v_floor=floor)
    x = tuple(Fraction.from_float(value) for value in cell["lower"])
    for row, a in enumerate(_AXES):
        for column, b in enumerate(_AXES[::-1]):
            expected = 3 * _exact_point_cost(a, b, cell, x, Fraction.from_float(floor))
            integer = replay["edge_costs_integer"][row][column]
            assert Fraction(integer, 2**32) <= expected
            assert int(expected * 2**32) - integer <= 1
    floor_ratio = replay["v_floor_exact"]
    assert Fraction(int(floor_ratio["numerator"]), int(floor_ratio["denominator"])) == Fraction.from_float(floor)


@pytest.mark.parametrize("change", ["hash", "duplicate", "missing", "zero", "wrong_norm", "sigma", "time", "truth", "camera"])
def test_raw_public_reader_rejects_changed_or_invalid_inputs(tmp_path, change):
    path = _axis_public(tmp_path)
    cell = _cell(0, 0, 1)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    kwargs = {}
    if change == "hash":
        kwargs["expected_input_sha256"] = "0" * 64
    elif change == "duplicate":
        rows.append(rows[0])
    elif change == "missing":
        rows.pop()
    elif change == "zero":
        rows[0]["bearing"] = [0., 0., 0.]
    elif change == "wrong_norm":
        rows[0]["bearing"] = [2., 0., 0.]
    elif change == "sigma":
        rows[0]["sigma_rad"] *= 2
    elif change == "time":
        rows[0]["frame_time_s"] += .01
    elif change == "truth":
        rows[0]["true_rows_solver"] = [0, 1, 2, 3, 4]
    elif change == "camera":
        rows[0]["camera"] = []
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError):
        replay_cell_lower_bound(path, cell, **kwargs)


def test_epoch_costs_are_summed_before_exact_down_quantization(tmp_path):
    path = _axis_public(tmp_path)
    cell = _cell(0, 0, 1)
    cell["lower"] = cell["upper"] = [0.] * 5
    # E for R=I,t=(1,0,0), a=(0,1,0),b=(0,0,1) has r=1,
    # zero tangent gradients. Each epoch costs 1/1.5=2/3: floor(sum)=1,
    # whereas summing floor(each epoch) would incorrectly lose a whole unit.
    result = replay_cell_lower_bound(path, cell, v_floor=1.5, scale_bits=0)
    assert result["edge_costs_integer"][1][2] == 1
    assert result["b0_edge_costs_integer"][1][2] == 1
    assert result["b1_edge_costs_integer"][1][2] == 1


@pytest.mark.parametrize("lower,upper", [(0, 0), (-1, 2), (-2, -1)])
def test_nonpositive_denominators_are_rejected(lower, upper):
    with pytest.raises(ArithmeticError):
        RationalInterval(Fraction(lower), Fraction(upper)).reciprocal_positive()


def test_evaluator_imports_no_solver_geometry_reader_or_search_implementation():
    import dualstar.evaluation.exact_bound_replay as module
    tree = ast.parse(inspect.getsource(module))
    imports = [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    dualstar_imports = [name for name in imports if name and name.startswith("dualstar.")]
    assert dualstar_imports == ["dualstar.evaluation.assignment_verifier"]
