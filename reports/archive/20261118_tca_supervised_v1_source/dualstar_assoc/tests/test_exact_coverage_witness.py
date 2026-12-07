from __future__ import annotations

from itertools import product
import json

import pytest

from dualstar.evaluation.exact_bound_replay import replay_cell_lower_bound
from dualstar.evaluation.exact_coverage_replay import (
    DyadicPublicScene, _rotation_tilde_integer, replay_leaf_bound, sha256_file,
)


_AXES = ((1, 0, 0), (0, 1, 0), (0, 0, 1), (-1, 0, 0), (0, 0, -1))


def _public(path, *, identical=None, scale=1.):
    rows = []
    for epoch in range(2):
        for camera in ("A", "B"):
            vectors = _AXES if camera == "A" else _AXES[::-1]
            if identical is not None:
                vectors = (identical[epoch][camera],)*5
            for index, vector in enumerate(vectors):
                rows.append({"epoch": epoch, "camera": camera,
                             "tracklet": index*7 + (3 if camera == "A" else 1001),
                             "bearing": [float(scale*value) for value in vector],
                             "sigma_rad": 2.**-10, "frame_time_s": float(epoch)})
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def _cell(rotation=0, axis=0, sign=1, *, point=None):
    return {"cell_id": f"r{rotation}_t{axis}_{sign:+d}", "rotation_chart": rotation,
            "translation_axis": axis, "translation_sign": sign,
            "lower": [-1.]*5 if point is None else list(point),
            "upper": [1.]*5 if point is None else list(point), "incumbent_version": 1}


def _quaternion_product(a, b):
    w, x, y, z = a
    s, u, v, t = b
    return (w*s-x*u-y*v-z*t, w*u+x*s+y*t-z*v,
            w*v-x*t+y*s+z*u, w*t+x*v-y*u+z*s)


@pytest.mark.parametrize("q", [(2, -3, 5, 7), (0, 1, 0, 0), (-1, 4, 2, -6)])
def test_integer_rotation_agrees_with_independent_hamilton_product(q):
    rotation = _rotation_tilde_integer(q)
    vector = (3, -11, 17)
    conjugate = (q[0], -q[1], -q[2], -q[3])
    rotated = _quaternion_product(_quaternion_product(q, (0, *vector)), conjugate)
    assert rotated[0] == 0
    assert rotated[1:] == tuple(sum(a*b for a, b in zip(row, vector)) for row in rotation)


@pytest.mark.parametrize("rotation,axis,sign", list(product(range(4), range(3), (-1, 1))))
def test_all_24_charts_emit_exact_zero_witnesses_with_reconstructible_signs(tmp_path, rotation, axis, sign):
    path = _public(tmp_path / "scene.jsonl", scale=1.+2.**-29)
    scene = DyadicPublicScene(path, expected_input_sha256=sha256_file(path))
    cell = _cell(rotation, axis, sign)
    witness = scene.zero_competition_witness(cell, tuple(range(5)))
    assert witness["local_competition_exact_zero"]
    assert witness["competition_zero_graph_assignment"]["mapping"] != tuple(range(5))
    assert not witness["canonical_mapping_verified"]
    assert witness["mapping_role"] == "zero_cost_witness_only"
    assert len(witness["zero_cost_witnesses"]) == 10
    choices = list(product((0, 1), repeat=5))
    for row in witness["zero_cost_witnesses"]:
        a = scene.raw[(row["epoch"], "A", scene.scene["ids_a"][row["row"]])]
        b = scene.raw[(row["epoch"], "B", scene.scene["ids_b"][row["column"]])]
        for key, index in (("min", row["min_corner_index"]), ("max", row["max_corner_index"])):
            point = [1 if choice else -1 for choice in choices[index]]
            q = [1]*4
            for component, value in zip((i for i in range(4) if i != rotation), point[:3]):
                q[component] = value
            t = [sign if i == axis else 0 for i in range(3)]
            for component, value in zip((i for i in range(3) if i != axis), point[3:]):
                t[component] = value
            rotated = _quaternion_product(
                _quaternion_product(q, (0, *a)), (q[0], -q[1], -q[2], -q[3]))[1:]
            cross = (t[1]*rotated[2]-t[2]*rotated[1],
                     t[2]*rotated[0]-t[0]*rotated[2],
                     t[0]*rotated[1]-t[1]*rotated[0])
            actual = sum(x*y for x, y in zip(b, cross))
            assert actual == int(row[f"raw_P_{key}_integer"])
        assert int(row["raw_P_min_integer"]) <= 0 <= int(row["raw_P_max_integer"])


@pytest.mark.parametrize("rotation,axis,sign", [(0, 0, 1), (1, 2, -1), (3, 1, 1)])
def test_zero_shortcut_agrees_with_full_rational_b0_b1(tmp_path, rotation, axis, sign):
    path = _public(tmp_path / "scene.jsonl")
    digest = sha256_file(path)
    scene = DyadicPublicScene(path, expected_input_sha256=digest)
    cell = _cell(rotation, axis, sign)
    replay = replay_leaf_bound(scene, path, cell, tuple(range(5)), scale_bits=32,
                               v_floor=1e-24, sqrt_bits=192, expected_input_sha256=digest)
    full = replay_cell_lower_bound(path, cell, incumbent=tuple(range(5)))
    assert replay["method"] == "exact_corner_zero_witness"
    assert full["ordinary"]["integer_cost"] == replay["ordinary_lower_integer"] == 0
    assert full["competition"]["integer_cost"] == replay["competition_lower_integer"] == 0
    mapping = replay["zero_corner_witness"]["competition_zero_graph_assignment"]["mapping"]
    assert sum(full["b0_edge_costs_integer"][i][j] for i, j in enumerate(mapping)) == 0
    assert sum(full["b1_edge_costs_integer"][i][j] for i, j in enumerate(mapping)) == 0


def test_every_epoch_must_have_a_sign_witness_or_the_cell_uses_full_replay(tmp_path):
    path = _public(tmp_path / "scene.jsonl", identical=[
        {"A": (1, 0, 0), "B": (1, 0, 0)},
        {"A": (0, 1, 0), "B": (0, 0, 1)},
    ])
    digest = sha256_file(path)
    scene = DyadicPublicScene(path, expected_input_sha256=digest)
    cell = _cell(point=[0.]*5)
    result = replay_leaf_bound(scene, path, cell, tuple(range(5)), scale_bits=32,
                               v_floor=1e-24, sqrt_bits=192, expected_input_sha256=digest)
    assert not result["zero_corner_witness"]["local_competition_exact_zero"]
    assert result["zero_corner_witness"]["zero_edge_count"] == 0
    assert result["method"] == "full_rational_bernstein_replay"
    assert result["competition_lower_integer"] > 0
    assert not result["confirmed_match"] and not result["pruning"]


def test_narrow_cell_sign_crossing_zeroes_b0_without_the_eta_two_cap(tmp_path):
    path = _public(tmp_path / "scene.jsonl", identical=[
        {"A": (0, 1, 0), "B": (0, 0, 1)},
        {"A": (0, 1, 0), "B": (0, 0, 1)},
    ])
    scene = DyadicPublicScene(path, expected_input_sha256=sha256_file(path))
    cell = _cell(axis=1)
    cell["lower"] = [-.0625, -.0625, -.0625, -.0625, -.0625]
    cell["upper"] = [.0625, .0625, .0625, .0625, .0625]
    witness = scene.zero_competition_witness(cell, tuple(range(5)))
    full = replay_cell_lower_bound(path, cell, incumbent=tuple(range(5)))
    assert witness["local_competition_exact_zero"]
    assert any(int(row["raw_P_min_integer"]) < 0 < int(row["raw_P_max_integer"])
               for row in witness["zero_cost_witnesses"])
    assert full["competition"]["integer_cost"] == 0
    assert all(cost == 0 for row in full["b0_edge_costs_integer"] for cost in row)
    assert all(cost == 0 for row in full["b1_edge_costs_integer"] for cost in row)


@pytest.mark.parametrize("mutation", ["sign", "axis", "rotation", "incumbent", "hash", "changed_input"])
def test_invalid_cell_or_input_never_returns_a_zero_proof(tmp_path, mutation):
    path = _public(tmp_path / "scene.jsonl")
    digest = sha256_file(path)
    scene = DyadicPublicScene(path, expected_input_sha256=digest)
    cell = _cell(point=[0.]*5)
    mapping = tuple(range(5))
    if mutation == "sign":
        cell["translation_sign"] = 0
    elif mutation == "axis":
        cell["translation_axis"] = True
    elif mutation == "rotation":
        cell["rotation_chart"] = -1
    elif mutation == "incumbent":
        mapping = (False, 1, 2, 3, 4)
    elif mutation == "hash":
        digest = "0"*64
    else:
        path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError):
        replay_leaf_bound(scene, path, cell, mapping, scale_bits=32, v_floor=1e-24,
                          sqrt_bits=192, expected_input_sha256=digest)


@pytest.mark.parametrize("parameter,value", [("scale_bits", True), ("scale_bits", 65),
                                            ("sqrt_bits", 32), ("v_floor", 0.)])
def test_zero_shortcut_does_not_bypass_bound_configuration_validation(tmp_path, parameter, value):
    path = _public(tmp_path / "scene.jsonl")
    digest = sha256_file(path)
    scene = DyadicPublicScene(path, expected_input_sha256=digest)
    config = {"scale_bits": 32, "sqrt_bits": 192, "v_floor": 1e-24,
              "expected_input_sha256": digest}
    config[parameter] = value
    with pytest.raises(ValueError):
        replay_leaf_bound(scene, path, _cell(), tuple(range(5)), **config)
