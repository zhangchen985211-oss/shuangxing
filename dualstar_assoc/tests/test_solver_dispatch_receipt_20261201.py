"""Placeholder-only tests for canonical solver-dispatch receipts.

These tests do not import a project solver/worker, read project datasets, or
invoke prediction or scoring code.
"""

from dataclasses import dataclass

import numpy as np
import pytest

from dualstar.geometry.objective_v2 import CovariantRays
from dualstar.io.v4_candidate import CandidateBatch
from dualstar.io.v4_reader import ExposurePair, PublicCamera
from solver_dispatch_receipt_20261201 import (
    build_dispatch_receipt,
    canonical_fingerprint,
    require_unchanged_dispatch_state,
)


def _receipt(batch, *, tracking=None, camera=None, deadline=1234.5):
    tracking = {"frame_ids": [1, 2], "weights": np.asarray([0.25, 0.75], dtype=np.float32)} \
        if tracking is None else tracking
    camera = {"width": 512, "height": 512, "model": "placeholder"} \
        if camera is None else camera
    return build_dispatch_receipt(
        solver="placeholder_solver",
        positional_args=(batch, "placeholder_method"),
        keyword_args={"deadline": deadline, "iterations": 3},
        deadline=deadline,
        deadline_binding={"kind": "keyword", "key": "deadline"},
        context={"tracking": tracking, "camera": camera, "solver_config": {"mode": "test"}},
    )


def test_array_receipt_binds_shape_dtype_layout_and_content_deterministically():
    base = np.arange(24, dtype=np.float32).reshape(4, 6)
    view = base[:, ::2]
    receipt = _receipt(view)
    same_view = _receipt(base[:, ::2])
    contiguous_copy = _receipt(np.ascontiguousarray(view))

    fingerprint = receipt["positional_args"][0]
    assert fingerprint["type"] == "ndarray"
    assert fingerprint["dtype"] == np.dtype(np.float32).str
    assert fingerprint["shape"] == [4, 3]
    assert fingerprint["strides"] == [base.strides[0], base.strides[1] * 2]
    assert fingerprint["writeable"] is True
    assert receipt["argument_set_sha256"] == same_view["argument_set_sha256"]
    assert receipt["argument_set_sha256"] != contiguous_copy["argument_set_sha256"]


def test_receipt_distinguishes_dtype_shape_endianness_and_deadline():
    values = np.asarray([1, 2, 3], dtype=np.int32)
    same_values_other_dtype = values.astype(np.int64)
    same_bytes_other_endian = values.astype(values.dtype.newbyteorder(">"))

    base = _receipt(values)
    assert base["argument_set_sha256"] != _receipt(same_values_other_dtype)["argument_set_sha256"]
    assert base["argument_set_sha256"] != _receipt(same_bytes_other_endian)["argument_set_sha256"]
    assert base["argument_set_sha256"] != _receipt(values.reshape(1, 3))["argument_set_sha256"]
    assert base["argument_set_sha256"] != _receipt(values, deadline=1234.5000001)["argument_set_sha256"]
    assert base["deadline"]["float_hex"] == float(1234.5).hex()


def test_deadline_binding_must_match_value_in_actual_call_description():
    with pytest.raises(ValueError, match="Recorded deadline differs"):
        build_dispatch_receipt(
            solver="placeholder_solver",
            positional_args=(np.asarray([1], dtype=np.uint8),),
            keyword_args={"deadline": 10.0},
            deadline=11.0,
            deadline_binding={"kind": "keyword", "key": "deadline"},
        )

    receipt = build_dispatch_receipt(
        solver="placeholder_solver",
        positional_args=(np.asarray([1], dtype=np.uint8), 10.0),
        keyword_args={},
        deadline=10.0,
        deadline_binding={"kind": "positional", "index": 1},
    )
    assert receipt["deadline"]["float_hex"] == float(10).hex()


@pytest.mark.parametrize("bad_deadline", [True, np.bool_(True), "10.0", complex(10, 0)])
def test_deadline_must_be_a_real_numeric_value(bad_deadline):
    with pytest.raises(TypeError, match="finite real numeric"):
        build_dispatch_receipt(
            solver="placeholder_solver",
            positional_args=(),
            keyword_args={"deadline": bad_deadline},
            deadline=bad_deadline,
            deadline_binding={"kind": "keyword", "key": "deadline"},
        )


def test_before_after_snapshots_detect_argument_and_mutability_changes():
    batch = np.asarray([[1.0, 2.0]], dtype=np.float64)
    before = _receipt(batch)

    # A stand-in callback models a call boundary without invoking a solver.
    observed = {"shape": batch.shape, "first": float(batch[0, 0])}
    after_read_only_call = _receipt(batch)
    require_unchanged_dispatch_state(before, after_read_only_call)
    assert observed == {"shape": (1, 2), "first": 1.0}

    batch[0, 0] = 9.0
    after_mutation = _receipt(batch)
    with pytest.raises(ValueError, match="changed"):
        require_unchanged_dispatch_state(before, after_mutation)

    batch.flags.writeable = False
    after_flag_change = _receipt(batch)
    with pytest.raises(ValueError, match="changed"):
        require_unchanged_dispatch_state(after_mutation, after_flag_change)


def test_mapping_order_is_canonical_but_sequence_type_and_order_are_bound():
    assert canonical_fingerprint({"a": 1, "b": 2})["sha256"] == \
        canonical_fingerprint({"b": 2, "a": 1})["sha256"]
    assert canonical_fingerprint([1, 2])["sha256"] != canonical_fingerprint([2, 1])["sha256"]
    assert canonical_fingerprint([1, 2])["sha256"] != canonical_fingerprint((1, 2))["sha256"]


def test_numpy_scalars_keep_dtype_and_exact_bit_pattern():
    f32 = np.float32(0.1)
    f64 = np.float64(0.1)
    assert canonical_fingerprint(f32)["type"] == "numpy_scalar"
    assert canonical_fingerprint(f64)["type"] == "numpy_scalar"
    assert canonical_fingerprint(f32)["sha256"] != canonical_fingerprint(f64)["sha256"]
    assert canonical_fingerprint(np.int16(7))["sha256"] != canonical_fingerprint(np.int64(7))["sha256"]


def test_frozen_dataclass_state_is_supported_and_all_fields_are_bound():
    @dataclass(frozen=True)
    class PlaceholderCamera:
        intrinsics: np.ndarray
        width: int

    camera_a = PlaceholderCamera(np.eye(3, dtype=np.float64), 64)
    camera_b = PlaceholderCamera(np.eye(3, dtype=np.float64), 65)
    assert canonical_fingerprint(camera_a)["type"] == "dataclass"
    assert canonical_fingerprint(camera_a)["sha256"] != canonical_fingerprint(camera_b)["sha256"]
    arrays = canonical_fingerprint(camera_a)["arrays"]
    assert len(arrays) == 1
    assert arrays[0]["path"] == ["intrinsics"]
    assert arrays[0]["dtype"] == np.dtype(np.float64).str
    assert arrays[0]["shape"] == [3, 3]


def test_mutable_dataclasses_are_rejected():
    @dataclass
    class MutablePlaceholder:
        value: int

    with pytest.raises(TypeError, match="Only frozen dataclass"):
        canonical_fingerprint(MutablePlaceholder(1))


def test_actual_frozen_solver_input_dataclasses_are_placeholder_hashable():
    bearing = np.asarray([[0.0, 0.0, 1.0]], dtype=np.float64)
    tangent = np.asarray([[[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]], dtype=np.float64)
    covariance = np.asarray([np.eye(2)], dtype=np.float64)
    rays = CovariantRays(bearing, tangent, covariance)
    exposure = ExposurePair(0.0, 0, 0, 0.0, 0.0)
    batch = CandidateBatch("S0000", "a" * 64, (exposure,), (0,), (0,), rays, rays, b"placeholder")
    camera = PublicCamera(np.eye(3, dtype=np.float64), 8, 8, 1.0)

    batch_fp = canonical_fingerprint(batch)
    camera_fp = canonical_fingerprint(camera)
    assert batch_fp["type"] == "dataclass"
    assert len(batch_fp["arrays"]) >= 10
    assert camera_fp["type"] == "dataclass"
    assert camera_fp["arrays"][0]["path"] == ["intrinsics"]


@pytest.mark.parametrize(
    "value,error,match",
    [
        (np.asarray([object()], dtype=object), TypeError, "unsupported"),
        (float("nan"), ValueError, "Non-finite"),
        ({1: "not-a-string-key"}, TypeError, "keys must be strings"),
        (set([1, 2]), TypeError, "Unsupported receipt value type"),
    ],
)
def test_unstable_or_unsupported_values_are_rejected(value, error, match):
    with pytest.raises(error, match=match):
        canonical_fingerprint(value)


def test_cycles_are_rejected_instead_of_using_unstable_repr():
    value = []
    value.append(value)
    with pytest.raises(ValueError, match="Cyclic"):
        canonical_fingerprint(value)
