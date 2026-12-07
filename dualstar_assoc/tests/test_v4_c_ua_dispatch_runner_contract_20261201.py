"""Placeholder-only tests of the staged runner's dispatch-receipt contract."""

from dataclasses import dataclass

import numpy as np
import pytest

import run_v4_c_ua_factorial_dispatch_receipt_20261201 as runner
import run_v4_c_ua_factorial_dispatch_receipt_v2_20261201 as runner_v2
from solver_dispatch_receipt_20261201 import build_dispatch_receipt
import v4_c_ua_factorial_dispatch_receipt_worker_20261201 as worker


@dataclass(frozen=True)
class PlaceholderBatch:
    observations: np.ndarray


@dataclass(frozen=True)
class PlaceholderCamera:
    intrinsics: np.ndarray


def _objects():
    return (
        PlaceholderBatch(np.arange(12, dtype=np.float64).reshape(4, 3)),
        {"frames": [{"frame": 0, "points": [[1.0, 2.0]]}]},
        PlaceholderCamera(np.eye(3, dtype=np.float64)),
        {"mode": "placeholder"},
    )


def _wrapper(receipt):
    return {
        "argument_receipt_before": receipt,
        "argument_receipt_after": receipt,
        "argument_state_unchanged": True,
    }


def test_runner_accepts_a_c_call_receipt_with_keyword_deadline():
    batch, tracking, camera, config = _objects()
    deadline = 17.5
    receipt = build_dispatch_receipt(
        solver="C",
        positional_args=(batch, "norm_r2"),
        keyword_args={"subsets": 1, "deadline": deadline},
        deadline=deadline,
        deadline_binding={"kind": "keyword", "key": "deadline"},
        context={"tracking": tracking, "camera": camera, "solver_config": config},
    )
    summary = runner._validate_dispatch_receipt(_wrapper(receipt), "C", {"solver": config})
    assert summary["batch_sha256"]
    assert summary["camera_sha256"]
    assert summary["tracking_sha256"]


def test_runner_accepts_ua_positional_arguments_and_cross_binds_context():
    batch, tracking, camera, config = _objects()
    deadline = 17.5
    receipt = build_dispatch_receipt(
        solver="UA",
        positional_args=(batch, tracking, camera, deadline),
        keyword_args={},
        deadline=deadline,
        deadline_binding={"kind": "positional", "index": 3},
        context={"tracking": tracking, "camera": camera, "solver_config": config},
    )
    summary = runner._validate_dispatch_receipt(_wrapper(receipt), "UA", {"solver": config})
    assert summary["tracking_sha256"] == receipt["context"]["tracking"]["sha256"]
    assert summary["camera_sha256"] == receipt["context"]["camera"]["sha256"]


def test_runner_rejects_mutated_after_snapshot():
    batch, tracking, camera, config = _objects()
    before = build_dispatch_receipt(
        solver="C", positional_args=(batch, "norm_r2"),
        keyword_args={"subsets": 1, "deadline": 17.5}, deadline=17.5,
        deadline_binding={"kind": "keyword", "key": "deadline"},
        context={"tracking": tracking, "camera": camera, "solver_config": config},
    )
    changed = build_dispatch_receipt(
        solver="C", positional_args=(PlaceholderBatch(np.zeros((4, 3))), "norm_r2"),
        keyword_args={"subsets": 1, "deadline": 17.5}, deadline=17.5,
        deadline_binding={"kind": "keyword", "key": "deadline"},
        context={"tracking": tracking, "camera": camera, "solver_config": config},
    )
    with pytest.raises(ValueError, match="changed across solver call"):
        runner._validate_dispatch_receipt({
            "argument_receipt_before": before,
            "argument_receipt_after": changed,
            "argument_state_unchanged": True,
        }, "C", {"solver": config})


def test_worker_recursively_rejects_explicit_truth_fields_but_allows_solver_score_diagnostics():
    worker._no_truth_or_score({"diagnostic": {"score": 0.25}})
    with pytest.raises(ValueError, match="Forbidden truth/evaluation"):
        worker._no_truth_or_score({"diagnostic": {"nested": {"truth_mapping": {}}}})


def test_v2_command_contains_exact_worker_arguments_and_single_resource_limit():
    cmd = runner_v2._command(
        "FC_SC",
        runner_v2.RUN / "FC_SC/S8878/payload",
        runner_v2.PUBLIC / "S8878",
        12345.5,
    )
    python_index = cmd.index("/runtime/bin/python")
    assert cmd[python_index + 1] == "/app/" + runner_v2.WORKER
    assert cmd[python_index + 2:] == ["S8878", "12345.5", "FC_SC"]
    assert [arg for arg in cmd if arg.startswith("--fsize=")] == [f"--fsize={64 * 2**20}:{64 * 2**20}"]
    assert not runner_v2.RUN.exists()
