"""Protocol regressions for the frozen N=5 held-out development experiment."""
from __future__ import annotations

import subprocess

import pytest

import run_v3_rebuild_v1_heldout_dev_20261125 as dev
import v3_rebuild_v1_heldout_dev_worker as mid


FIRST = [0, 1, 2, 3, 4]
SECOND = [1, 0, 2, 3, 4]
TOP = [{"mapping_columns": FIRST}, {"mapping_columns": SECOND}]


def evidence(j1, j2, depths=(True, True)):
    return [row | {"J": j, "positive_depth": depth}
            for row, j, depth in zip(TOP, (j1, j2), depths, strict=True)]


@pytest.mark.parametrize(("j1", "j2", "depths", "expected"), [
    (10.445943, 10.441967, (True, True), (SECOND, "switch")),
    (1.0, 2.0, (True, True), (FIRST, "middle_retains")),
    (2.0, 2.0 - 1e-9, (True, True), (FIRST, "middle_numerical_tie")),
    (4.0, 1.0, (False, True), (FIRST, "middle_depth_invalid")),
    (4.0, 1.0, (True, False), (FIRST, "middle_depth_invalid")),
])
def test_middle_switch_only_with_two_ordered_feasible_scores(j1, j2, depths, expected):
    assert mid.select(TOP, evidence(j1, j2, depths)) == expected


def test_incomplete_and_absent_comparisons_do_not_switch():
    assert mid.select(TOP, None, failed=True) == ([], "execution_failure")
    assert mid.select(TOP[:1], None) == (FIRST, "single_candidate")
    assert mid.select([], None) == ([], "no_candidate")
    with pytest.raises(ValueError, match="roster"):
        mid.select(TOP, list(reversed(evidence(1., 2.))))
    with pytest.raises(ValueError, match="roster"):
        mid.select(TOP, None)


def test_k2_has_no_middle_route():
    ep = {"top": TOP, "chosen": FIRST, "pool": [FIRST, SECOND], "feasible": [FIRST, SECOND],
          "resource": {"status": "returned", "wall_s": .1, "peak_rss_kib": 1}}
    held, decision = dev.heldout_view(ep, None, {"K": 2}, None, "test")
    assert held == ep
    assert decision["reason"] == "k2_unchanged"


@pytest.mark.parametrize(("failure", "state"), [("timeout", "wall_timeout"), ("malformed", "worker_failed")])
def test_stage_failures_remain_terminal_on_resume(tmp_path, monkeypatch, failure, state):
    monkeypatch.setattr(dev, "RUN", tmp_path)
    monkeypatch.setattr(dev.geom, "public_hashes", lambda _: {})
    monkeypatch.setattr(dev, "stage_command", lambda *_: ["synthetic-worker"])
    calls = []

    def execute(argv, **kwargs):
        calls.append(argv)
        if failure == "timeout":
            raise subprocess.TimeoutExpired(argv, kwargs["timeout"])
        return subprocess.CompletedProcess(argv, 0, stdout=b"not JSON", stderr=b"")

    monkeypatch.setattr(dev.subprocess, "run", execute)
    c = {"opaque_id": "0000000000000001", "parent_id": "toy", "K": 2, "public_sha256": {}}
    args = (c, tmp_path, "endpoint", {"mode": "completion"}, "test-registration", dev.WALL_S)
    with pytest.raises(FileNotFoundError):
        dev.run_stage(*args, sealed=True)
    assert calls == []
    r, sha = dev.run_stage(*args, sealed=False)
    assert r["payload"]["worker_state"] == state
    assert dev.run_stage(*args, sealed=False) == (r, sha)
    assert dev.run_stage(*args, sealed=True) == (r, sha)
    assert len(calls) == 1


def test_downstream_lock_cannot_replace_missing_upstream(tmp_path, monkeypatch):
    monkeypatch.setattr(dev, "RUN", tmp_path)
    (tmp_path / "prediction_lock.json").write_text("{}")
    with pytest.raises(RuntimeError, match="missing stage"):
        dev.preexisting_chain(False)


def test_frozen_registration_includes_selective_history():
    if not (dev.RUN / "registration.json").is_file():
        pytest.skip("completed experiment artifact not present")
    reg = dev.registration()
    assert (dev.RUN / "registration.json").read_bytes() == dev.geom.canonical(reg)
    assert len(reg["parents"]) == 20
    for run in (dev.geom.RUN_ROOT, dev.completion.RUN, dev.prior.RUN):
        path = run / "registration.json"
        old = dev.load(path)["parents"]
        for key, history in (("signature", "signatures"), ("seed", "seeds")):
            assert {p[key] for p in old} <= set(reg["known_history"][history])
            assert not set(reg["known_history"][history]) & {p[key] for p in reg["parents"]}
        for name in ("registration.json", "generation_lock.json", "dataset/manifest.json"):
            file = run / name
            assert reg["known_history"]["files"][str(file.relative_to(dev.ROOT))] == dev.geom.sha_file(file)


def test_verify_only_starts_no_workers_and_changes_no_checkpoints(monkeypatch):
    if not (dev.RUN / "summary.json").is_file():
        pytest.skip("completed experiment artifact not present")

    def forbid(*args, **kwargs):
        pytest.fail("read-only replay attempted a worker launch or an artifact write")

    monkeypatch.setattr(dev.subprocess, "run", forbid)
    monkeypatch.setattr(dev.geom, "store", forbid)
    out = dev.execute("verify")
    assert out["status"] == "STOP_HELDOUT_DEV"
    assert out["prediction_cases"] == len(out["score_sha256"]) == 40
    assert out["worker_receipts"] == 100
    assert out["gate"]["checks"]["k2_unchanged"]
    assert not out["gate"]["checks"]["zero_original_correct_regressions"]
