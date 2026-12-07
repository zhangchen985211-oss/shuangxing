"""Fast G1 entry tests without any legacy source, real data, or rendering."""
from dataclasses import replace

import numpy as np
import pytest

from audit_v4_1_g1_exclusion import REQUIREMENTS_SHA256, fixture
from dualstar.io.v4_reader import Exposures, PublicCamera
import v4_1_g1_entry as entry
import v4_1_g1_entry_qa as qa
import v4_1_g1_exclusion as gate
from v4_candidate_artifacts import digest, load


@pytest.mark.parametrize("fault,stage,reason", [
    ("lineage", "lock", "LINEAGE_LOCK_MISMATCH"),
    ("missing_source", "catalog", "MISSING_SOURCE"),
    ("missing_family", "catalog", "FAMILY_COVERAGE_MISMATCH"),
    ("lock_io", "lock", "LOCK_FAILURE"),
])
def test_preflight_stop_keeps_attempt_and_never_calls_renderer(tmp_path, monkeypatch, fault, stage, reason):
    policy, sources, proposals = fixture()
    lineage = {"kind": entry.LINEAGE_KIND, "fixture": "fixture-entry-test", "proposals": proposals}
    lineage_sha = gate.canonical_sha256(lineage)
    attempt = tmp_path / "fixture-attempt"
    if fault == "lineage":
        proposals["families"].pop()
    elif fault == "missing_source":
        sources.pop()
    elif fault == "missing_family":
        sources[0]["families"].pop()
    else:
        write = entry._json

        def lock_fault(path, row):
            if path.name == "private_batch_lock.json":
                raise OSError("fixed test I/O exception")
            write(path, row)

        monkeypatch.setattr(entry, "_json", lock_fault)
    monkeypatch.setattr(entry.render, "render_control_camera", lambda *a, **kw: pytest.fail("Unexpected renderer call"))

    def start():
        return entry.run_fixture_attempt(attempt, None, lineage, policy, sources, expected_lineage_sha256=lineage_sha,
                                         expected_requirements_sha256=REQUIREMENTS_SHA256)

    receipt = start()
    assert receipt["status"] == entry.STOPPED
    assert (receipt["stage"], receipt["reason"]) == (stage, reason)
    assert all(receipt[k] is False for k in gate.AUTHORIZATION_FLAGS)
    assert receipt["qa_completed_slots"] == 0 and receipt["current_slot"] is None
    assert not (attempt / "quarantine").exists()
    events = sorted((attempt / "journal").iterdir())
    assert load(events[-1]) == {"event": "ATTEMPT_TERMINAL", **receipt}
    assert receipt["batch_lock_sha256"] == (None if fault == "lock_io" else digest(attempt / "private_batch_lock.json"))
    with pytest.raises(FileExistsError):
        start()
    assert sorted((attempt / "journal").iterdir()) == events


def _qa_fixture():
    times = np.array([0., 2.])
    offsets = np.array([-.04, -.02, 0., .02, .04])
    weights = np.full(5, .2)
    shape = (len(times), 2)
    o = np.tile([7e6, 0., 0.], (len(times), 1))
    ov = np.tile([0., 7600., 0.], (len(times), 1))
    x = o[:, None, :] + np.array([[5., 0., 40.], [12., 0., 40.]])
    v = np.broadcast_to(ov[:, None, :], (*shape, 3)).copy()
    camera = PublicCamera(np.eye(3), 3, 3, .1)
    uv = (x - o[:, None, :])[..., :2] / 40.
    exposure = Exposures(np.zeros((len(times), 3, 3), dtype=np.uint16), times.copy())
    proposal = {"n": 2, "targets": np.c_[x[0], v[0]].tolist(), "observers": {"A": np.r_[o[0], ov[0]].tolist()}}
    local = np.array([102, 101])
    fields = {"time_s": times.copy(), "target_id": np.array([1, 2]), "local_truth_track_id": local.copy(),
              "visible_geometry": np.zeros(shape, dtype=bool), "uv_px": uv, "expected_e_on_sensor": np.zeros(shape),
              "nearest_visible_px": np.full(shape, np.inf), "observer_position_m": o, "observer_velocity_m_s": ov, "target_position_m": x, "target_velocity_m_s": v,
              "R_eci_to_camera": np.tile(np.eye(3), (len(times), 1, 1)), "depth_m": np.full(shape, 40.),
              "exposure_node_time_s": times[:, None] + offsets, "exposure_weights": weights.copy()}
    return fields, (exposure, camera, times, proposal, "A", local, offsets, weights)


def test_qa_accepts_consistent_but_dark_or_invisible_fixture():
    fields, args = _qa_fixture()
    assert set(fields) == qa.TRUTH_FIELDS
    _, _, local = qa._check_camera(fields, *args)
    assert local.tolist() == [102, 101]


@pytest.mark.parametrize("field,index,value,reason", [
    ("time_s", 0, -.1, "midpoints"),
    ("target_id", 0, 2, "identity"),
    ("local_truth_track_id", 0, 101, "identity"),
    ("exposure_node_time_s", (1, 2), 2.1, "integration"),
    ("exposure_weights", 0, .21, "integration"),
    ("target_velocity_m_s", (0, 0, 1), 7.6, "epoch states"),
    ("observer_position_m", (0, 0), 7000., "epoch states"),
    ("R_eci_to_camera", (0, 0, 0), -1., "rotation"),
    ("uv_px", (0, 0, 0), np.nan, "QA array"),
    ("uv_px", (0, 0, 0), .02, "reprojection"),
    ("depth_m", (0, 0), 0., "Depth"),
    ("expected_e_on_sensor", (1, 1), -1., "electron budget"),
    ("nearest_visible_px", (1, 1), 3., "neighbor"),
])
def test_qa_rejects_self_inconsistent_readback(field, index, value, reason):
    fields, args = _qa_fixture()
    fields[field][index] = value
    with pytest.raises(ValueError, match=reason):
        qa._check_camera(fields, *args)


def test_public_and_private_time_must_match_the_locked_grid():
    fields, (exposure, *args) = _qa_fixture()
    with pytest.raises(ValueError, match="midpoints"):
        qa._check_camera(fields, replace(exposure, timestamps_s=np.array([0., 1.])), *args)


def test_final_staging_rejects_tamper_and_extra_paths(tmp_path):
    private = tmp_path / "private_truth/S0001"
    anon = tmp_path / "anonymous_stage/S0001/algorithm_input"
    private.mkdir(parents=True)
    anon.mkdir(parents=True)
    file = anon / "A.npz"
    file.write_bytes(b"fixture")
    files = {str(file.relative_to(tmp_path)): digest(file)}
    entry._check_staging(tmp_path, ["S0001"], files)
    unexpected = anon / "unexpected"
    unexpected.mkdir()
    with pytest.raises(ValueError, match="directories"):
        entry._check_staging(tmp_path, ["S0001"], files)
    unexpected.rmdir()
    file.write_bytes(b"different")
    with pytest.raises(ValueError, match="hash mismatch"):
        entry._check_staging(tmp_path, ["S0001"], files)


def _portable_receipt(launcher):
    rows = {}
    for name, (status, stage, reason, renders, qa_calls, done) in launcher.EXPECT.items():
        successes = name == "clean_full_grid"
        t = {"status": status, "stage": stage, "reason": reason, "batch_lock_sha256": "a" * 64,
             "qa_completed_slots": done, "qa_frames": done * launcher.EXPOSURES, "no_replacement": True,
             "current_slot": done if status == entry.FAILED else None, **gate.AUTHORIZATION_FLAGS}
        if successes:
            t["qa_manifest_sha256"] = "b" * 64
        rows[name] = {"terminal": t, "render_calls": renders, "qa_calls": qa_calls,
                      "journal_events": ["ATTEMPT_STARTED", "BATCH_LOCKED", "ATTEMPT_TERMINAL"],
                      "whole_batch_single_track_comparisons": 2358 if renders else None,
                      "same_attempt_restart_blocked": True, "batch_completion_manifest_present": successes}
    hashes = launcher.expected_hashes()
    host = {k: f"{k}:[10]" for k in launcher.NAMESPACES}
    receipt = {"status": launcher.STATUS, **dict.fromkeys(launcher.NEGATIVE_FLAGS, False), "fixture_hashes": hashes, "results": rows,
               "full_grid_fixture_families": len(launcher.SLOTS), "full_grid_frames": len(launcher.SLOTS) * launcher.EXPOSURES,
               "preflight_stops": 6, "failure_receipts": 5, "address_space_bytes": launcher.AS_BYTES, "thread_counts": [1],
               "namespace_ids": {k: f"{k}:[11]" for k in host}}
    return receipt, host, {"fixture_hashes": hashes}


def test_portable_receipt_accepts_streams_as_a_stage():
    import run_v4_1_g1_entry as launcher

    receipt, host, reg = _portable_receipt(launcher)
    launcher.validate_receipt(receipt, host, reg)
    assert receipt["results"]["last_slot_effective_stream_conflict"]["terminal"]["stage"] == "streams"
    assert "namespace_ids" not in receipt


@pytest.mark.parametrize("mutation", ["raw_fields", "private_streams", "path_in_journal", "path_as_hash"])
def test_portable_receipt_rejects_non_allowlisted_content(mutation):
    import run_v4_1_g1_entry as launcher

    receipt, host, reg = _portable_receipt(launcher)
    case = receipt["results"]["last_slot_effective_stream_conflict"]
    if mutation == "raw_fields":
        receipt["targets"] = []
    elif mutation == "private_streams":
        case["terminal"]["streams"] = {"example": 1}
    elif mutation == "path_in_journal":
        case["journal_events"].append("/tmp/not-a-portable-value")
    else:
        case["terminal"]["batch_lock_sha256"] = "/tmp/not-a-digest"
    with pytest.raises(ValueError, match="Unexpected"):
        launcher.validate_receipt(receipt, host, reg)
