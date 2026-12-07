from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from dualstar.baselines import g0_v4_rank as rank
from dualstar.geometry import refinement
from v4_paired_randomness import seed_anchor
import v4_ua_bridge_pair_worker as worker
from test_v4_candidate import admit, raw_view
from test_v4_tracklet_bridge_probe_v2 import apply_fixture


def _tracking_and_cfg():
    tracking, cfg = apply_fixture([
        {"kind": "break", "frame": 3, "track_id": 0, "reason": "miss_limit"},
    ])
    tracking["opaque_id"] = "S0123"
    return tracking, cfg


def _decision(admitted):
    return {"admitted": admitted, "selected_exposures": [], "complete_track_counts": [2, 2]}


def test_ua_is_control_and_admitted_uab_skips_bridge(monkeypatch):
    source, _ = _tracking_and_cfg()
    calls = []
    batch = object()

    def admitted(tracking, camera, job):
        calls.append(tracking)
        return batch, _decision(True)

    monkeypatch.setattr(worker, "admitted", admitted)
    monkeypatch.setattr(worker, "apply_proposals", lambda *_: pytest.fail("bridge must not run"))
    effective, got_batch, before, after, audit = worker.prepare_effective_tracking(
        source, None, {"arm": "UA"}, "UA")
    assert effective is source and got_batch is batch and before == after
    assert audit["state"] == "control" and audit["links"] == []
    assert calls == [source]

    calls.clear()
    effective, got_batch, before, after, audit = worker.prepare_effective_tracking(
        source, None, {"arm": "UAB"}, "UAB")
    assert effective is source and got_batch is batch and before == after
    assert audit["state"] == "skipped_admitted" and audit["proposals"] is None
    assert calls == [source]


def test_uab_no_link_keeps_canonical_source_view_and_json_key_roundtrip(monkeypatch):
    source, _ = _tracking_and_cfg()
    original_hash = worker._tracking_sha(source)
    identity = {side: {0: 0, 1: 1} for side in ("A", "B")}
    no_proposals = {side: {"links": [], "rejected_pairs": {}} for side in ("A", "B")}
    monkeypatch.setattr(worker, "admitted", lambda *_: (None, _decision(False)))
    monkeypatch.setattr(worker, "apply_proposals", lambda *_: (deepcopy(source), identity, no_proposals))

    effective, batch, before, after, audit = worker.prepare_effective_tracking(
        source, None, {"arm": "UAB"}, "UAB")
    assert effective is source and batch is None and before == after
    assert audit["state"] == "no_link" and audit["links"] == []
    assert audit["source_tracking_sha256"] == audit["derived_tracking_sha256"] == original_hash
    assert audit["effective_tracking_sha256"] == original_hash
    assert json.loads(json.dumps(audit)) == audit
    assert audit["source_to_trial_track_ids"] == {
        "A": {"0": 0, "1": 1}, "B": {"0": 0, "1": 1},
    }


@pytest.mark.parametrize("admitted_after_bridge", [False, True])
def test_uab_rechecks_original_admission_and_preserves_only_source_observations(
    monkeypatch, admitted_after_bridge
):
    source, cfg = _tracking_and_cfg()
    original = deepcopy(source)
    calls = []

    def admitted(tracking, camera, job):
        calls.append(tracking)
        if tracking is source:
            return None, _decision(False)
        return (object() if admitted_after_bridge else None), _decision(admitted_after_bridge)

    monkeypatch.setattr(worker, "admitted", admitted)
    effective, batch, before, after, audit = worker.prepare_effective_tracking(
        source, None, {"arm": "UAB", "tracking": cfg["tracking"],
                      "exposures": cfg["exposures"]}, "UAB")

    assert source == original
    assert before["admitted"] is False and after["admitted"] is admitted_after_bridge
    assert audit["state"] == "applied" and audit["links"]
    assert len(calls) == 2 and calls[0] is source and calls[1] is effective
    assert (batch is not None) is admitted_after_bridge
    assert effective["frames"] == source["frames"]
    assert effective["windows"] == source["windows"]

    for side in ("A", "B"):
        source_refs = {tuple(ref) for track in source["variants"][0]["tracking"][side]["tracks"]
                       for ref in track["observations"]}
        derived_refs = [tuple(ref) for track in effective["variants"][0]["tracking"][side]["tracks"]
                        for ref in track["observations"]]
        assert set(derived_refs) == source_refs
        assert len(derived_refs) == len(set(derived_refs))
        events = effective["variants"][0]["tracking"][side]["events"]
        assert any(e.get("event_origin") == "online_source" for e in events)
        [bridge_event] = [e for e in events if e.get("event_origin") == "offline_bridge"]
        assert bridge_event["kind"] == "exploratory_bridge"
        assert bridge_event["source_track_ids"] == [0, 1]
        assert bridge_event["boundary_frames"] == [2, 3]

    mapping = audit["source_to_trial_track_ids"]
    assert json.loads(json.dumps(mapping)) == mapping
    for link in audit["links"]:
        assert link["new_track_id"] == mapping[link["side"]][str(link["before_track_id"])]
        assert link["new_track_id"] == mapping[link["side"]][str(link["after_track_id"])]
        assert all(tuple(ref) in {
            tuple(r) for track in source["variants"][0]["tracking"][link["side"]]["tracks"]
            for r in track["observations"]
        } for ref in link["observations"])


def _audit_fixture(batch):
    mapping = list(range(len(batch.ids_a)))
    anchor = seed_anchor(worker.EXPERIMENT_ID, batch.scene_id)
    subset = list(range(5))
    subset_seed = refinement._sha_seed(anchor, mapping, worker.GLOBAL_SEED,
                                      worker.SEED_FAMILY, "five_point_subset_table")
    cv_seed = refinement._sha_seed(anchor, mapping, worker.GLOBAL_SEED,
                                   worker.SEED_FAMILY, f"five_point_opencv_{tuple(subset)}")
    paired = {
        "protocol": worker.PAIRED_RANDOMNESS_PROTOCOL,
        "experiment_id": worker.EXPERIMENT_ID,
        "scene_id": batch.scene_id,
        "actual_input_sha256": batch.input_hash,
        "seed_anchor_sha256": anchor,
        "seed_family": worker.SEED_FAMILY,
        "global_seed": worker.GLOBAL_SEED,
    }
    observed = {
        "mapping_columns": mapping,
        "actual_input_sha256": batch.input_hash,
        "rng_input_sha256": anchor,
        "global_seed": worker.GLOBAL_SEED,
        "seed_family": worker.SEED_FAMILY,
        "five_point_subsets_requested": worker.job_config("UA")["solver"]["five_point_subsets"],
        "subset_indices": [subset],
        "subset_seed": subset_seed,
        "five_point_subsets": 1,
        "five_point_roots": 2,
        "five_point_calls": [{"seed": cv_seed, "status": "ok"}],
        "seed_count": 4,
        "timed_out": False,
    }
    recorded = {"mapping_columns": mapping, "five_point_subsets": 1,
                "subset_indices": [subset], "roots": 2, "seed_count": 4}
    output = {
        "scene_id": batch.scene_id,
        "input_hash": batch.input_hash,
        "reason_codes": [],
        "diagnostics": {
            "timed_out": False,
            "mappings_possible": math.factorial(len(batch.ids_a)),
            "mappings_ranked": 1,
            "mappings_started": 1,
            "mappings_completed": 1,
            "ranked_beam": [{"mapping_columns": mapping, "rank_J": 0.0}],
            "mapping_seeds": [recorded],
        },
    }
    return output, paired, [observed]


def test_seed_audit_checks_actual_rank_to_five_point_chain_and_exact_rng_seed():
    batch, decision = admit(raw_view())
    assert decision["admitted"]
    output, paired, calls = _audit_fixture(batch)
    worker._audit_pose_seed_calls(output, paired, calls, batch)

    changed = deepcopy(calls)
    changed[0]["five_point_calls"][0]["seed"] += 1
    with pytest.raises(ValueError, match="real five-point entry"):
        worker._audit_pose_seed_calls(output, paired, changed, batch)

    changed_pair = {**paired, "seed_anchor_sha256": "0" * 64}
    with pytest.raises(ValueError, match="receipt"):
        worker._audit_pose_seed_calls(output, changed_pair, calls, batch)


def _run_single_real_mapping(monkeypatch, batch, *, deadline):
    mapping = tuple(range(len(batch.ids_a)))
    monkeypatch.setattr(rank, "_rankings", lambda *_: iter([(0.0, mapping)]))
    monkeypatch.setattr(worker, "solve_affine",
                        lambda current, tracking, camera, stop:
                        rank.solve(current, "norm_r2", subsets=1, deadline=stop))
    return worker.solve_candidate(batch, {"opaque_id": batch.scene_id}, None, deadline)


def test_real_rank_mapping_seed_and_five_point_entry_are_observed(monkeypatch):
    batch, decision = admit(raw_view())
    assert decision["admitted"]
    prediction, audit = _run_single_real_mapping(monkeypatch, batch, deadline=time.monotonic() + 15)
    assert audit["pose_seed_call_count"] == 1
    [call] = audit["pose_seed_calls"]
    assert call["mapping_columns"] == prediction["diagnostics"]["ranked_beam"][0]["mapping_columns"]
    assert call["timed_out"] is False
    assert len(call["five_point_calls"]) == call["five_point_subsets"] == 1
    assert prediction["diagnostics"]["mapping_seeds"][0]["roots"] == call["five_point_roots"]


def test_real_pose_seed_timeout_tail_is_allowed_but_recorded_exactly(monkeypatch):
    batch, decision = admit(raw_view())
    assert decision["admitted"]
    original_fit = rank._fit_mapping

    def expire_inside_fit(current, mapping, cost, stop, subsets, diagnostic):
        return original_fit(current, mapping, cost, time.monotonic() - 1, subsets, diagnostic)

    monkeypatch.setattr(rank, "_fit_mapping", expire_inside_fit)
    prediction, audit = _run_single_real_mapping(monkeypatch, batch, deadline=time.monotonic() + 15)
    diag = prediction["diagnostics"]
    assert diag["timed_out"] is True
    assert diag["mappings_started"] == 1 and diag["mappings_completed"] == 0
    assert diag["mapping_seeds"] == []
    assert audit["pose_seed_call_count"] == 1
    [call] = audit["pose_seed_calls"]
    assert call["timed_out"] is True and call["subset_indices"] == []


def test_temporary_random_and_five_point_patches_restore_on_exception(monkeypatch):
    batch, decision = admit(raw_view())
    assert decision["admitted"]
    original_pose_seeds = rank.pose_seeds
    original_five_point = refinement._five_point_matrix

    def fail(*_args, **_kwargs):
        raise RuntimeError("synthetic five-point failure")

    monkeypatch.setattr(refinement, "_five_point_matrix", fail)
    monkeypatch.setattr(rank, "_rankings",
                        lambda *_: iter([(0.0, tuple(range(len(batch.ids_a))))]))
    monkeypatch.setattr(worker, "solve_affine",
                        lambda current, tracking, camera, stop:
                        rank.solve(current, "norm_r2", subsets=1, deadline=stop))
    with pytest.raises(RuntimeError, match="synthetic five-point failure"):
        worker.solve_candidate(batch, {"opaque_id": batch.scene_id}, None, time.monotonic() + 15)
    assert rank.pose_seeds is original_pose_seeds
    assert refinement._five_point_matrix is fail
    assert original_five_point is not fail
