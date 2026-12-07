"""Gate B.2 pipeline tests; every observation and label in this module is synthetic."""

from dataclasses import asdict
from hashlib import sha256
from itertools import product
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

from dualstar.baselines import v4_partial_unknown as core
from dualstar.geometry.essential import tangent_basis
from dualstar.io.v4_candidate import admit_candidate, canonical_json
from dualstar.io.v4_partial_candidate import admit_partial, semantic_hash
from test_v4_candidate import raw_view
from test_v4_partial_unknown import EXPOSURES, positive_case
from test_v4_tracklets import SID, SOURCE_SHA

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import evaluate_v4_partial_train as evaluator
import run_v4_partial_train as runner
from v4_candidate_artifacts import LOCK_NAME, digest, load, write
from v4_partial_train_verify import check_prediction
from v4_partial_train_worker import METHOD, MEMORY_BYTES, settings


def view_for_tracks(a, b):
    view = raw_view()
    raw = view["batch"]
    f = raw["quality_flags"]
    f["selected_exposures"] = [asdict(p) for p in EXPOSURES]
    for side, tracks in (("a", a), ("b", b)):
        cells = {field: [] for field in ("bearing", "covariance", "sigma", "orig", "valid", "time")}
        ids = list(tracks)
        by_frame = {i: {r.frame: r for r in tracks[i]} for i in ids}
        for pair in EXPOSURES:
            frame, time_s = getattr(pair, f"frame_{side}"), getattr(pair, f"time_{side}_s")
            row = [by_frame[i].get(frame) for i in ids]
            cells["time"].append([time_s] * len(ids))
            cells["valid"].append([r is not None for r in row])
            cells["bearing"].append([np.asarray(r.bearing).tolist() if r else None for r in row])
            cells["covariance"].append([np.asarray(r.covariance).tolist() if r else None for r in row])
            cells["sigma"].append([float(np.sqrt(np.linalg.eigvalsh(r.covariance)[-1])) if r else None for r in row])
            cells["orig"].append([{"frame": frame, "peak": j, "timestamp_s": time_s, "u": 10. + j, "v": 20.,
                                   "residual_rms_adu": .5, "flags": {"edge": False, "merged": False, "saturated": False},
                                   "score": 8., "bearing": np.asarray(r.bearing).tolist(), "tangent_basis": tangent_basis(r.bearing).tolist(),
                                   "covariance_px2": [[.1, 0.], [0., .1]],
                                   "covariance_tangent_rad2": np.asarray(r.covariance).tolist()} if r else None for j, r in enumerate(row)])
        for k, field in (("bearing", f"bearing_{side}"), ("covariance", f"covariance_{side}_tangent"), ("sigma", f"sigma_{side}_rad"),
                         ("valid", f"valid_{side}"), ("time", f"times_{side}_s")):
            raw[field] = cells[k]
        raw[f"tracklet_ids_{side}"] = ids
        f[f"original_observations_{side}"] = cells["orig"]
    rehash(view)
    return view


def rehash(view):
    raw = view["batch"]
    raw["input_hash"] = sha256(canonical_json({k: v for k, v in raw.items() if k != "input_hash"})).hexdigest()


def fixture(name="rectangle"):
    a, b, edges, *_ = positive_case()
    if name == "unsupported":
        for i in (5, 90):
            a[i] = a[i][:1]
        edges = ()
    elif name == "masked_rectangle":
        a[90] = a[90][:1]
    return view_for_tracks(a, b), list(map(list, edges))


def job_for(view):
    return {"selected_raw_view_sha256": sha256(canonical_json(view)).hexdigest(), "tracking_sha256": SOURCE_SHA,
            "configuration": settings(), "runtime_versions": runner.runtime_versions()}


def setup_single(tmp_path, view):
    reg_path = tmp_path / "registration.json"
    run = tmp_path / "run"
    run.mkdir()
    job = job_for(view)
    host = runner.namespace_ids()
    _, decision = admit_partial(view, scene_id=SID, tracking_sha256=SOURCE_SHA)
    expected = semantic_hash(decision)
    reg = {"kind": runner.KIND, "method": METHOD, "configuration": settings(), "runtime_versions": runner.runtime_versions(),
           "roster": [SID], "inputs": {SID: {**{k: job[k] for k in ("selected_raw_view_sha256", "tracking_sha256")},
                                                  "public_admission_sha256": expected}}, "artifact_sha256": {},
           "eval_protocol_sha256": "a" * 64}
    write(reg_path, reg)
    write(run / "launch.json", {"host_namespaces": host, "registration_sha256": digest(reg_path)})
    return reg_path, run, reg, job, host, expected


@pytest.mark.parametrize("name, counts, admitted", [("rectangle", [4, 5], True), ("masked_rectangle", [3, 5], True),
                                                   ("unsupported", [2, 5], False)])
def test_public_graph_before_seed_search(name, counts, admitted, monkeypatch):
    view, _ = fixture(name)
    monkeypatch.setattr(core, "_seed_rows", lambda *_: pytest.fail("admission invoked seed search"))
    batch, decision = admit_partial(view, scene_id=SID, tracking_sha256=SOURCE_SHA)
    assert decision["complete_track_counts"] == counts and decision["structural_m_max"] == 2 * min(counts)
    assert decision["admitted"] is (batch is not None) is admitted
    assert decision["public_edges"] == ([list(e) for e in product(batch.tracks_a, batch.tracks_b)] if admitted else [])
    assert len(decision["excluded_tracks"]["a"]) == 4 - counts[0]
    if batch:
        assert all(len(track) == 2 for track in batch.tracks_a.values())
    else:
        assert decision["reasons"] == ["STRUCTURAL_SUPPORT_INSUFFICIENT"]
    assert admit_candidate(view, scene_id=SID, tracking_sha256=SOURCE_SHA)[0] is None


@pytest.mark.parametrize("kind", ["secret_observation_field", "invented_mask_point", "changed_covariance", "wrong_binding", "timing"])
def test_legacy_provenance_remains_fail_closed(kind):
    view, _ = fixture("masked_rectangle")
    raw, sha = view["batch"], SOURCE_SHA
    obs = raw["quality_flags"]["original_observations_a"]
    if kind == "secret_observation_field":
        obs[0][0]["target_id"] = 1
    elif kind == "invented_mask_point":
        obs[1][-1] = obs[1][0]
    elif kind == "changed_covariance":
        raw["covariance_a_tangent"][0][0][0][0] *= 2
    elif kind == "wrong_binding":
        sha = "a" * 64
    else:
        raw["quality_flags"]["selected_exposures"][0]["time_a_s"] = 45.5
        raw["times_a_s"][0] = [45.5] * len(raw["times_a_s"][0])
        for o in obs[0]:
            o["timestamp_s"] = 45.5
    rehash(view)
    batch, d = admit_partial(view, scene_id=SID, tracking_sha256=sha)
    assert batch is None and d["public_edges"] == []
    assert d["reasons"] == (["TIME_OFF_TARGET", "TIME_NOT_ALIGNED"] if kind == "timing" else ["INPUT_INVALID"])


def test_max_tracks_rejected_without_cropping():
    a, b, *_ = positive_case()
    a.update({200 + j: a[90] for j in range(5)})
    batch, d = admit_partial(view_for_tracks(a, b), scene_id=SID, tracking_sha256=SOURCE_SHA)
    assert batch is None and d["complete_track_counts"] == [9, 5] and d["reasons"] == ["TRACK_COUNT_UNSUPPORTED"]


@pytest.fixture(scope="module")
def locked_rect(tmp_path_factory):
    assert shutil.which("bwrap"), "Gate B.2 requires real namespace isolation, not a skipped worker"
    view, expected_mapping = fixture()
    reg_path, run, reg, job, host, expected_graph = setup_single(tmp_path_factory.mktemp("partial_rectangle"), view)
    scene = run / "scenes" / SID
    terminal = runner.run_one(SID, scene, canonical_json(view), job, host, expected_admission_sha=expected_graph)
    runner.freeze(reg_path, run, reg)
    return reg_path, run, scene, terminal, expected_mapping


def test_real_worker_mounts_only_public_input_and_replays(locked_rect):
    reg, run, scene, terminal, expected = locked_rect
    assert terminal["status"] == "complete", (scene / "worker.log").read_text()
    assert terminal["isolation_verified"] and terminal["resource_verified"] and terminal["disposition"] == "candidate_only", terminal
    assert not terminal["solver_timed_out"]
    a = load(scene / "payload/admission.json")
    p = load(scene / "payload/prediction.json")
    assert a["address_space_rlimit"] == [MEMORY_BYTES, MEMORY_BYTES]
    assert {x["num_threads"] for x in a["thread_pools"]} == {1} and a["opencv_threads"] == 1
    assert all(a["isolation"]["unavailable"].values())
    assert p["predicted_mapping"] == expected and p["seeds_started"] == 240
    for forbidden in ("truth", "design_n", "original_admitted", "roster", "norm_r2"):
        assert forbidden not in load(scene / "job.json")
    runner.verify_run(reg, run)


@pytest.mark.parametrize("stage", ["terminal", "prediction", "launch", "relabeled_terminal", "semantic_witness", "bad_rss", "bad_namespace"])
def test_frozen_tampering_blocks_all_labels(locked_rect, tmp_path, monkeypatch, stage):
    original_reg, original, _, _, _ = locked_rect
    reg_path = tmp_path / "registration.json"
    shutil.copyfile(original_reg, reg_path)
    run = tmp_path / "run"
    shutil.copytree(original, run)
    scene = run / "scenes" / SID
    patch = {"terminal": "terminal.json", "prediction": "payload/prediction.json", "launch": "../../launch.json",
             "relabeled_terminal": "terminal.json", "semantic_witness": "payload/prediction.json",
             "bad_rss": "payload/admission.json", "bad_namespace": "payload/admission.json"}[stage]
    path = (scene / patch).resolve()
    value = load(path)
    if stage in ("terminal", "relabeled_terminal"):
        value["disposition"] = "undetermined"
    elif stage == "launch":
        value["host_namespaces"] = {}
    elif stage == "semantic_witness":
        value["candidates"][0]["J_part"] += 1.
    elif stage == "bad_rss":
        value["address_space_rlimit"] = [MEMORY_BYTES * 2] * 2
    elif stage == "bad_namespace":
        value["isolation"]["namespaces"] = load(run / "launch.json")["host_namespaces"]
    else:
        value["predicted_mapping"] = []
    path.unlink()
    write(path, value)
    if stage in ("relabeled_terminal", "semantic_witness", "bad_rss", "bad_namespace"):
        (run / LOCK_NAME).unlink()
        runner.freeze(reg_path, run, load(reg_path))
    monkeypatch.setattr(evaluator, "_open_control_receipts", lambda *_: pytest.fail("Opened labels before verifying public lock"))
    result = evaluator.evaluate(reg_path, run)
    assert result["status"] == "invalid" and not result["scope"]["frozen_label_stage_entered"]
    assert result["sequence_denominator"] == 1 and not result["gate_B3"]["passed"]


def test_missing_support_creates_no_prediction(locked_rect, tmp_path):
    view, _ = fixture("unsupported")
    reg_path, run, reg, job, host, expected_graph = setup_single(tmp_path, view)
    scene = run / "scenes" / SID
    term = runner.run_one(SID, scene, canonical_json(view), job, host, expected_admission_sha=expected_graph)
    assert term["status"] == "complete", (scene / "worker.log").read_text()
    assert term["admitted"] is False and term["disposition"] == "admission_rejected" and term["association_state"] == "undetermined"
    d = load(scene / "payload/admission.json")["decision"]
    assert d["structural_m_max"] == 4 and d["public_edges"] == []
    assert not (scene / "payload/prediction.json").exists()
    runner.freeze(reg_path, run, reg)
    runner.verify_run(reg_path, run)


def test_cooperative_deadline_before_first_seed():
    view, _ = fixture()
    batch, d = admit_partial(view, scene_id=SID, tracking_sha256=SOURCE_SHA)
    out = core.solve_partial_unknown_synthetic(batch.exposures, batch.tracks_a, batch.tracks_b, deadline=0.)
    assert out["termination"] == "WALL_TIMEOUT" and out["seeds_started"] == 0 and out["state"] == "undetermined"
    result = {**out, "scene_id": SID, "method": METHOD, "input_hash": d["raw_batch_sha256"], "predicted_mapping": [],
              "public_admission_sha256": semantic_hash(d), "confirmation_policy": "candidate_only"}
    check_prediction(result, batch, d, SID)


@pytest.mark.parametrize("failure", ["error", "timeout"])
def test_worker_failure_preserves_terminal_without_retry(tmp_path, monkeypatch, failure):
    view, _ = fixture()
    reg_path, run, reg, job, host, expected_graph = setup_single(tmp_path, view)
    scene = run / "scenes" / SID
    command = ["/usr/bin/false"] if failure == "error" else ["/usr/bin/sleep", "10"]
    monkeypatch.setattr(runner, "_command", lambda *_: command)
    monkeypatch.setattr(runner, "WORKER_TIMEOUT_S", .1)
    term = runner.run_one(SID, scene, canonical_json(view), job, host, expected_admission_sha=expected_graph)
    assert term["status"] == "worker_" + failure and not term["isolation_verified"] and not term["resource_verified"]
    assert term["admitted"] is None and term["association_state"] is None
    runner.freeze(reg_path, run, reg)
    runner.verify_run(reg_path, run)
    with pytest.raises(ValueError, match="no retries"):
        runner.run_once(reg_path, run)


def _labels_fixture(mapping):
    stable = {"A": {1: 7, 2: 8, 3: 9}, "B": {11: 7, 12: 8, 13: 9}}
    case = {"admitted": True, "frozen_ids": {c: set(v) for c, v in stable.items()},
            "pred": {"confirmation_policy": "candidate_only", "state": "candidate_only", "predicted_mapping": mapping}}
    label = {"common_ids": [7, 8, 9, 10], "historical_common_ids": [7, 8, 9]}
    return case, label, stable


def test_scoring_g_eligible_distinct_from_prediction_and_all_stable_tracks():
    case, labels, stable = _labels_fixture([[1, 11]])
    score = evaluator._score_trial(case, labels, stable, [[1, 11], [2, 12], [3, 11]])
    assert score["sets"] == {"C": [7, 8, 9, 10], "G": [7, 8, 9], "G_eligible": [7, 8], "TP_ids": [7]}
    assert score["losses"] == {"front_end": 1, "admission": 1, "association_misses": 1, "extra_edges": 0}
    case["pred"] = None  # Still publicly eligible regardless of a truncated/failed solver.
    undone = evaluator._score_trial(case, labels, stable, [[1, 11], [2, 12], [3, 11]])
    assert undone["sets"]["G_eligible"] == [7, 8] and undone["losses"]["association_misses"] == 2
    assert evaluator._score_trial({**case, "admitted": False}, labels, stable, [])["losses"]["admission"] == 3


def test_scoring_rejects_tp_outside_public_graph():
    case, labels, stable = _labels_fixture([[1, 11]])
    with pytest.raises(ValueError, match="G_eligible"):
        evaluator._score_trial(case, labels, stable, [[2, 12]])


@pytest.mark.parametrize("failure", [None, "refused_tp", "refused_fp", "admitted_tp", "admitted_exact", "admitted_fp",
                                     "timeout", "worker", "isolation", "resource", "solver_wall", "worker_wall"])
def test_stop_gate_predicates(failure):
    c = {"TP": 4, "FP": 1, "scene_exact": 1}
    a, r = c.copy(), {"TP": 2, "FP": 1}
    term = {"isolation_verified": True, "resource_verified": True, "status": "complete", "solver_timed_out": False}
    timing = {"solver_s": 1., "worker_wall_s": 2.}
    if failure == "refused_tp":
        r["TP"] = 0
    elif failure == "refused_fp":
        r["FP"] = 2
    elif failure == "admitted_tp":
        a["TP"] -= 1
    elif failure == "admitted_exact":
        a["scene_exact"] -= 1
    elif failure == "admitted_fp":
        a["FP"] += 1
    elif failure == "timeout":
        term["solver_timed_out"] = True
    elif failure == "worker":
        term["status"] = "worker_timeout"
    elif failure in ("isolation", "resource"):
        term[f"{failure}_verified"] = False
    elif failure in ("solver_wall", "worker_wall"):
        timing[f"{failure}_s" if failure == "worker_wall" else "solver_s"] = 99.
    summaries = {"original_refused": {"trial": r, "norm_r2": {"TP": 0}}, "original_admitted": {"trial": a, "norm_r2": c}}
    rule = evaluator._gate(summaries, [{"terminal": term, "timing": timing}])
    assert rule["passed"] is (failure is None)


def test_locked_end_to_end_synthetic_score_and_read_only_replay(locked_rect, monkeypatch):
    reg, run, scene, term, expected = locked_rect
    raw = load(scene / "raw_view.json")
    ids = {c: set(raw["batch"][f"tracklet_ids_{c.lower()}"]) for c in ("A", "B")}
    stable = {side: {edge[j]: k for k, edge in enumerate(expected, start=1)} for j, side in enumerate(("A", "B"))}
    label = {"common_ids": [1, 2, 3], "historical_common_ids": [1, 2]}
    g0_case = {"sid": SID, "design_n": 6, "admitted": False, "frozen_ids": ids, "pred": None,
               "pairs": raw["batch"]["quality_flags"]["selected_exposures"]}
    old = evaluator._score_edges(g0_case, label, stable)
    timings = {k: {"solver_s": None, "worker_wall_s": .5} for k in ("g0", "norm_r2")}
    control_calls = []

    def labels(reopened_reg):
        assert reopened_reg == load(reg) and (run / LOCK_NAME).exists()
        control_calls.append(True)
        return {SID: {"g0_case": g0_case, "label": label, "stable": stable, "norm_r2": old, "g0": old, "control_timing": timings}}

    monkeypatch.setattr(evaluator, "_open_control_receipts", labels)
    monkeypatch.setattr(evaluator, "COMPARISON", {"scenes": 1, "common_ids": 3, "original_admitted_scenes": 0,
                                                 "original_refused_scenes": 1, "primary_score": {"TP": 0, "FP": 0, "FN": 3, "scene_exact": 0}})
    monkeypatch.setattr(core, "solve_partial_unknown_synthetic", lambda *_: pytest.fail("Evaluator executed a new search"))
    checksums = {p: digest(p) for p in run.rglob("*") if p.is_file()}
    first = evaluator.evaluate(reg, run)
    assert first["status"] == "scored_train_only_partial_comparison", first
    assert first["scope"]["frozen_label_stage_entered"] and first["gate_B3"]["passed"]
    assert first["sequences"][0]["trial"]["sets"]["TP_ids"] == [1, 2, 3]
    assert first == evaluator.evaluate(reg, run) and len(control_calls) == 2
    assert checksums == {p: digest(p) for p in run.rglob("*") if p.is_file()}
