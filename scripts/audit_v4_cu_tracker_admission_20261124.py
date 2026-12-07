"""Replay the fixed tracker-only change through the original v4 adapter on both C/U batches."""

import argparse
from collections import Counter
from pathlib import Path
import fcntl
import os
import resource
import sys

from audit_v4_cu_shortlist_rank_coverage_20261124 import (
    BATCHES, MEMORY, PYTHON, ROOT, _locked_json, _open_batch,
)
from dualstar.io.v4_reader import _camera
from run_v4_cl_uniform_refit_20261124 import _save_atomic
from threadpoolctl import threadpool_info, threadpool_limits
from v4_1_full_dev_worker import admitted
from v4_candidate_artifacts import digest, load, require
from v4_f0_track_worker import track_windows


OUT = ROOT / "runs/20261124_v4_cu_tracker_admission_diagnostics_v1"
SCREEN = "shuangxing_v4_cu_tracker_admission_20261124"
EARLIER = ROOT / "reports/20261124_v4_cl_tracker_observation_coverage.json"
EARLIER_SHA = "f47a6ecb3956572ea210838d5ee1060800af8392f13ed5125f1cfe39b95abbd3"
CONFIG_KEY = "acceleration_sigma_rad_s2"
CONFIGS = {"baseline": 3e-5, "accel_00006": 6e-5}
SIDES = ("A", "B")


def _labels(score):
    return {side: {(row["frame"], match["detection"]): match["target_id"]
                   for row in score["detections"] if row["camera"] == side for match in row["matches"]}
            for side in SIDES}


def _coverage(tracking, labels, common):
    [variant] = tracking["variants"]
    [handoff] = variant["windows"]
    evidence = {}
    for side in SIDES:
        tracks = {row["track_id"]: row["observations"] for row in variant["tracking"][side]["tracks"]}
        selected = handoff["cameras"][side]["eligible"]
        observations = [list(map(tuple, tracks[row["track_id"]])) for row in selected]
        ids = [[labels[side].get(ref) for ref in refs] for refs in observations]
        counts = Counter(track[0] for track in ids if track and track[0] is not None and len(set(track)) == 1)
        refs = [ref for track in observations for ref in track]
        evidence[side] = {
            "eligible_tracks": len(selected), "unmatched_observations": sum(t is None for track in ids for t in track),
            "non_pure_or_unmatched_tracks": len(selected) - sum(counts.values()),
            "duplicate_references": len(refs) - len(set(refs)),
            "missing_common_targets": sorted(common - counts.keys()),
            "selected_endpoint_refs": [[[obs["frame"], obs["peak"]] for obs in row["observations"]]
                                       for row in selected],
            "complete": bool(common and counts == Counter({target: 1 for target in common})
                             and len(selected) == len(common) and len(refs) == len(set(refs))),
        }
    return evidence


def _evaluate_scene(si, source, prior):
    run, public, reg, evaluation, pred_lock, manifest = source
    scene = reg["scenes"][si]
    sid = scene["opaque_id"]
    payload = _locked_json(run / "C" / sid / "payload/result.json",
                           pred_lock["scene_artifacts"]["C"][sid]["payload/result.json"])
    frozen = payload["tracking"]
    score = evaluation["rows"]["C"][si]["score"]
    require(score["window"] == "defined" and score["admitted"] == payload["admission"]["admitted"],
            f"Scored baseline does not bind to saved admission: {sid}")
    job = reg["jobs"]["C"]
    require(job["tracking"][CONFIG_KEY] == CONFIGS["baseline"], "Unregistered baseline tracker configuration")
    rel = f"{sid}/algorithm_input/camera.json"
    require(digest(public / rel) == manifest["files"][rel], f"Camera receipt changed: {sid}")
    camera = _camera(public / rel)
    common, labels = set(score["common_ids"]), _labels(score)
    [window] = frozen["windows"]
    require(window["k"] == 2 and len(window["pairs"]) == 2, "Unexpected original pair window")
    endpoint_misses = {side: [{"frame": frame,
                              "missing_common_ids": sorted(common - {target for (i, _), target in labels[side].items() if i == frame})}
                             for frame in (pair[f"frame_{side.lower()}"] for pair in window["pairs"])] for side in SIDES}

    variants = {}
    for name, setting in CONFIGS.items():
        cfg = {**job, "tracking": {**job["tracking"], CONFIG_KEY: setting}}
        variants_out = track_windows(frozen["frames"], frozen["windows"], cfg)
        replay = {**frozen, "variants": variants_out}
        candidate, decision = admitted(replay, camera, cfg)
        if name == "baseline":
            require(replay == frozen and decision == payload["admission"],
                    f"Baseline tracker or adapter replay differs: {sid}")
        evidence = _coverage(replay, labels, common)
        strict = all(evidence[side]["complete"] for side in SIDES)
        if prior is not None:
            require(strict == prior["scenes"][name][sid]["strict_complete_handoff"],
                    f"Previously scored strict handoff differs: {name}/{sid}")
        variants[name] = {"adapter_admitted": candidate is not None,
                          "adapter_reasons": decision["reasons"],
                          "complete_track_counts": decision.get("complete_track_counts"),
                          "strict_complete_handoff": strict,
                          "usable_full_handoff": candidate is not None and strict,
                          "candidate_input_hash": candidate.input_hash if candidate else None,
                          "cameras": evidence}
    c, alternative = (variants[name] for name in CONFIGS)
    both_admitted = c["adapter_admitted"] and alternative["adapter_admitted"]
    return {"opaque_id": sid, "design_n": scene["n"], "baseline_km": scene["baseline_km"],
            "frozen_scene_exact": {arm: evaluation["rows"][arm][si]["score"]["scene_exact"] for arm in ("C", "U")},
            "endpoint_detection_misses": endpoint_misses,
            "both_admitted_input_hash_unchanged": (c["candidate_input_hash"] == alternative["candidate_input_hash"]
                                                  if both_admitted else None),
            "both_admitted_endpoint_references_unchanged": (all(
                c["cameras"][side]["selected_endpoint_refs"] == alternative["cameras"][side]["selected_endpoint_refs"]
                for side in SIDES) if both_admitted else None),
            "variants": variants}


def _summary(rows):
    metrics = ("adapter_admitted", "strict_complete_handoff", "usable_full_handoff")
    out = {"roster_families": len(rows), "both_admitted_input_changed": [], "both_admitted_endpoints_changed": []}
    for metric in metrics:
        baseline, alt = ({row["opaque_id"] for row in rows if row["variants"][name][metric]} for name in CONFIGS)
        out[metric] = {"baseline": len(baseline), "accel_00006": len(alt),
                       "gained": sorted(alt - baseline), "lost": sorted(baseline - alt)}
    for row in rows:
        for field, key in (("both_admitted_input_hash_unchanged", "both_admitted_input_changed"),
                           ("both_admitted_endpoint_references_unchanged", "both_admitted_endpoints_changed")):
            if row[field] is False:
                out[key].append(row["opaque_id"])
    out["baseline_refusals"] = [row["opaque_id"] for row in rows if not row["variants"]["baseline"]["adapter_admitted"]]
    out["baseline_refusals_with_missing_common_target_at_an_endpoint"] = [row["opaque_id"] for row in rows
        if not row["variants"]["baseline"]["adapter_admitted"]
        and any(item["missing_common_ids"] for frames in row["endpoint_detection_misses"].values() for item in frames)]
    out["saved_exact_losses_at_adapter"] = [row["opaque_id"] for row in rows if row["frozen_scene_exact"]["U"]
        and row["opaque_id"] in out["adapter_admitted"]["lost"]]
    return out


def audit(verify):
    require(os.environ.get("STY", "").partition(".")[2] == SCREEN and sys.executable == PYTHON
            and resource.getrlimit(resource.RLIMIT_AS) == (MEMORY, MEMORY),
            "Use the named screen and shuangxing environment with the 2-GiB limit")
    pools = threadpool_info()
    require(pools and all(pool["num_threads"] == 1 for pool in pools), "Expected single-threaded native pools")
    OUT.mkdir(mode=0o700, exist_ok=True)
    with (OUT / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        opened = {key: _open_batch(key) for key in BATCHES}
        prior = _locked_json(EARLIER, EARLIER_SHA)
        registration = {"kind": OUT.name, "scope": "post_lock_tracker_only_adapter_diagnostic_two_synthetic_dev_batches",
                        "inputs": {key: binding for key, (_, binding) in opened.items()},
                        "source_sha256": {str(path.relative_to(ROOT)): digest(path) for path in (
                            Path(__file__).resolve(), ROOT / "scripts/audit_v4_cu_shortlist_rank_coverage_20261124.py",
                            ROOT / "scripts/v4_f0_track_worker.py")}, "prior_strict_handoff_sha256": EARLIER_SHA,
                        "single_tracking_field": CONFIG_KEY, "configs": CONFIGS, "screen": SCREEN,
                        "memory_bytes": MEMORY, "native_threads": 1, "python": sys.version.split()[0]}
        record = OUT / "registration.json"
        if verify:
            require(load(record) == registration, "Tracker diagnosis registration or inputs changed")
        else:
            _save_atomic(record, registration)
        rows = {key: [_evaluate_scene(i, source, prior if key == "pilot" else None)
                      for i in range(len(binding["roster"]))] for key, (source, binding) in opened.items()}
        outcome = {"scope": registration["scope"], "registration_sha256": digest(record),
                   "raw_images_opened": False, "truth_archives_opened": False, "formal_assets_accessed": False,
                   "association_solver_runs": 0, "summaries": {key: _summary(group) for key, group in rows.items()},
                   "cases": rows}
        path = OUT / "analysis.json"
        if verify:
            require(load(path) == outcome, "Tracker/admission diagnosis differs on replay")
            _save_atomic(OUT / "verification.json", {"registration_sha256": digest(record),
                         "analysis_sha256": digest(path), "replayed_families": sum(map(len, rows.values())),
                         "full_baseline_tracker_and_admission_replayed": True})
        else:
            _save_atomic(path, outcome)
        for key, summary in outcome["summaries"].items():
            print(f"TRACKER {key} adapter={summary['adapter_admitted']} usable={summary['usable_full_handoff']}", flush=True)
        print(f"CU_TRACKER_ADMISSION_{'VERIFIED' if verify else 'COMPLETE'} sha256={digest(path)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "verify"))
    with threadpool_limits(limits=1):
        audit(parser.parse_args().mode == "verify")
