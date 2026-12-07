#!/usr/bin/env python3
"""Locked-result attribution only: middle measurement vs frozen-pose sensitivity.

No candidate generation, fit, decision substitution, threshold search or v4 input.
The clean rays and generating pose are simulator-only controls, not method inputs.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

import run_v3_rebuild_v1_heldout_dev_20261125 as dev

OUT = dev.ROOT / "reports/20261125_v3_rebuild_v1_heldout_dev_pose_noise_attribution_v2.json"


def clean_batch(batch, truth_data: dict, seed: int):
    """Reindex simulator points to the locked, anonymous camera-column order."""
    geometry = truth_data["geometry"]
    clean = {}
    for camera, field_ids, field_rays, id_set in (
        ("A", "tracklet_ids_a", "bearing_a", dev.geom.ORDERED_A),
        ("B", "tracklet_ids_b", "bearing_b", dev.geom.ORDERED_B),
    ):
        original_ids = dev.geom.rng(seed, f"permute-{camera}").permutation(id_set)
        order = np.argsort(original_ids)
        if not np.array_equal(original_ids[order], getattr(batch, field_ids)):
            raise RuntimeError("simulator camera ordering changed")
        points = np.asarray(geometry[f"X_{camera}_true"], dtype=float)
        offsets = np.asarray(geometry[f"noise_{camera}_tangent"], dtype=float)
        replay = np.asarray([[dev.geom.observed_ray(x, e) for x, e in zip(xs, es, strict=True)]
                             for xs, es in zip(points, offsets, strict=True)])
        if not np.allclose(replay[:, order], getattr(batch, field_rays), rtol=0., atol=1e-12):
            raise RuntimeError("clean diagnostic could not account for observed rays")
        clean[field_rays] = (points / np.linalg.norm(points, axis=-1, keepdims=True))[:, order]
    return replace(batch, **clean)


def pose_error(candidate_pose: dict, true_pose: dict) -> dict:
    r, t = dev.ho.unpack_pose(candidate_pose)
    r0, t0 = dev.ho.unpack_pose(true_pose)
    return {"rotation_deg": float(np.degrees(Rotation.from_matrix(r @ r0.T).magnitude())),
            "translation_direction_deg": float(np.degrees(np.arccos(np.clip(t @ t0, -1., 1.))))}


def compare(scores: list[dict], truth_slot: int) -> dict:
    result = dev.ho.winner(scores)  # Numerical tie only; never used to recommend a new rule.
    index = result["index"]
    return {"evidence": "truth_lower" if index == truth_slot else "competitor_lower" if index is not None
            else result["state"], "delta_J_other_minus_truth": scores[1-truth_slot]["J"]-scores[truth_slot]["J"],
            "J": [s["J"] for s in scores], "positive_depth": [s["positive_depth"] for s in scores],
            "parallax_sine_min": [s.get("parallax_sine_min") for s in scores]}


def audit() -> dict:
    run = dev.RUN
    reg, pred, summary = (dev.load(run / f"{key}.json") for key in ("registration", "prediction_lock", "summary"))
    files = {key: dev.geom.sha_file(run / f"{key}.json") for key in
             ("registration", "generation_lock", "endpoint_lock", "prediction_lock", "summary")}
    for source in (summary, pred):
        for key in ("registration", "generation_lock", "endpoint_lock"):
            if source[f"{key}_sha256"] != files[key]:
                raise RuntimeError(f"upstream hash not bound: {key}")
    if summary["prediction_lock_sha256"] != files["prediction_lock"]:
        raise RuntimeError("predictions not bound to terminal summary")
    dataset = run / "dataset"
    manifest_path = dataset / "manifest.json"
    manifest = dev.load(manifest_path)
    if (manifest["registration_sha256"] != files["registration"] or
            dev.load(run / "generation_lock.json")["manifest_sha256"] != dev.geom.sha_file(manifest_path)):
        raise RuntimeError("manifest not bound")
    parents = {row["parent_id"]: row for row in reg["parents"]}
    cases = [c for c in manifest["cases"] if c["K"] == 3]
    if len(cases) != summary["physical_parents"] or {c["parent_id"] for c in cases} != set(parents):
        raise RuntimeError("K=3 diagnostic roster changed")
    batches = dev.completion.read_public(dataset, cases)
    rows = {}
    for case in cases:
        parent, opaque = case["parent_id"], case["opaque_id"]
        prediction = pred["predictions"][opaque]
        score_path = run / "scores" / parent / "k3.json"
        if dev.geom.sha_file(score_path) != summary["score_sha256"][f"{parent}/k3"]:
            raise RuntimeError(f"score hash drift: {parent}")
        scored = dev.load(score_path)
        if scored["prediction_sha256"] != files["prediction_lock"]:
            raise RuntimeError(f"score prediction binding drift: {parent}")
        truth_file = dev.geom.case_path(dataset, case) / "private/truth.json"
        if dev.geom.sha_file(truth_file) != case["truth_sha256"]:
            raise RuntimeError(f"truth binding drift: {parent}")
        truth_data = dev.load(truth_file)
        truth = scored["truth"]
        if truth_data["true_mapping_columns"] != truth:
            raise RuntimeError(f"truth score mapping drift: {parent}")
        top = prediction["arms"]["endpoint"]["top"]
        mapped = [r["mapping_columns"] for r in top]
        before, after = (scored["arms"][name]["full_correct"] for name in ("endpoint", "heldout"))
        row = {"stage": scored["stage"], "endpoint_correct": before, "heldout_correct": after,
               "change": "rescue" if after and not before else "regression" if before and not after else "unchanged"}
        if len(top) == 2 and truth in mapped and prediction["middle"]["scores"] is not None:
            slot = mapped.index(truth)
            batch = batches[opaque]
            clean = clean_batch(batch, truth_data, parents[parent]["seed"])
            params = truth_data["geometry"]
            r = np.asarray(params["R_AB"])
            c = np.asarray(params["C_B"])
            true_pose = dev.ho.pack_pose(r, -(r @ c) / np.linalg.norm(c))
            same_pose = [{**r0, "pose": true_pose} for r0 in top]
            observed = prediction["middle"]["scores"]
            # Own-pose noisy evidence is exactly what the preregistered method used.
            if not all(math.isclose(a["J"], b["J"], rel_tol=1e-8, abs_tol=1e-8) and
                       a["positive_depth"] == b["positive_depth"]
                       for a, b in zip(dev.mid.scores(batch, top), observed, strict=True)):
                raise RuntimeError(f"original midpoint score did not replay: {parent}")
            full_frozen = [{"J": endpoint["J"] + middle["J"],
                            "positive_depth": middle["positive_depth"]}
                           for endpoint, middle in zip(top, observed, strict=True)]
            row.update(truth_slot=slot, endpoint_J=[r0["J"] for r0 in top],
                       true_candidate_pose_error=pose_error(top[slot]["pose"], true_pose),
                       other_candidate_pose_error=pose_error(top[1-slot]["pose"], true_pose),
                       comparisons={"own_pose_noisy": compare(observed, slot),
                                    "full_frozen_noisy": compare(full_frozen, slot),
                                    "own_pose_clean": compare(dev.mid.scores(clean, top), slot),
                                    "oracle_pose_noisy": compare(dev.mid.scores(batch, same_pose), slot),
                                    "oracle_pose_clean": compare(dev.mid.scores(clean, same_pose), slot)})
        rows[parent] = row
    return {"schema_version": "v3-heldout-dev-post-lock-diagnostic-v1", "status": "PASS_READONLY_ATTRIBUTION",
            "source_hashes": files, "script_sha256": dev.geom.sha_file(Path(__file__)),
            "scene_count_K3": len(rows), "extra_independent_samples": 0, "fit_calls": 0,
            "changes": dict(Counter(r["change"] for r in rows.values())), "rows": rows,
            "ranking_counts": {name: dict(Counter(row["comparisons"][name]["evidence"]
                                                    for row in rows.values() if name in row.get("comparisons", {})))
                               for name in ("own_pose_noisy", "full_frozen_noisy", "own_pose_clean",
                                            "oracle_pose_noisy", "oracle_pose_clean")},
            "scope": "consumed development only; oracle/clean are not algorithm outputs or evidence of a new gain"}


def main() -> None:
    if Path(sys.executable).resolve() != dev.geom.PYTHON.resolve():
        raise RuntimeError("use the shuangxing environment")
    result = audit()
    dev.geom.store(OUT, result)
    print(json.dumps({"status": result["status"], "scenes": result["scene_count_K3"],
                      "changes": result["changes"], "report": str(OUT.relative_to(dev.ROOT))}, ensure_ascii=False))


if __name__ == "__main__":
    main()
