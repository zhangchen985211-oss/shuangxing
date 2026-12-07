#!/usr/bin/env python3
"""Evaluator-only dev diagnostic of frozen G0 candidate truncation.

Reads identity labels only from an already-scored prediction, checks that all
scenes are dev, and never writes candidates or seeds back to the solver.
The ranking calculation below is independent of G0's implementation.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from dualstar.io.v3_reader import read_scene
from dualstar.utils import local_time, prepare_output, read_json, sha256_file, write_json


def independent_ranking(batch, mapping, v_floor):
    a = batch.bearing_a.reshape(-1, 3)
    b = batch.bearing_b[:, mapping, :].reshape(-1, 3)
    design = np.vstack([np.kron(x, y) for x, y in zip(a, b)])
    _, _, vh = np.linalg.svd(design, full_matrices=False)
    raw = vh[-1].reshape(3, 3, order="F")
    left, _, right = np.linalg.svd(raw)
    E = (left * np.array([1., 1., 0.])) @ right
    ea, etb = a @ E.T, b @ E
    residual = np.sum(b * ea, axis=1)
    ga = etb - np.sum(a * etb, axis=1, keepdims=True) * a
    gb = ea - np.sum(b * ea, axis=1, keepdims=True) * b
    variance = batch.sigma_a_rad.reshape(-1)**2 * np.sum(ga*ga, axis=1)
    variance += batch.sigma_b_rad[:, mapping].reshape(-1)**2 * np.sum(gb*gb, axis=1)
    return float(np.sum(residual**2 / np.maximum(variance, v_floor)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--public-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with Path(args.manifest).open(newline="", encoding="utf-8") as handle:
        manifest = {row["opaque_id"]: row for row in csv.DictReader(handle)}
    jobs = []
    for run_name in args.runs:
        run = Path(run_name)
        metadata = read_json(run / "run_meta.json")
        score = read_json(run / "eval/summary.json")
        digest = sha256_file(run / "predictions.jsonl")
        if digest != score["prediction_sha256"]:
            raise ValueError(f"Prediction changed after scoring: {run}")
        lines = (run / "eval/per_scene_scored.jsonl").read_text(encoding="utf-8").splitlines()
        for line in lines:
            scored = json.loads(line)
            scene_id = scored["scene_id"]
            if scene_id not in manifest or manifest[scene_id]["split"] != "dev":
                raise ValueError(f"This diagnostic is restricted to dev scenes: {scene_id}")
            if scored["scoring_status"] != "scored":
                raise ValueError(f"Missing valid frozen prediction for {scene_id}")
            result = read_json(run / "scenes" / f"{scene_id}.json")
            jobs.append((run, metadata, scored, result, digest))
    output = prepare_output(Path(args.output))
    ranking_cache = {}
    reports = []
    with threadpool_limits(limits=1):
        for run, metadata, scored, result, digest in jobs:
            scene_id = scored["scene_id"]
            if scene_id not in ranking_cache:
                batch = read_scene(Path(args.public_root) / "solver_input" / f"{scene_id}.jsonl")
                if batch.input_hash != scored["input_sha256"]:
                    raise ValueError(f"Public bytes changed: {scene_id}")
                n = batch.n_a
                truth = tuple(scored["true_rows_solver"])
                if sorted(truth) != list(range(n)):
                    raise ValueError("Full-bijection core dev scene required")
                v_floor = result["diagnostics"]["v_floor"]
                ranked = [(independent_ranking(batch, tuple(p), v_floor), tuple(p))
                          for p in itertools.permutations(range(n))]
                ranked.sort(key=lambda row: (row[0], row[1]))
                truth_rank = next(index for index, (_, p) in enumerate(ranked, 1) if p == truth)
                ranking_cache[scene_id] = (ranked, truth_rank, truth)
            ranked, truth_rank, truth = ranking_cache[scene_id]
            diagnostics = result["diagnostics"]
            is_exhaustive = diagnostics["mode"] == "exhaustive"
            width = len(ranked) if is_exhaustive else diagnostics["beam_width"]
            fitted = diagnostics["mapping_fit"]
            true_fit = next((r for r in fitted if tuple(r["mapping_columns"]) == truth), None)
            expected_order = [p for _, p in ranked[:len(fitted)]]
            actual_order = [tuple(r["mapping_columns"]) for r in fitted]
            if expected_order != actual_order:
                raise ValueError(f"Independent ranking order differs from frozen solver: {scene_id}")
            best_true_J = None
            if true_fit:
                best_true_J = min((a["J"] for a in true_fit["fit_attempts"]
                                   if a["feasible"] and a["J"] is not None), default=None)
            subsets = []
            if true_fit:
                n = result["N_A"]
                subsets = [{"observation_indices": item["subset"],
                            "distinct_A_tracklet_count": len({i % n for i in item["subset"]})}
                           for item in true_fit["seed"].get("virtual_cameras", [])]
            if truth_rank > width:
                attribution = "TRUE_MAPPING_EXCLUDED_BY_LINEAR_BEAM"
            elif true_fit is None:
                attribution = "TRUE_MAPPING_NOT_REACHED_BEFORE_BUDGET"
            elif best_true_J is None:
                attribution = "NO_FEASIBLE_TRUE_MAPPING_FIT"
            elif not scored["mapping_correct"]:
                attribution = "LOCAL_FIT_OR_OBJECTIVE_ORDERING_REQUIRES_REVIEW"
            else:
                attribution = "CORRECT_CANDIDATE_FOUND"
            row = {
                "run": str(run), "scene_id": scene_id, "split": "dev",
                "method": result["method"], "five_point_subsets": diagnostics["five_point_subsets_requested"],
                "prediction_sha256": digest, "source_hash": metadata["identity"]["source_hash"],
                "config_hash": result["config_hash"], "mappings_total": len(ranked),
                "beam_width_or_exhaustive_size": width, "true_mapping_linear_rank": truth_rank,
                "true_mapping_ranking_J": ranked[truth_rank-1][0],
                "cutoff_ranking_J": ranked[min(width, len(ranked))-1][0],
                "independent_ranking_agrees_with_solver_prefix": True,
                "true_mapping_fitted": true_fit is not None,
                "true_mapping_fit_completed": true_fit["completed"] if true_fit else False,
                "best_feasible_true_mapping_J": best_true_J,
                "true_mapping_seed_subsets": subsets,
                "predicted_J": result["J"], "mapping_correct": scored["mapping_correct"],
                "failure_attribution": attribution,
            }
            reports.append(row)
            print(scene_id, result["method"], "truth_rank", truth_rank, "cutoff", width, attribution, flush=True)
    write_json(output / "diagnosis.json", {
        "schema_version": "g0-dev-ranking-diagnosis-v1", "recorded_at": local_time(),
        "method": "Independent column-major SVD, essential projection and tangent-projector variance ranking; labels used only after predictions were frozen and scored.",
        "dev_only": True, "used_as_solver_input": False,
        "scope": "Failure diagnosis on explicitly selected development scenes; no accuracy estimate.",
        "manifest_sha256": sha256_file(Path(args.manifest)), "results": reports,
    })


if __name__ == "__main__":
    main()
