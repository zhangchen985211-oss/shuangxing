#!/usr/bin/env python3
"""Validate frozen development runs and export per-run comparisons.

The comparison deliberately keeps adaptive parameter trials as separate rows;
it does not turn repeated dev parents into an independent accuracy estimate.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import yaml

from dualstar.utils import canonical_hash, local_time, prepare_output, read_json, read_tasks, sha256_file, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--public-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with Path(args.manifest).open(newline="", encoding="utf-8") as h:
        manifest = {r["opaque_id"]: r for r in csv.DictReader(h)}
    rows = []
    records = []
    common_geometry_sources = None
    for run_name in args.runs:
        run = Path(run_name)
        metadata = read_json(run / "run_meta.json")
        summary = read_json(run / "summary.json")
        score = read_json(run / "eval/summary.json")
        config = yaml.safe_load((run / "resolved_config.yaml").read_text(encoding="utf-8"))
        sources = metadata["source_files"]
        identity = metadata["identity"]
        if canonical_hash(sources) != identity["source_hash"] or identity["source_hash"] != summary["source_hash"]:
            raise ValueError(f"Source hash inconsistency: {run}")
        geometry_sources = {key: value for key, value in sources.items()
                            if key.startswith("geometry/") or key.startswith("baselines/")}
        if common_geometry_sources is None:
            common_geometry_sources = geometry_sources
        elif common_geometry_sources != geometry_sources:
            raise ValueError("Numerical geometry/mapping-fit code changed across these comparisons")
        if canonical_hash(config) != identity["config_hash"] or summary["config_hash"] != identity["config_hash"]:
            raise ValueError(f"Resolved config identity mismatch: {run}")
        task_path = Path(config["input"]["tasks_csv"])
        tasks = read_tasks(task_path)
        if identity["task_sha256"] != sha256_file(task_path) or score["expected_ids"] != tasks:
            raise ValueError(f"Task denominator changed: {run}")
        prediction_sha = sha256_file(run / "predictions.jsonl")
        if prediction_sha != score["prediction_sha256"] or prediction_sha != summary["prediction_sha256"]:
            raise ValueError(f"Frozen prediction/score mismatch: {run}")
        if sha256_file(run / "results.jsonl") != summary["result_sha256"]:
            raise ValueError(f"Frozen diagnostic results changed: {run}")
        scored = [read_json_line(line) for line in (run / "eval/per_scene_scored.jsonl").read_text().splitlines()]
        if len(scored) != len(tasks) or score["summary"]["S"] != len(tasks) or summary["result_count"] != len(tasks):
            raise ValueError(f"Task/result/score count mismatch: {run}")
        for item in scored:
            scene = item["scene_id"]
            if scene not in manifest or manifest[scene]["split"] != "dev":
                raise ValueError(f"Only development parents may appear in this report: {scene}")
            result = read_json(run / "scenes" / f"{scene}.json")
            public_path = Path(args.public_root) / "solver_input" / f"{scene}.jsonl"
            if sha256_file(public_path) != item["input_sha256"] or result["input_hash"] != item["input_sha256"]:
                raise ValueError(f"Public input hash mismatch: {scene}")
            if item["scoring_status"] != "scored" or result["confirmation_policy"] != "candidate_only":
                raise ValueError(f"Unexpected scored state or confirmation policy: {scene}")
            if result["state"] == "candidate_match" and result["verification"]["status"] != "passed":
                raise ValueError(f"Candidate numerical replay failed: {scene}")
            diagnostic = result["diagnostics"]
            planned = diagnostic["beam_candidates"]
            completed = diagnostic["mappings_completed"]
            if completed > planned or completed > diagnostic["mappings_started"]:
                raise ValueError(f"Mapping fit count is inconsistent: {scene}")
            row = {
                "run": str(run), "opaque_id": scene, "parent_scene_id": manifest[scene]["parent_scene_id"],
                "stratum": manifest[scene]["source_config_id"], "N": result["N_A"], "K": result["K"],
                "method": result["method"], "five_point_subsets": config["seeds"]["five_point_subsets"],
                "beam_width": config["baseline"]["beam_width"], "budget_s": config["budget"]["wall_time_s"],
                "elapsed_s": result["elapsed_s"], "peak_rss_mib": result["peak_rss_mib"],
                "mappings_ranked": diagnostic["mappings_ranked"], "planned_fits": planned,
                "mappings_started": diagnostic["mappings_started"], "completed_fits": completed,
                "numerical_schedule_completed": completed == planned,
                "completion_state": diagnostic["completion_state"], "discrete_exhaustive": result["discrete_exhaustive"],
                "state": result["state"], "J": result["J"], "q": result["q"],
                "top2_gap": result["top2_gap"], "mapping_correct": item["mapping_correct"],
                "tp": item["tp"], "fp": item["fp"], "fn": item["fn"],
                "reason_codes": "|".join(result["reason_codes"]), "confirmation_policy": result["confirmation_policy"],
                "replay_status": result.get("verification", {}).get("status", "not_applicable"),
                "config_hash": identity["config_hash"], "source_hash": identity["source_hash"],
                "prediction_sha256": prediction_sha,
            }
            rows.append(row)
        records.append({"run": str(run), "run_meta_sha256": sha256_file(run / "run_meta.json"),
                        "score_sha256": sha256_file(run / "eval/summary.json"), "prediction_sha256": prediction_sha,
                        "config_hash": identity["config_hash"], "source_hash": identity["source_hash"]})
    if len(args.runs) != len(set(args.runs)):
        raise ValueError("Duplicate run paths would count the same experiment twice")
    output = prepare_output(Path(args.output))
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as h:
        writer = csv.DictWriter(h, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    parents = sorted(set(r["parent_scene_id"] for r in rows))
    write_json(output / "validation.json", {
        "schema_version": "g0-dev-comparison-v1", "recorded_at": local_time(),
        "run_count": len(records), "comparison_rows": len(rows), "distinct_dev_parents": len(parents),
        "dev_parents": parents, "strata": sorted(set(r["stratum"] for r in rows)),
        "prediction_config_input_source_and_score_hashes_verified": True,
        "common_numerical_geometry_sources": common_geometry_sources,
        "source_versions": sorted(set(r["source_hash"] for r in rows)),
        "confirmation_policy": "candidate_only", "confirmed_count": 0,
        "confirmed_risk_W_over_A": None,
        "statistical_scope": "Adaptive developer diagnostics with repeated parents. Per-row correctness is descriptive; rows are not independent accuracy samples. Both time budgets and method IDs stay separate.",
        "records": records, "rows": rows,
    })
    print(f"Validated {len(records)} runs, {len(rows)} result rows, {len(parents)} distinct dev parents")


def read_json_line(line):
    import json
    return json.loads(line)


if __name__ == "__main__":
    main()
