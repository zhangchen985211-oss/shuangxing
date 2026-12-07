#!/usr/bin/env python3
"""Read-only audit of prefix widths from locked N=5 geometry development fits."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import itertools
import json
import math
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/20261125_v3_rebuild_v1_geometry_dev_v2"
OUTPUT = ROOT / "reports/20261125_v3_rebuild_v1_shortlist_width_audit.json"
PYTHON = Path("/home/ps/anaconda3/envs/shuangxing/bin/python")
WIDTHS = (4, 8, 16, 32, 64, 120)
MAPPINGS = frozenset(itertools.permutations(range(5)))
sys.path.insert(0, str(ROOT / "dualstar_assoc"))


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def canonical(value) -> bytes:
    return (json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def load(path: Path, expected: str | None = None) -> tuple[dict, str]:
    raw = path.read_bytes()
    digest = sha(raw)
    if expected is not None and digest != expected:
        raise RuntimeError(f"digest mismatch: {path}")
    return json.loads(raw), digest


def fit_rows(solver: dict) -> dict[tuple[int, ...], dict]:
    rows = solver["diagnostics"]["mapping_fit"]
    by_mapping = {tuple(row["mapping_columns"]): row for row in rows}
    if len(by_mapping) != len(rows) or not set(by_mapping) <= MAPPINGS:
        raise RuntimeError("invalid or duplicate fitted mapping")
    if any(row["completed"] is not True or row["timed_out"] is not False for row in rows):
        raise RuntimeError("incomplete mapping fit in prefix ledger")
    return by_mapping


def feasible_j(row: dict) -> float | None:
    values = [float(attempt["J"]) for attempt in row["fit_attempts"] if attempt["feasible"] is True
              and attempt["J"] is not None]
    if not all(math.isfinite(value) and value >= 0 for value in values):
        raise RuntimeError("invalid feasible score")
    return min(values, default=None)


def check_top(solver: dict, rows: list[tuple[float, tuple[int, ...]]], batch) -> None:
    top = solver["diagnostics"].get("top_candidates", [])
    if [(float(item["J"]), tuple(item["mapping_columns"])) for item in top] != rows[:2]:
        raise RuntimeError("rank-prefix feasible winners disagree with recorded top two")
    expected_ids = ([[int(a), int(batch.tracklet_ids_b[j])]
                     for a, j in zip(batch.tracklet_ids_a, rows[0][1], strict=True)] if rows else [])
    expected_j = rows[0][0] if rows else None
    if solver["predicted_mapping"] != expected_ids or solver["J"] != expected_j:
        raise RuntimeError("rank-prefix winner export differs from locked export")


def summarize(rows: list[dict], width: int) -> dict:
    selected = [row for row in rows if row["shortlist_width"] == width]
    baseline = {row["opaque_id"]: row for row in rows if row["shortlist_width"] == 4}
    group_fields = ("truth_in_shortlist", "correct_selected")
    return {
        "scenes": len(selected),
        **{field: sum(row[field] for row in selected) for field in group_fields},
        "regressions_vs_width_4": sum(baseline[row["opaque_id"]]["correct_selected"]
                                      and not row["correct_selected"] for row in selected),
        "no_feasible_candidate": sum(row["selected_mapping"] is None for row in selected),
        "false_positive_edges": sum(row["false_positive_edges"] for row in selected),
        "by_K": {
            str(k): {"scenes": len(group), **{field: sum(row[field] for row in group) for field in group_fields}}
            for k in (2, 3) if (group := [row for row in selected if row["K"] == k])
        },
    }


def audit(run: Path) -> dict:
    registration, registration_hash = load(run / "registration.json")
    manifest, manifest_hash = load(run / "dataset/manifest.json")
    generation, generation_hash = load(run / "generation_lock.json")
    summary, summary_hash = load(run / "summary.json")
    prediction_lock, lock_hash = load(run / "prediction_lock.json", summary["prediction_lock_sha256"])
    linkage = {"manifest_sha256": manifest_hash, "registration_sha256": registration_hash}
    if (summary["status"] != "PASS_GEOMETRY_DEV_COMPLETED" or generation != linkage
            or any(prediction_lock[key] != value for key, value in linkage.items())
            or summary["registration_sha256"] != registration_hash
            or manifest["registration_sha256"] != registration_hash):
        raise RuntimeError("source run is incomplete or original lock chain disagrees")
    roles = registration["solver_roles"]
    prod = roles["production"]
    full = roles["full_discrete_same_fit"]
    exclusions = {"mode", "beam_width", "budget_s"}
    if (registration["N"] != 5 or prod["mode"] != "beam" or prod["beam_width"] != 4
            or full["mode"] != "exhaustive" or full["beam_width"] != len(MAPPINGS)
            or {key: value for key, value in prod.items() if key not in exclusions}
            != {key: value for key, value in full.items() if key not in exclusions}):
        raise RuntimeError("original roles do not share the registered per-mapping fit contract")
    sources = registration["sources"]
    for path, digest in sources["dualstar"].items():
        if sha((ROOT / path).read_bytes()) != digest:
            raise RuntimeError(f"locked numerical source changed: {path}")
    for key, package in (("numpy", "numpy"), ("scipy", "scipy"), ("opencv", "opencv-python-headless")):
        if importlib.metadata.version(package) != sources[key]:
            raise RuntimeError(f"locked runtime dependency changed: {package}")

    cases = manifest["cases"]
    expected_locks = {f"{case['opaque_id']}/{role}" for case in cases for role in roles}
    expected_receipts = {f"{case['parent_id']}/k{case['K']}" for case in cases}
    if (len(cases) != 10 or len({case['opaque_id'] for case in cases}) != 10
            or len(expected_receipts) != 10 or len(expected_locks) != 30
            or set(prediction_lock["locks"]) != expected_locks
            or set(summary["receipt_sha256"]) != expected_receipts):
        raise RuntimeError("prediction lock or summary lacks the full registered role set")
    records = {}
    for case in cases:
        opaque = case["opaque_id"]
        for role in roles:
            key = f"{opaque}/{role}"
            record, _ = load(run / "anonymous" / f"{key}.json", prediction_lock["locks"][key])
            payload = record["payload"]
            if (record["registration_sha256"] != registration_hash or record["role"] != role
                    or record["opaque_id"] != opaque or record["public_sha256"] != case["public_sha256"]
                    or record["payload_sha256"] != sha(canonical(payload))
                    or payload["worker_state"] != "returned" or payload["input_sha256"] != case["input_sha256"]
                    or payload["solver"]["confirmation_policy"] != "candidate_only"):
                raise RuntimeError(f"anonymous prediction identity drift: {key}")
            records[key] = payload["solver"]

    from dualstar.baselines.g0 import _ranking_score
    from dualstar.geometry.objective import observations_for_mapping
    from dualstar.io.v3_reader import read_scene

    # Freeze every prefix calculation before looking at the original scored receipts.
    predictions = {}
    fit_reuse_checks = 0
    for case in cases:
        opaque = case["opaque_id"]
        public = run / "dataset" / case["parent_id"] / f"k{case['K']}" / "public"
        for relpath, digest in case["public_sha256"].items():
            if sha((public / relpath).read_bytes()) != digest:
                raise RuntimeError(f"public input digest mismatch: {opaque}/{relpath}")
        batch = read_scene(public / "solver_input" / f"{opaque}.jsonl", scene_id=opaque)
        if batch.input_hash != case["input_sha256"] or batch.k != case["K"] or batch.core_reasons():
            raise RuntimeError(f"public reader mismatch: {opaque}")
        production = records[f"{opaque}/production"]
        exhaustive = records[f"{opaque}/full_discrete_same_fit"]
        production_fit, full_fit = fit_rows(production), fit_rows(exhaustive)
        for solver, expected_mode, expected_fits in ((production, "beam_complete", 4),
                                                       (exhaustive, "complete", len(MAPPINGS))):
            diag = solver["diagnostics"]
            if (diag["completion_state"] != expected_mode or diag["timed_out"]
                    or diag["mappings_ranked"] != len(MAPPINGS) or diag["mappings_completed"] != expected_fits):
                raise RuntimeError(f"incomplete original fit pool: {opaque}/{expected_mode}")
        prepared = observations_for_mapping(batch, range(5))
        scores = [(_ranking_score(batch, mapping, prod["v_floor"], prepared=prepared)[0], mapping)
                  for mapping in MAPPINGS]
        if not all(math.isfinite(score) for score, _ in scores):
            raise RuntimeError(f"nonfinite original rank score: {opaque}")
        ranked = [mapping for _, mapping in sorted(scores)]
        if list(full_fit) != ranked or list(production_fit) != ranked[:4]:
            raise RuntimeError(f"recomputed order disagrees with locked full order or production prefix: {opaque}")
        if any(row != full_fit[mapping] for mapping, row in production_fit.items()):
            raise RuntimeError(f"shared mapping fit records differ: {opaque}")
        fit_reuse_checks += len(production_fit)
        best = {mapping: feasible_j(row) for mapping, row in full_fit.items()}
        winners = {}
        for width in WIDTHS:
            feasible = sorted((best[mapping], mapping) for mapping in ranked[:width] if best[mapping] is not None)
            if width == 4:
                check_top(production, feasible, batch)
            elif width == len(MAPPINGS):
                check_top(exhaustive, feasible, batch)
            winners[width] = (feasible[0][1] if feasible else None, len(feasible))
        predictions[opaque] = (ranked, winners, exhaustive["elapsed_s"])

    rows = []
    for case in cases:
        opaque = case["opaque_id"]
        key = f"{case['parent_id']}/k{case['K']}"
        receipt, _ = load(run / "receipts" / f"{key}.json", summary["receipt_sha256"][key])
        if receipt["case"] != case or receipt["anonymous_lock_sha256"] != {
            role: prediction_lock["locks"][f"{opaque}/{role}"] for role in roles
        }:
            raise RuntimeError(f"scoring receipt identity drift: {key}")
        truth = tuple(receipt["summary"]["truth_columns"])
        ranked, winners, elapsed = predictions[opaque]
        rank = ranked.index(truth) + 1
        for width, (selected, feasible_count) in winners.items():
            role = {4: "production", 120: "full_discrete_same_fit"}.get(width)
            if role and receipt["summary"]["roles"][role]["selected"] != (list(selected) if selected else None):
                raise RuntimeError(f"reconstructed winner conflicts with scored receipt: {key}/{role}")
            rows.append({
                "opaque_id": opaque, "parent_id": case["parent_id"], "K": case["K"],
                "physical_block": case["parent_signature"], "shortlist_width": width, "truth_rank": rank,
                "truth_in_shortlist": rank <= width, "truth_mapping": list(truth),
                "selected_mapping": list(selected) if selected else None, "correct_selected": selected == truth,
                "feasible_mappings_in_prefix": feasible_count,
                "false_positive_edges": (sum(a != b for a, b in zip(selected, truth, strict=True)) if selected else 0),
                "full_same_fit_solver_elapsed_s": elapsed,
            })
    by_width = {str(width): summarize(rows, width) for width in WIDTHS}
    for width, role in ((4, "production"), (120, "full_discrete_same_fit")):
        if by_width[str(width)]["correct_selected"] != summary["overall_descriptive"]["roles"][role]["full_correct"]:
            raise RuntimeError(f"width {width} scoring disagrees with frozen experiment")
    return {
        "schema_version": "v3-rebuild-shortlist-width-audit-v1",
        "status": "PASS_POSTLOCK_WIDTH_AUDIT",
        "scope": "post-lock prefix sensitivity; no new solves, generation, or private truth files opened",
        "registration_sha256": registration_hash, "manifest_sha256": manifest_hash,
        "generation_lock_sha256": generation_hash, "prediction_lock_sha256": lock_hash,
        "source_summary_sha256": summary_hash,
        "method": {"widths": list(WIDTHS), "ranking": "recomputed original G0 order; compared with all locked rows",
                   "fit_pool": "reuse full_discrete_same_fit records only; minimum feasible J then lexicographic mapping",
                   "scoring": "identity read from original hashed scoring receipts after all prefix selection"},
        "integrity": {"cases": len(cases), "physical_geometry_blocks": len({c['parent_signature'] for c in cases}),
                      "anonymous_prediction_locks_verified": len(records), "scoring_receipts_verified": len(cases),
                      "whole_rank_orders_verified": len(predictions), "shared_fit_rows_exact": fit_reuse_checks,
                      "prefix4_and_prefix120_top_two_exact": True},
        "observed_source_solver_time": {"full_discrete_same_fit_max_s": max(v[2] for v in predictions.values()),
                                        "full_discrete_same_fit_registered_s": full["budget_s"],
                                        "production_registered_s": prod["budget_s"],
                                        "new_width_timings_measured": False},
        "descriptive_by_width": by_width, "by_scene": rows,
        "caveats": ["The prefix widths are not new online runs or wall-clock measurements.",
                    "Paired conditions are not independent samples; no population inference.",
                    "N=5 geometry only. No v4 image-chain accuracy, confirmation or uniqueness claim."],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="compare with the saved audit without writing")
    args = parser.parse_args()
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise RuntimeError(f"use {PYTHON}")
    result = audit(RUN)
    raw = (json.dumps(result, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2) + "\n").encode()
    if args.verify:
        if OUTPUT.read_bytes() != raw:
            raise RuntimeError("saved derived audit differs from read-only replay")
    else:
        with tempfile.NamedTemporaryFile(dir=OUTPUT.parent, prefix=f".{OUTPUT.name}.", delete=False) as f:
            tmp = Path(f.name)
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        try:
            tmp.replace(OUTPUT)
        finally:
            tmp.unlink(missing_ok=True)
    print(f"{result['status']} {'verified' if args.verify else 'written'}: {OUTPUT} sha256={sha(raw)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
