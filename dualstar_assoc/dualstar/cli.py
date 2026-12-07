"""Command line entry points for the from-scratch project."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

from dualstar.config import load_config
from dualstar.io.v3_reader import read_public_meta, read_scene
from dualstar.utils import local_time, prepare_output, read_tasks, sha256_file, write_json, source_manifest, canonical_hash


def _project_root() -> Path:
    return Path.cwd().resolve()


def cmd_preflight(args: argparse.Namespace) -> int:
    root = _project_root()
    config = load_config(Path(args.config), project_root=root)
    output = prepare_output(Path(args.output))
    meta_path = config.input.public_root / config.input.solver_subdir / "_meta.json"
    meta = read_public_meta(meta_path)
    report = {
        "status": "passed",
        "command": "preflight",
        "time": local_time(),
        "python": sys.version,
        "platform": platform.platform(),
        "config_hash": config.config_hash,
        "input_hash": sha256_file(meta_path),
        "meta": meta,
        "task_count": len(read_tasks(config.input.tasks_csv)) if config.input.tasks_csv.exists() else None,
    }
    write_json(output / "preflight.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def cmd_audit_data(args: argparse.Namespace) -> int:
    from dualstar.evaluation.manifests import build_manifests
    from dualstar.io.public_audit import audit_public
    root = _project_root()
    output = prepare_output(Path(args.output))
    started = time.monotonic()
    print("Building evaluator manifests and public task lists", flush=True)
    result = build_manifests(root, output)
    with (root / "dataset_v3/configs/file_hashes.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    failed = []
    with (output / "file_hash_audit.jsonl").open("w", encoding="utf-8") as ledger:
        for index, row in enumerate(rows, 1):
            path = root / "dataset_v3" / row["path"]
            passed = path.is_file() and path.stat().st_size == int(row["bytes"]) and sha256_file(path) == row["sha256"]
            item = {"opaque_id": row["opaque_id"], "kind": row["kind"], "passed": passed}
            ledger.write(json.dumps(item, allow_nan=False) + "\n")
            if not passed:
                failed.append(item)
            if index % 5000 == 0 or index == len(rows):
                print(f"hash audit {index}/{len(rows)} failures={len(failed)}", flush=True)
    public = audit_public(root / "data/v3_public", output, expected_ids=read_tasks(output / "tasks/all_opaque.csv"))
    files = source_manifest()
    report = {
        "status": "passed" if not failed and public["status"] == "passed" else "failed",
        "recorded_at": local_time(), "seed": args.seed,
        "source_hashes": files, "source_hash": canonical_hash(files),
        "manifest_build": result,
        "files_checked": len(rows), "file_hash_failures": failed,
        "public_audit": public, "elapsed_s": time.monotonic() - started,
        "data_isolation": "separate public/evaluator directory views; same-account protocol isolation only",
        "fresh_test_verified": False,
    }
    write_json(output / "data_audit.json", report)
    print(json.dumps({key: report[key] for key in ("status", "files_checked", "elapsed_s")}, ensure_ascii=False, indent=2), flush=True)
    return 0 if report["status"] == "passed" else 2


def cmd_reader_smoke(args: argparse.Namespace) -> int:
    batch = read_scene(Path(args.scene))
    report = {
        "scene_id": batch.scene_id,
        "input_hash": batch.input_hash,
        "K": batch.k,
        "N_A": batch.n_a,
        "N_B": batch.n_b,
        "core_reasons": batch.core_reasons(),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def cmd_run_g0(args: argparse.Namespace) -> int:
    from dualstar.runner import run_g0_batch
    root = _project_root()
    config = load_config(Path(args.config), project_root=root)
    if not config.method.startswith("g0-"):
        raise ValueError("run-g0 requires a G0 method ID")
    summary = run_g0_batch(config, Path(args.output), resume=args.resume)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["status"] == "completed" else 2


def cmd_run_epoch_vote(args: argparse.Namespace) -> int:
    from dualstar.runner import run_g0_batch
    root = _project_root()
    config = load_config(Path(args.config), project_root=root)
    if config.method != "epoch-vote-v1":
        raise ValueError("run-epoch-vote requires method: epoch-vote-v1")
    summary = run_g0_batch(config, Path(args.output), resume=args.resume)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["status"] == "completed" else 2


def cmd_score(args: argparse.Namespace) -> int:
    from dualstar.evaluation.metrics import score_prediction_file
    result = score_prediction_file(
        Path(args.predictions), Path(args.public_root), Path(args.truth_root), Path(args.output),
        expected_ids=read_tasks(Path(args.tasks)),
    )
    print(json.dumps({"prediction_sha256": result["prediction_sha256"], **result["summary"]}, ensure_ascii=False, indent=2))
    return 0


def cmd_make_example(args: argparse.Namespace) -> int:
    from dualstar.examples import create_artificial_example
    print(json.dumps(create_artificial_example(Path(args.output)), ensure_ascii=False, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="dualstar")
    sub = parser.add_subparsers(dest="command", required=True)
    preflight = sub.add_parser("preflight")
    preflight.add_argument("--config", required=True)
    preflight.add_argument("--output", required=True)
    preflight.set_defaults(func=cmd_preflight)
    audit = sub.add_parser("audit-data")
    audit.add_argument("--output", required=True)
    audit.add_argument("--seed", type=int, default=20261117)
    audit.set_defaults(func=cmd_audit_data)
    smoke = sub.add_parser("reader-smoke")
    smoke.add_argument("scene")
    smoke.set_defaults(func=cmd_reader_smoke)
    run_g0 = sub.add_parser("run-g0")
    run_g0.add_argument("--config", required=True)
    run_g0.add_argument("--output", required=True)
    run_g0.add_argument("--resume", action="store_true")
    run_g0.set_defaults(func=cmd_run_g0)
    epoch_vote = sub.add_parser("run-epoch-vote")
    epoch_vote.add_argument("--config", required=True)
    epoch_vote.add_argument("--output", required=True)
    epoch_vote.add_argument("--resume", action="store_true")
    epoch_vote.set_defaults(func=cmd_run_epoch_vote)
    score = sub.add_parser("score")
    score.add_argument("--predictions", required=True)
    score.add_argument("--tasks", required=True)
    score.add_argument("--public-root", required=True)
    score.add_argument("--truth-root", required=True)
    score.add_argument("--output", required=True)
    score.set_defaults(func=cmd_score)
    example = sub.add_parser("make-example")
    example.add_argument("--output", required=True)
    example.set_defaults(func=cmd_make_example)
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"dualstar {args.command} failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
