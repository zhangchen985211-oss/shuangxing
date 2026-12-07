"""Budgeted public-input baseline execution and hash-checked checkpoints."""

from __future__ import annotations

from collections import Counter
import importlib.metadata
import json
import multiprocessing as mp
import os
import platform
import time
import traceback
from pathlib import Path

import psutil
import yaml

from dualstar.config import RuntimeConfig
from dualstar.utils import canonical_hash, local_time, prepare_output, read_json, read_tasks, sha256_file, write_json


def _solver_sources() -> dict[str, str]:
    root = Path(__file__).resolve().parent
    return {str(p.relative_to(root)): sha256_file(p) for p in sorted(root.rglob("*.py"))
            if "evaluation" not in p.relative_to(root).parts}


def _terminal(scene_id: str, method: str, reason: str, message: str = "") -> dict:
    return {
        "scene_id": scene_id, "method": method, "state": "undetermined",
        "confirmation_policy": "candidate_only", "predicted_mapping": [],
        "objective_version": "objective_v1", "J": None, "q": None,
        "top2_gap": None, "pose": None, "discrete_exhaustive": False,
        "reason_codes": [reason], "diagnostics": {"message": message},
        "mappings_total": 0, "mappings_refined": 0,
    }


def _worker(connection, scene_path: str, scene_id: str, raw: dict, deadline: float) -> None:
    """One public scene in a disposable process; no evaluator import."""
    from dualstar.io.v3_reader import read_scene
    from dualstar.schema import InputError
    from threadpoolctl import threadpool_limits

    try:
        import cv2
        cv2.setNumThreads(1)
        with threadpool_limits(limits=1):
            batch = read_scene(Path(scene_path), scene_id=scene_id,
                               normalization_tolerance=raw["geometry"]["normalization_tolerance"])
            reasons = batch.core_reasons(
                n_supported=tuple(raw["geometry"]["n_supported"]),
                k_supported=tuple(raw["geometry"]["k_supported"]),
                time_tolerance_s=raw["geometry"]["time_tolerance_s"],
            )
            if reasons:
                result = _terminal(scene_id, raw["method"], reasons[0])
                result["reason_codes"] = reasons
            elif raw["method"] == "epoch-vote-v1":
                from dualstar.baselines.epoch_vote import solve_epoch_vote
                result = solve_epoch_vote(
                    batch, seed=raw["seed"], budget_s=max(0., deadline-time.monotonic()),
                    beam_width=raw["baseline"]["beam_width"],
                    five_point_subsets=raw["seeds"]["five_point_subsets"],
                    max_nfev=raw["refine"]["max_nfev"],
                    seed_family=raw["seeds"]["seed_family"],
                    ftol=raw["refine"]["ftol"], xtol=raw["refine"]["xtol"], gtol=raw["refine"]["gtol"],
                    v_floor=raw["objective"]["v_floor"],
                    delta_vote=raw["baseline"]["delta_vote"],
                )
            else:
                from dualstar.baselines.g0 import solve_g0
                mode = "exhaustive" if raw["method"] == "g0-exhaustive" else "beam"
                result = solve_g0(
                    batch, mode=mode,
                    seed=raw["seed"], budget_s=max(0., deadline-time.monotonic()),
                    deadline=deadline, beam_width=raw["baseline"]["beam_width"],
                    five_point_subsets=raw["seeds"]["five_point_subsets"],
                    seed_family=raw["seeds"]["seed_family"],
                    max_nfev=raw["refine"]["max_nfev"],
                    ftol=raw["refine"]["ftol"], xtol=raw["refine"]["xtol"], gtol=raw["refine"]["gtol"],
                    v_floor=raw["objective"]["v_floor"],
                )
            result["input_hash"] = batch.input_hash
            result["N_A"], result["N_B"], result["K"] = batch.n_a, batch.n_b, batch.k
        connection.send(result)
    except InputError as exc:
        connection.send(_terminal(scene_id, raw["method"], exc.reason, str(exc)))
    except BaseException as exc:
        connection.send(_terminal(scene_id, raw["method"], "WORKER_ERROR", "".join(traceback.format_exception_only(type(exc), exc)).strip()))
    finally:
        connection.close()


def _rss_bytes(process: mp.Process) -> int:
    total = psutil.Process().memory_info().rss
    try:
        child = psutil.Process(process.pid)
        total += child.memory_info().rss
        total += sum(p.memory_info().rss for p in child.children(recursive=True))
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass
    return total


def _terminate(process: mp.Process) -> None:
    if process.is_alive():
        process.terminate()
        process.join(timeout=1.)
    if process.is_alive():
        process.kill()
        process.join(timeout=1.)


def _run_one(config: RuntimeConfig, scene_id: str, path: Path) -> dict:
    scene_started = time.monotonic()
    total_deadline = scene_started + config.raw["budget"]["wall_time_s"]
    search_deadline = total_deadline - config.raw["budget"]["verify_reserve_s"]
    if not path.is_file():
        result = _terminal(scene_id, config.method, "INPUT_MISSING")
        result.update({"elapsed_s": time.monotonic()-scene_started, "peak_rss_mib": 0.})
        return result
    context = mp.get_context("spawn")
    parent, child = context.Pipe(duplex=False)
    process = context.Process(target=_worker, args=(child, str(path), scene_id, config.raw, search_deadline))
    peak = psutil.Process().memory_info().rss
    result = None
    process.start()
    child.close()
    next_heartbeat = scene_started + 30.
    try:
        while result is None:
            peak = max(peak, _rss_bytes(process))
            if peak > config.raw["budget"]["max_rss_mib"] * 1024**2:
                result = _terminal(scene_id, config.method, "MEMORY_LIMIT")
                break
            if parent.poll(0.05):
                try:
                    result = parent.recv()
                except EOFError:
                    result = _terminal(scene_id, config.method, "WORKER_ERROR", f"worker exited {process.exitcode}")
                break
            if not process.is_alive():
                result = _terminal(scene_id, config.method, "WORKER_ERROR", f"worker exited {process.exitcode}")
                break
            if time.monotonic() >= total_deadline:
                result = _terminal(scene_id, config.method, "TIMEOUT", "worker exceeded total scene budget")
                result["reason_codes"].append("HARD_TIMEOUT")
                break
            if time.monotonic() >= next_heartbeat:
                print(f"heartbeat scene={scene_id} method={config.method} elapsed={time.monotonic()-scene_started:.1f}s rss={peak/1024**2:.1f}MiB", flush=True)
                next_heartbeat += 30.
    finally:
        _terminate(process)
        process.join(timeout=1.)
        parent.close()
    result["method"] = config.method
    if result.get("state") == "candidate_match":
        from dualstar.verification import verify_candidate
        try:
            result["verification"] = verify_candidate(
                path, result, v_floor=config.objective.v_floor,
                normalization_tolerance=config.geometry.normalization_tolerance,
            )
        except (ValueError, OSError, KeyError) as exc:
            result["verification"] = {"status": "failed", "message": str(exc)}
            result["state"], result["predicted_mapping"] = "undetermined", []
            result["reason_codes"].append("NUMERICAL_REPLAY_FAILED")
    elapsed = time.monotonic() - scene_started
    if elapsed > config.raw["budget"]["wall_time_s"]:
        result["state"], result["predicted_mapping"] = "undetermined", []
        result["reason_codes"] = list(dict.fromkeys(result["reason_codes"] + ["TIMEOUT", "HARD_TIMEOUT"]))
    peak = max(peak, psutil.Process().memory_info().rss)
    result.update({"elapsed_s": elapsed, "peak_rss_mib": peak / 1024**2,
                   "budget_scope": "process startup, public read, search, candidate replay and scene checkpoint I/O"})
    return result


def _prediction(row: dict) -> dict:
    keys = ("scene_id", "method", "state", "confirmation_policy", "predicted_mapping", "objective_version",
            "J", "q", "top2_gap", "vote_gap", "reason_codes", "input_hash", "config_hash", "source_hash", "elapsed_s", "peak_rss_mib")
    return {key: row.get(key) for key in keys}


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n")
    os.replace(temporary, path)


def run_g0_batch(config: RuntimeConfig, output: Path, *, resume: bool = False) -> dict:
    """Checkpoint each scene, validate hashes on resume, freeze predictions on completion."""
    run_started = time.monotonic()
    task_ids = read_tasks(config.input.tasks_csv)
    public_dir = (config.input.public_root / config.input.solver_subdir).resolve()
    if not public_dir.is_dir():
        raise FileNotFoundError(f"Missing public solver input directory: {public_dir}")
    sources = _solver_sources()
    input_hashes = {}
    for scene_id in task_ids:
        path = public_dir / f"{scene_id}.jsonl"
        if path.resolve().parent != public_dir:
            raise ValueError(f"Public input path escapes its directory: {scene_id}")
        input_hashes[scene_id] = sha256_file(path) if path.is_file() else None
    packages = {name: importlib.metadata.version(name) for name in
                ("numpy", "scipy", "opencv-python-headless", "PyYAML", "psutil", "threadpoolctl")}
    identity = {"config_hash": config.config_hash, "task_sha256": sha256_file(config.input.tasks_csv),
                "source_hash": canonical_hash(sources), "input_hashes": input_hashes,
                "python": platform.python_version(), "packages": packages}
    output = Path(output).resolve()
    if resume:
        recorded = read_json(output / "run_meta.json")
        if recorded["identity"] != identity:
            raise ValueError("Resume rejected: config, source, tasks, inputs or environment changed")
    else:
        output = prepare_output(output)
        (output / "resolved_config.yaml").write_text(yaml.safe_dump(config.raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
        write_json(output / "run_meta.json", {
            "schema_version": "dualstar-run-v1", "identity": identity, "source_files": sources,
            "task_count": len(task_ids), "method": config.method, "recorded_at": local_time(),
            "isolation": "public-only solver API and imports; same-account directory separation",
        })
    scene_dir = output / "scenes"
    scene_dir.mkdir(exist_ok=True)
    results = []
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    for ordinal, scene_id in enumerate(task_ids, 1):
        checkpoint = scene_dir / f"{scene_id}.json"
        if resume and checkpoint.is_file():
            result = read_json(checkpoint)
            if (result.get("scene_id") != scene_id or result.get("config_hash") != identity["config_hash"]
                    or result.get("source_hash") != identity["source_hash"] or result.get("input_hash") != input_hashes[scene_id]):
                raise ValueError(f"Scene checkpoint identity mismatch: {scene_id}")
            print(f"resume {ordinal}/{len(task_ids)} {scene_id}", flush=True)
        else:
            scene_started = time.monotonic()
            result = _run_one(config, scene_id, public_dir / f"{scene_id}.jsonl")
            if result.get("input_hash") not in (None, input_hashes[scene_id]):
                raise ValueError(f"Public input changed after run freeze: {scene_id}")
            result.update({"input_hash": input_hashes[scene_id], "config_hash": config.config_hash,
                           "source_hash": identity["source_hash"], "ordinal": ordinal})
            io_started = time.monotonic()
            write_json(checkpoint, result)
            result["checkpoint_io_s"] = time.monotonic() - io_started
            result["elapsed_s"] = time.monotonic() - scene_started
            if result["elapsed_s"] > config.raw["budget"]["wall_time_s"]:
                result["state"], result["predicted_mapping"] = "undetermined", []
                result["reason_codes"] = list(dict.fromkeys(result["reason_codes"] + ["TIMEOUT", "HARD_TIMEOUT"]))
            write_json(checkpoint, result)
            print(f"scene {ordinal}/{len(task_ids)} {scene_id} state={result['state']} J={result.get('J')} elapsed={result['elapsed_s']:.3f}s reasons={','.join(result['reason_codes'])}", flush=True)
        results.append(result)
    if _solver_sources() != sources:
        raise ValueError("Solver source changed during the run; results are not frozen")
    if any((sha256_file(public_dir / f"{sid}.jsonl") if (public_dir / f"{sid}.jsonl").is_file() else None) != digest
           for sid, digest in input_hashes.items()):
        raise ValueError("Public input changed during the run; results are not frozen")
    _write_jsonl(output / "results.jsonl", results)
    _write_jsonl(output / "predictions.jsonl", [_prediction(row) for row in results])
    summary = {
        "schema_version": "dualstar-run-summary-v1", "status": "completed", "method": config.method,
        "config_hash": config.config_hash, "source_hash": identity["source_hash"],
        "task_count": len(task_ids), "result_count": len(results),
        "state_counts": dict(sorted(Counter(row["state"] for row in results).items())),
        "reason_counts": dict(sorted(Counter(reason for row in results for reason in row["reason_codes"]).items())),
        "elapsed_this_invocation_s": time.monotonic()-run_started,
        "scene_time_sum_s": sum(row["elapsed_s"] for row in results),
        "peak_rss_mib": max(row.get("peak_rss_mib", 0) for row in results),
        "discrete_exhaustive_count": sum(row["discrete_exhaustive"] for row in results),
        "prediction_sha256": sha256_file(output / "predictions.jsonl"),
        "result_sha256": sha256_file(output / "results.jsonl"),
        "confirmed_count": 0,
    }
    write_json(output / "summary.json", summary)
    return summary
