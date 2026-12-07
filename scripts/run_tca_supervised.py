#!/usr/bin/env python3
"""Candidate-only TCA with a shared search/replay deadline and isolated workers."""

from __future__ import annotations

import time
CLI_STARTED = time.monotonic()

import argparse
from fractions import Fraction
import importlib.metadata
import json
import math
from pathlib import Path
import shutil
import sys

from dualstar.evaluation.exact_coverage_replay import (
    DyadicPublicScene, canonical_hash, read_json, replay_leaf_bound, sha256_file,
    verify_route_checkpoint,
)
from dualstar.evaluation.process_supervisor import supervise
from dualstar.utils import local_time, prepare_output, write_json


ROOT = Path(__file__).resolve().parents[1]
FLAGS = dict(interval_certified=False, coverage_closed=False, confirmed_match=False, pruning=False)
METHOD = "tca-supervised-candidate-v2"
TERMINAL_SCHEMA = "tca-supervised-terminal-v2"
RECEIPT_SCHEMA = "tca-supervised-receipt-v2"
FAILURE_REASONS = {"TIMEOUT", "MEMORY_LIMIT", "PIPELINE_ERROR", "worker_error",
                   "WORKER_OUTPUT_INELIGIBLE", "NO_FEASIBLE_CANDIDATE", "POSITIVE_DEPTH_NOT_PROVED"}
TIMING_SCOPE = (
    "API entry or CLI module entry before heavy imports through completed terminal publication; "
    "own receipt publication excluded"
)


def _sources():
    files = {str(path.relative_to(ROOT)): sha256_file(path)
             for path in sorted((ROOT / "dualstar_assoc/dualstar").rglob("*.py"))}
    files["scripts/run_tca_supervised.py"] = sha256_file(Path(__file__))
    return files


def _solver_source_hash(sources):
    prefix = "dualstar_assoc/dualstar/"
    return canonical_hash({name.removeprefix(prefix): digest for name, digest in sources.items()
                           if name.startswith(prefix) and "/evaluation/" not in name})


def _tests():
    return {str(path.relative_to(ROOT)): sha256_file(path)
            for path in sorted((ROOT / "dualstar_assoc/tests").glob("test_*.py"))}


def _artifacts(directory):
    checkpoint = read_json(directory / "checkpoint.json")
    paths = ["checkpoint.json", "summary.json", "cells.jsonl", "candidates.json"]
    paths += [row["file"] for row in checkpoint["state"]["archives"]]
    if any(Path(name).is_absolute() or ".." in Path(name).parts for name in paths):
        raise ValueError("Unsafe checkpoint artifact path")
    return {name: sha256_file(directory / name) for name in paths}


def _check_isolation(directory, input_sha, isolated):
    record = read_json(directory / "isolation.json")
    if (record.get("isolated") is not isolated
            or type(record.get("original_project_visible")) is not bool
            or (isolated and record["original_project_visible"])
            or record.get("public_input_sha256") != input_sha
            or any(record.get(key) is not False for key in FLAGS)):
        raise ValueError("Worker isolation receipt disagrees with the run")


def _search_limit_reason(summary, max_rss_mib):
    stop = summary["stop_reason"]
    rss = summary["peak_rss_mib"]
    if type(rss) not in (int, float) or not math.isfinite(rss) or rss < 0:
        raise ValueError("Invalid numeric search RSS report")
    if stop == "memory_limit" or rss > max_rss_mib:
        return "MEMORY_LIMIT"
    if stop == "time_limit":
        return "TIMEOUT"
    if stop not in ("node_limit", "frontier_exhausted_unresolved"):
        raise ValueError("Unexpected numeric search stop reason")
    return None


def _verified_output(output, input_sha, search_artifacts, summary, isolated):
    directory = output / "verification"
    _check_isolation(directory, input_sha, isolated)
    record = read_json(directory / "verification.json")
    quality = read_json(directory / "quality.json")
    candidate = quality["candidate_replay"]
    positive = record.get("positive_depth_proved")
    if (record.get("status") != "passed"
            or record.get("input_sha256") != input_sha
            or record.get("search_artifact_sha256") != search_artifacts
            or _artifacts(output / "search") != search_artifacts
            or record.get("quality_sha256") != sha256_file(directory / "quality.json")
            or record.get("frontier_ledger_sha256") != sha256_file(directory / "frontier.jsonl")
            or quality.get("input_sha256") != input_sha or candidate.get("input_sha256") != input_sha
            or quality.get("mapping_ids") != summary["predicted_mapping"]
            or quality.get("mapping_ids") != candidate.get("mapping_ids")
            or candidate.get("mapping_columns") != summary["incumbent"]["mapping_columns"]
            or type(positive) is not bool or candidate.get("positive_depth_proved") is not positive
            or (positive and (candidate.get("status") != "passed"
                              or candidate.get("feasible_upper_bound_proved") is not True))
            or record.get("quality_gate_status") != "QUALITY_THRESHOLDS_UNFROZEN"
            or quality["quality_policy"]["status"] != record["quality_gate_status"]
            or quality["quality_policy"]["passed"] is not False
            or any(item.get(key) is not False for item in (record, quality, candidate) for key in FLAGS)):
        raise ValueError("Independent verifier output binding failed")
    return record


def _output_hashes(output):
    files = {}
    for path in sorted(output.rglob("*")):
        if path.is_symlink():
            raise ValueError("Run artifacts must not contain symbolic links")
        relative = str(path.relative_to(output))
        if path.is_file() and relative not in {"terminal.json", "receipt.json"}:
            files[relative] = sha256_file(path)
    return files


def _worker(args):
    config = read_json(args.worker_config)
    public = args.public_path
    if sha256_file(public) != config["input_sha256"]:
        raise ValueError("Public input changed before worker execution")
    if config["isolated"] and Path(config["forbidden_project_root"]).exists():
        raise ValueError("Original project directory is visible inside isolated worker")
    if args.worker_phase == "search":
        from dualstar.search.session import NumericSearchConfig, search_numeric
        search_numeric(public, args.worker_output, config=NumericSearchConfig(**config["search"]),
                       task_sha256=config["task_sha256"])
        write_json(args.worker_output / "isolation.json", {
            "original_project_visible": Path(config["forbidden_project_root"]).exists(),
            "public_input_sha256": sha256_file(public), "isolated": config["isolated"], **FLAGS})
        return

    from dualstar.evaluation.exact_candidate_replay import propose_quaternion
    from dualstar.evaluation.quality_replay import replay_quality
    artifacts = _artifacts(args.search_dir)
    if artifacts != config["search_artifact_sha256"]:
        raise ValueError("Search artifacts changed before verification")
    route = verify_route_checkpoint(args.search_dir, expected_input_sha256=config["input_sha256"],
                                    expected_source_hash=config["solver_source_hash"],
                                    expected_artifact_hashes=artifacts)
    candidate = route["incumbent_candidate"]
    pose = candidate["pose"]
    quality = replay_quality(public, candidate["mapping_ids"], propose_quaternion(pose["R"]), pose["t"],
                             v_floor=config["search"]["v_floor"],
                             expected_input_sha256=config["input_sha256"])
    if (quality["candidate_replay"]["mapping_columns"] != list(route["incumbent_mapping"])
            or quality["mapping_ids"] != route["summary"]["predicted_mapping"]):
        raise ValueError("Replayed explicit IDs do not match the frozen incumbent")
    args.worker_output.mkdir(parents=True, exist_ok=True)
    write_json(args.worker_output / "quality.json", quality)
    scene = DyadicPublicScene(public, expected_input_sha256=config["input_sha256"])
    leaves = route["current_tree"]["coverage_frontier_ids"]
    nodes = route["checkpoint"]["state"]["nodes"]
    lower = None
    methods = {}
    with (args.worker_output / "frontier.jsonl").open("w", encoding="utf-8") as handle:
        for cell_id in leaves:
            value = replay_leaf_bound(scene, public, nodes[cell_id], route["incumbent_mapping"],
                                      scale_bits=config["search"]["scale_bits"],
                                      v_floor=config["search"]["v_floor"], sqrt_bits=192,
                                      expected_input_sha256=config["input_sha256"])
            handle.write(json.dumps(value, allow_nan=False, sort_keys=True) + "\n")
            integer = value["competition_lower_integer"]
            lower = integer if lower is None else min(lower, integer)
            methods[value["method"]] = methods.get(value["method"], 0) + 1
    if _artifacts(args.search_dir) != artifacts or sha256_file(public) != config["input_sha256"]:
        raise ValueError("Frozen worker inputs changed during replay")
    upper = quality["candidate_replay"]["J_interval"]["upper"]
    gap = Fraction(lower, 1 << config["search"]["scale_bits"]) - Fraction(int(upper["numerator"]), int(upper["denominator"]))
    write_json(args.worker_output / "verification.json", {
        "status": "passed", "input_sha256": config["input_sha256"],
        "search_artifact_sha256": artifacts, "all_epoch_tree_count": route["all_epoch_tree_count"],
        "all_epoch_node_count": route["all_epoch_node_count"], "current_frontier_count": len(leaves),
        "minimum_competition_lower_integer": lower, "scale_bits": config["search"]["scale_bits"],
        "competition_gap_lower_exact": {"numerator": str(gap.numerator), "denominator": str(gap.denominator)},
        "methods": methods, "positive_depth_proved": quality["candidate_replay"]["positive_depth_proved"],
        "quality_gate_status": quality["quality_policy"]["status"],
        "quality_sha256": sha256_file(args.worker_output / "quality.json"),
        "frontier_ledger_sha256": sha256_file(args.worker_output / "frontier.jsonl"), **FLAGS,
    })
    write_json(args.worker_output / "isolation.json", {
        "original_project_visible": Path(config["forbidden_project_root"]).exists(),
        "public_input_sha256": sha256_file(public), "isolated": config["isolated"], **FLAGS})


def _command(phase, public, directory, config_path, *, isolated):
    python = sys.executable
    if not isolated:
        return [python, str(Path(__file__).resolve()), "--worker-phase", phase,
                "--public-path", str(public), "--worker-config", str(config_path),
                "--worker-output", str(directory / ("search" if phase == "search" else "verification")),
                "--search-dir", str(directory / "search")]
    bwrap = shutil.which("bwrap")
    if not bwrap:
        raise RuntimeError("bwrap unavailable; OS isolation was required")
    target = directory / ("search" if phase == "search" else "verification")
    target.mkdir(exist_ok=True)
    argv = [bwrap, "--die-with-parent", "--unshare-all", "--clearenv",
            "--ro-bind", "/usr", "/usr", "--ro-bind", "/lib", "/lib",
            "--ro-bind", "/lib64", "/lib64", "--ro-bind", sys.prefix, sys.prefix,
            "--ro-bind", str(ROOT / "dualstar_assoc/dualstar"), "/app/dualstar_assoc/dualstar",
            "--ro-bind", str(Path(__file__).resolve()), "/app/scripts/run_tca_supervised.py",
            "--ro-bind", str(public), f"/input/{public.name}",
            "--ro-bind", str(config_path), "/config.json", "--bind", str(target), "/output",
            "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--chdir", "/app"]
    if phase == "verify":
        argv += ["--ro-bind", str(directory / "search"), "/search"]
    for key, value in {"PYTHONPATH": "/app/dualstar_assoc", "PYTHONDONTWRITEBYTECODE": "1",
                       "PATH": f"{sys.prefix}/bin:/usr/bin", "OMP_NUM_THREADS": "1",
                       "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                       "NUMEXPR_NUM_THREADS": "1"}.items():
        argv += ["--setenv", key, value]
    return argv + [python, "/app/scripts/run_tca_supervised.py", "--worker-phase", phase,
                   "--public-path", f"/input/{public.name}", "--worker-config", "/config.json",
                   "--worker-output", "/output", "--search-dir", "/search"]


def _validate_settings(wall_time_s, verify_reserve_s, max_rss_mib, max_nodes, min_halfwidth):
    for value in (wall_time_s, verify_reserve_s, max_rss_mib):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError("Resource settings must be finite and positive")
    if verify_reserve_s >= wall_time_s or type(max_nodes) is not int or max_nodes < 24:
        raise ValueError("Invalid verification reserve or node budget")
    if int(max_rss_mib) != max_rss_mib:
        raise ValueError("max_rss_mib must be an integer MiB for the frozen TCA configuration")
    if (type(min_halfwidth) not in (int, float) or not math.isfinite(min_halfwidth)
            or not 0 < min_halfwidth <= 1):
        raise ValueError("min_halfwidth must be finite and in (0, 1]")


def _configuration(wall, reserve, rss, max_nodes, isolated, min_halfwidth):
    # Mirrors frozen NumericSearchConfig without importing the solver in the parent.
    search = {"max_seconds": wall - reserve, "max_nodes": max_nodes,
              "min_halfwidth": min_halfwidth, "max_new_mapping_refines": 64,
              "initial_mapping_limit": 8, "initial_budget_fraction": .20,
              "refine_depth_stride": 5, "zero_bound_depth_stride": 0,
              "seed": 20261118, "five_point_subsets": 1,
              "max_nfev": 200, "ftol": 1e-10, "xtol": 1e-10, "gtol": 1e-10,
              "v_floor": 1e-24, "scale_bits": 32, "normalization_tolerance": 1e-8,
              "max_rss_mib": int(rss), "checkpoint_every": 16}
    return {"method": METHOD, "wall_time_seconds": wall, "verify_reserve_seconds": reserve,
            "max_rss_mib": rss, "isolated": isolated, "search": search, "sqrt_bits": 192,
            "rank_condition_thresholds": None, "resume_adds_budget": False}


def prepare_registration(public_path: Path, output: Path, registration_path: Path, *,
                         wall_time_s=60., verify_reserve_s=40., max_rss_mib=2048.,
                         max_nodes=128, isolated=True, min_halfwidth=2.**-12,
                         declared_role="artificial_development_only") -> dict:
    """Freeze one input, source/test set and resource envelope before a run."""
    _validate_settings(wall_time_s, verify_reserve_s, max_rss_mib, max_nodes, min_halfwidth)
    if declared_role not in ("artificial_development_only", "dev"):
        raise ValueError("Only artificial or dev inputs can be registered")
    public, output = Path(public_path).resolve(), Path(output).resolve()
    registration_path = Path(registration_path).resolve()
    if not public.is_file() or output.exists() or registration_path.exists():
        raise ValueError("Expected an existing public input and new output/registration paths")
    sources = _sources()
    if isolated and not shutil.which("bwrap"):
        raise RuntimeError("bwrap unavailable; registration requires OS isolation")
    record = {"schema_version": "tca-supervised-registration-v1", "status": "registered_before_execution",
              "registered_at": local_time(), "run_id": output.name,
              "purpose": "Candidate-only development search and independent replay under fixed limits.",
              "source_files": sources, "source_hash": canonical_hash(sources),
              "solver_source_hash": _solver_source_hash(sources), "test_source_files": _tests(),
              "public_input": str(public), "public_input_sha256": sha256_file(public),
              "configuration": _configuration(wall_time_s, verify_reserve_s, max_rss_mib, max_nodes,
                                              isolated, min_halfwidth),
              "output": str(output), "planned_association_solver_runs": 1,
              "declared_role": declared_role, "dev_parent_solver_runs": int(declared_role == "dev"),
              "truth_read": False,
              "calibration_or_test_algorithm_runs": 0, **FLAGS}
    registration_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(registration_path, record)
    return record


def _receipt(terminal, terminal_sha256, elapsed):
    budget_met = elapsed <= terminal["identity"]["limits"]["wall_time_s"]
    return {"schema_version": RECEIPT_SCHEMA, "terminal_sha256": terminal_sha256,
            "elapsed_through_terminal_s": elapsed, "budget_met": budget_met,
            "state": terminal["state"] if budget_met else "undetermined",
            "reason": terminal["reason"] if budget_met else "TIMEOUT",
            "receipt_publication_included": False, "timing_scope": TIMING_SCOPE, **FLAGS}


def _resume_terminal(output, identity):
    receipt = read_json(output / "receipt.json")
    terminal = read_json(output / "terminal.json")
    elapsed = receipt["elapsed_through_terminal_s"]
    state, reason = terminal.get("state"), terminal.get("reason")
    if (terminal.get("schema_version") != TERMINAL_SCHEMA or terminal.get("identity") != identity
            or terminal.get("registration_sha256") != identity.get("registration_sha256")
            or terminal.get("confirmation_policy") != "candidate_only"
            or state not in ("candidate_match", "undetermined")
            or any(terminal.get(key) is not False or receipt.get(key) is not False for key in FLAGS)
            or type(receipt.get("budget_met")) is not bool
            or type(elapsed) not in (int, float) or not math.isfinite(elapsed)
            or type(terminal.get("elapsed_before_terminal_s")) not in (int, float)
            or not 0 <= terminal["elapsed_before_terminal_s"] <= elapsed
            or receipt != _receipt(terminal, sha256_file(output / "terminal.json"), elapsed)):
        raise ValueError("Resume rejected: identity, terminal or receipt changed")
    if _output_hashes(output) != terminal["artifacts"]:
        raise ValueError("Resume rejected: artifact changed")
    if state == "undetermined":
        if terminal.get("predicted_mapping") != [] or reason not in FAILURE_REASONS:
            raise ValueError("Resume rejected: inconsistent undetermined state")
    else:
        phases = terminal["phases"]
        if (reason != "QUALITY_THRESHOLDS_UNFROZEN" or set(phases) != {"search", "verify"}
                or any(row.get("reason") != "success" or row.get("worker_output_eligible_for_validation") is not True
                       or row.get("wall_limit_exceeded_after_terminal") is not False
                       or row["cleanup"]["complete"] is not True
                       or row["sampled_peak_rss_mib"] > identity["limits"]["max_rss_mib"]
                       for row in phases.values())):
            raise ValueError("Resume rejected: inconsistent candidate worker state")
        summary = read_json(output / "search/summary.json")
        if _search_limit_reason(summary, identity["limits"]["max_rss_mib"]):
            raise ValueError("Resume rejected: search did not stop within its limits")
        _check_isolation(output / "search", identity["input_sha256"], identity["isolated"])
        record = _verified_output(output, identity["input_sha256"], _artifacts(output / "search"),
                                  summary, identity["isolated"])
        if (record != terminal["verification"] or record["positive_depth_proved"] is not True
                or terminal["predicted_mapping"] != summary["predicted_mapping"]):
            raise ValueError("Resume rejected: candidate does not match independent verification")
    return receipt


def run_supervised(public_path: Path, output: Path, *, wall_time_s=60., verify_reserve_s=10.,
                   max_rss_mib=2048., max_nodes=4096, isolated=True, resume=False,
                   started=None, registration_path: Path | None = None, min_halfwidth=2.**-12) -> dict:
    started = time.monotonic() if started is None else started
    _validate_settings(wall_time_s, verify_reserve_s, max_rss_mib, max_nodes, min_halfwidth)
    if type(isolated) is not bool:
        raise ValueError("isolated must be a boolean")
    public, output = Path(public_path).resolve(), Path(output).resolve()
    frozen_config = _configuration(wall_time_s, verify_reserve_s, max_rss_mib, max_nodes, isolated,
                                   min_halfwidth)
    search = frozen_config["search"]
    sources = _sources()
    input_sha = sha256_file(public)
    solver_source_hash = _solver_source_hash(sources)
    identity = {"method": METHOD, "input_sha256": input_sha,
                "source_hash": canonical_hash(sources), "search": search,
                "limits": {"wall_time_s": wall_time_s, "verify_reserve_s": verify_reserve_s,
                           "max_rss_mib": max_rss_mib}, "isolated": isolated,
                "python": sys.version, "packages": {name: importlib.metadata.version(name) for name in
                  ("numpy", "scipy", "opencv-python-headless", "psutil", "threadpoolctl")}}
    registration_sha256 = None
    if registration_path is not None:
        registration_path = Path(registration_path).resolve()
        registration_sha256 = sha256_file(registration_path)
        registration = read_json(registration_path)
        if (registration.get("schema_version") != "tca-supervised-registration-v1"
                or registration.get("status") != "registered_before_execution"
                or registration.get("output") != str(output)
                or registration.get("public_input") != str(public)
                or registration.get("public_input_sha256") != input_sha
                or registration.get("configuration") != frozen_config
                or registration.get("source_files") != sources
                or registration.get("source_hash") != identity["source_hash"]
                or registration.get("solver_source_hash") != solver_source_hash
                or registration.get("test_source_files") != _tests()
                or any(registration.get(key) is not False for key in FLAGS)):
            raise ValueError("Registration differs from current inputs, source, tests or budgets")
        identity["registration_sha256"] = registration_sha256
    if resume:
        return _resume_terminal(output, identity)
    prepare_output(output)
    task_sha = canonical_hash({"opaque_id": public.stem, "input_sha256": input_sha})
    config = {"input_sha256": input_sha, "task_sha256": task_sha,
              "solver_source_hash": solver_source_hash, "search": search,
              "isolated": isolated, "forbidden_project_root": str(ROOT.resolve())}
    config_path = output / "worker_config.json"
    write_json(config_path, config)
    write_json(output / "identity.json", {"identity": identity, "source_files": sources,
                                         "recorded_at": local_time(), **FLAGS})
    deadline, search_deadline = started + wall_time_s, started + wall_time_s - verify_reserve_s
    phases, reason, verification, summary = {}, None, None, None
    try:
        for phase in ("search", "verify"):
            phase_deadline = search_deadline if phase == "search" else deadline
            remaining = phase_deadline - time.monotonic()
            if remaining <= 0:
                reason = "TIMEOUT"
                break
            argv = _command(phase, public, output, config_path, isolated=isolated)
            remaining = phase_deadline - time.monotonic()
            if remaining <= 0:
                reason = "TIMEOUT"
                break
            receipt = supervise(argv, output / f"{phase}_monitor", wall_time_s=remaining,
                                max_rss_mib=max_rss_mib, cwd=ROOT)
            phases[phase] = receipt
            if receipt["wall_limit_exceeded_after_terminal"] or time.monotonic() >= phase_deadline:
                reason = "TIMEOUT"
                break
            if not receipt["worker_output_eligible_for_validation"]:
                reason = receipt["reason"] if receipt["reason"] != "success" else "WORKER_OUTPUT_INELIGIBLE"
                break
            if phase == "search":
                summary = read_json(output / "search/summary.json")
                reason = _search_limit_reason(summary, max_rss_mib)
                if reason:
                    break
                _check_isolation(output / "search", input_sha, isolated)
                if summary["incumbent"] is None:
                    reason = "NO_FEASIBLE_CANDIDATE"
                    break
                config["search_artifact_sha256"] = _artifacts(output / "search")
                write_json(config_path, config)
            else:
                verification = _verified_output(output, input_sha, config["search_artifact_sha256"], summary, isolated)
        if (sha256_file(public) != input_sha or _sources() != sources
                or (registration_path is not None and sha256_file(registration_path) != registration_sha256)):
            raise ValueError("Public input, source or registration changed during supervised run")
    except Exception as exc:
        reason = "PIPELINE_ERROR"
        phases["error"] = {"type": type(exc).__name__, "message": str(exc)}
    if time.monotonic() >= deadline:
        reason = "TIMEOUT"
    try:
        artifacts = _output_hashes(output)
    except (OSError, ValueError) as exc:
        reason = "PIPELINE_ERROR"
        artifacts = {}
        phases["error"] = {"type": type(exc).__name__, "message": str(exc)}
    candidate_ok = reason is None and verification is not None and verification["positive_depth_proved"] is True
    terminal = {"schema_version": TERMINAL_SCHEMA, "identity": identity,
                "state": "candidate_match" if candidate_ok else "undetermined",
                "reason": reason or ("QUALITY_THRESHOLDS_UNFROZEN" if candidate_ok else "POSITIVE_DEPTH_NOT_PROVED"),
                "predicted_mapping": summary["predicted_mapping"] if candidate_ok else [],
                "verification": verification, "phases": phases, "artifacts": artifacts,
                "registration_sha256": registration_sha256,
                "sampled_peak_rss_mib": max((row.get("sampled_peak_rss_mib",0.) for row in phases.values()), default=0.),
                "elapsed_before_terminal_s": time.monotonic() - started,
                "isolation": "bwrap_readonly_code_single_input_writable_output_no_network" if isolated else "same_account_protocol_only",
                "confirmation_policy": "candidate_only", "recorded_at": local_time(), **FLAGS}
    if time.monotonic() >= deadline:
        terminal.update(state="undetermined", reason="TIMEOUT", predicted_mapping=[])
    write_json(output / "terminal.json", terminal)
    # A separate receipt observes completed terminal I/O. It governs eligibility
    # even if writing terminal.json itself crosses the budget.
    elapsed = time.monotonic() - started
    receipt = _receipt(terminal, sha256_file(output / "terminal.json"), elapsed)
    write_json(output / "receipt.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-path", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--wall-time", type=float, default=60.)
    parser.add_argument("--verify-reserve", type=float, default=10.)
    parser.add_argument("--max-rss-mib", type=float, default=2048.)
    parser.add_argument("--max-nodes", type=int, default=4096)
    parser.add_argument("--min-halfwidth", type=float, default=2.**-12)
    parser.add_argument("--declared-role", choices=("artificial_development_only", "dev"),
                        default="artificial_development_only", help="input role for registration")
    parser.add_argument("--protocol-isolation-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--registration", type=Path)
    parser.add_argument("--prepare-registration", action="store_true")
    parser.add_argument("--worker-phase", choices=("search", "verify"), help=argparse.SUPPRESS)
    parser.add_argument("--worker-config", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--worker-output", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--search-dir", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_phase:
        _worker(args)
        return
    if args.output is None:
        parser.error("--output is required")
    if args.prepare_registration:
        if args.registration is None:
            parser.error("--registration is required with --prepare-registration")
        result = prepare_registration(args.public_path, args.output, args.registration,
                                     wall_time_s=args.wall_time, verify_reserve_s=args.verify_reserve,
                                     max_rss_mib=args.max_rss_mib, max_nodes=args.max_nodes,
                                     isolated=not args.protocol_isolation_only, min_halfwidth=args.min_halfwidth,
                                     declared_role=args.declared_role)
        print(json.dumps(result, allow_nan=False), flush=True)
        return
    receipt = run_supervised(args.public_path, args.output, wall_time_s=args.wall_time,
                             verify_reserve_s=args.verify_reserve, max_rss_mib=args.max_rss_mib,
                             max_nodes=args.max_nodes, isolated=not args.protocol_isolation_only,
                             resume=args.resume, started=CLI_STARTED,
                             registration_path=args.registration, min_halfwidth=args.min_halfwidth)
    print(json.dumps(receipt, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
