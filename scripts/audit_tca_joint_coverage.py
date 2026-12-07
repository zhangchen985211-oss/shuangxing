"""Preregister and run the artificial-only, supervised TCA method comparison."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

from dualstar.evaluation.exact_coverage_replay import read_json, read_jsonl
from dualstar.evaluation.process_supervisor import supervise
from dualstar.utils import canonical_hash, local_time, sha256_file, write_json

ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "20261121_tca_joint_coverage_v1"
RUN = ROOT / "runs" / RUN_ID
REG = ROOT / "reports" / f"{RUN_ID}_registration.json"
SNAPSHOT = ROOT / "reports/reproducibility" / RUN_ID
PACKAGE = "dualstar_assoc/dualstar/"
PLAN = "docs/archive/技术实施方案_从零实现_完整版_20261117_v1.31.md"
SPEC = "docs/审查附件/TCA联合界覆盖接入验收规格_v1.0.md"
FROZEN_K2 = "runs/artificial_g0_input2/public/solver_input/artificial_permuted.jsonl"
PROVENANCE = "reports/20261118_tca_depth_v1_registration.json"
PARENT_REG = "reports/20261121_tca_joint_zero_v1_registration.json"
METHODS = ("b0_b1_v1", "joint_b1_v2")
WALL, RESERVE, RSS, NODE_LIMIT = 60., 10., 2048, 1024
PUBLISH_MARGIN = 2.
FAULT_EXIT_CODE = 86
FLAGS = dict(interval_certified=False, coverage_closed=False, confirmed_match=False, pruning=False)
GEOMETRY = ("rotation_chart", "translation_axis", "translation_sign", "lower", "upper")


def fail_unless(ok, message):
    if not ok:
        raise ValueError(message)


def source_files():
    names = [str(path.relative_to(ROOT)) for path in (ROOT / PACKAGE).rglob("*.py")]
    names.extend(str(path.relative_to(ROOT)) for path in (ROOT / "dualstar_assoc/tests").glob("*.py"))
    for pattern in ("*.py", "*.sh"):
        names.extend(str(path.relative_to(ROOT)) for path in (ROOT / "scripts").glob(pattern))
    for directory in ("docs", "configs", "env"):
        names.extend(str(path.relative_to(ROOT)) for path in (ROOT / directory).rglob("*")
                     if path.is_file() and "__pycache__" not in path.parts)
    names.append("dualstar_assoc/pyproject.toml")
    return {path: sha256_file(ROOT / path) for path in sorted(set(names))}


def check_files(hashes):
    for path, expected in hashes.items():
        fail_unless(sha256_file(ROOT / path) == expected, f"Frozen input or artifact changed: {path}")


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def generated_k3():
    """Fixed positive-depth Euclidean rays across three nonidentical epochs."""
    points = [(-1., 1., 4.), (.5, -1., 6.), (2., .5, 9.), (-.5, -1.5, 7.), (.8, 2., 5.)]
    velocities = [(.2, .1, .3), (-.2, .3, -.1), (.3, -.3, .2), (.1, .4, -.5), (-.4, -.2, .15)]
    permutation = [2, 4, 0, 3, 1]
    for epoch in range(3):
        for i, ((x, y, z), (vx, vy, vz)) in enumerate(zip(points, velocities, strict=True)):
            ax, ay, az = x + epoch*vx, y + epoch*vy, z + epoch*vz
            # Proper rotation about Z, then a positive baseline; the pose and
            # ID association are not given to either numerical arm.
            for camera, track, raw in (("A", 10+i, (ax, ay, az)),
                                       ("B", 100+permutation[i], (-ay+1.3, ax-.35, az+.6))):
                length = math.hypot(*raw)
                yield {"epoch": epoch, "camera": camera, "tracklet": track,
                       "bearing": [x/length for x in raw], "sigma_rad": .001,
                       "frame_time_s": float(epoch)}


def prepare():
    from dualstar.search.joint_session import MethodSearchConfig

    fail_unless(not any(path.exists() for path in (RUN, REG, SNAPSHOT)), "Run/snapshot already exists")
    fail_unless(sha256_file(ROOT / PLAN) == sha256_file(ROOT / "技术实施方案_从零实现_完整版_20261117.md"),
                "The frozen v1.31 plan must match the worktree at registration")
    # The prior plan binds the artificial input by its exact relative path and digest.
    provenance = read_json(ROOT / PROVENANCE)
    frozen_input = provenance["selected_inputs"]["artificial_permuted"]
    fail_unless(frozen_input["public_input"] == FROZEN_K2
                and frozen_input["input_sha256"] == sha256_file(ROOT / FROZEN_K2),
                "Historical synthetic K=2 input no longer matches its frozen registration")
    check_files(read_json(ROOT / PARENT_REG)["source_sha256"])
    RUN.mkdir()
    paths = {"artificial_permuted": RUN / "public/artificial_permuted.jsonl",
             "artificial_motion_k3": RUN / "public/artificial_motion_k3.jsonl"}
    (RUN / "public").mkdir()
    shutil.copyfile(ROOT / FROZEN_K2, paths["artificial_permuted"])
    write_jsonl(paths["artificial_motion_k3"], generated_k3())
    sources = source_files()
    for name in sources:
        target = SNAPSHOT / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    original = {key: {"path": str(val.relative_to(ROOT)), "input_sha256": sha256_file(val)}
                for key, val in paths.items()}
    inputs = {row["path"]: row["input_sha256"] for row in original.values()}
    inputs.update({p: sha256_file(ROOT / p) for p in (PARENT_REG, PROVENANCE, FROZEN_K2)})
    for name in inputs:
        target = SNAPSHOT / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    shutil.copyfile(ROOT / PLAN, SNAPSHOT / "技术实施方案_从零实现_完整版_20261117.md")
    cases = [dict(scene=scene, method=method, mode="continuous") for scene in original for method in METHODS]
    cases += [dict(scene="artificial_permuted", method=method, mode=mode, step_pause=25)
              for mode in ("truncated", "pause_resume") for method in METHODS]
    cases += [dict(scene="artificial_permuted", method="joint_b1_v2", mode="half_split"),
              dict(scene="artificial_permuted", method="joint_b1_v2", mode="verifier_timeout", step_pause=25)]
    registration = {
        "run_id": RUN_ID, "registered_at": local_time(), "source_sha256": sources,
        "input_sha256": inputs, "scenes": original, "snapshot": str(SNAPSHOT.relative_to(ROOT)),
        "cases": cases, "limits": dict(wall_seconds=WALL, verifier_reserved_seconds=RESERVE,
                                       publish_guard_seconds=PUBLISH_MARGIN, sampled_rss_mib=RSS,
                                       cumulative_created_nodes=NODE_LIMIT, sqrt_bits=192),
        "search": {m: asdict(MethodSearchConfig(bound_method=m, max_seconds=WALL-RESERVE,
                                                max_nodes=NODE_LIMIT, seed=20261118)) for m in METHODS},
        "verifier_timeout_fault_seconds": .35,
        "scope": "public synthetic only: historical K2 and independently generated K3; no identity truth scoring",
        "acceptance": ["24 roots and all final leaves, including numerical unevaluated leaves",
                       "both exact candidate uppers feasible; current plus archived structure reconciles",
                       "same config except bound method; no float pruning; no confirmation",
                       "normal partial/resumed runs replay under the same cumulative clock",
                       "half split after injected pre-split checkpoint discarded; allocation retained; verifier timeout ineligible"],
        "gate": "STOP_BEFORE_PILOT32", **FLAGS,
    }
    write_json(SNAPSHOT / "registration.json", registration)
    write_json(SNAPSHOT / "reports" / REG.name, registration)
    write_json(REG, registration)


def registered():
    registration = read_json(REG)
    fail_unless(registration["run_id"] == RUN_ID and registration["source_sha256"] == source_files()
                and sha256_file(REG) == sha256_file(SNAPSHOT / "registration.json"), "Registration or code changed")
    check_files(registration["input_sha256"])
    return registration


def solver_hash(sources):
    return canonical_hash({p.removeprefix(PACKAGE): h for p, h in sources.items()
                           if p.startswith(PACKAGE) and "/evaluation/" not in p})


def artifacts(path, omit=()):
    files = {}
    for item in sorted(path.rglob("*")):
        fail_unless(not item.is_symlink(), f"Unexpected symlink: {item}")
        relative = str(item.relative_to(path))
        if item.is_file() and relative not in omit:
            files[relative] = sha256_file(item)
    return files


def _inject_half_split(mark):
    """Terminate after inserting exactly the first child, before parent commit."""
    from dualstar.search.joint_session import _MethodSession

    original = _MethodSession.step

    class FailAfterInsert(dict):
        def __init__(self, nodes, session):
            super().__init__(nodes)
            self.session = session

        def __setitem__(self, key, value):
            # Commit all completed work, then retain the shared write-ahead
            # reservation for the split whose first child is about to appear.
            session = self.session
            session.state["nodes"] = dict(self)
            session.state["pending_operation"] = None
            session.save()
            session.reserve("node_step", session._budget_deadline)
            session.state["nodes"] = self
            super().__setitem__(key, value)
            parent = self[value["parent_id"]]
            fail_unless(parent["status"] == "active" and parent["children"] == [], "Not a partial split")
            write_json(mark, {"uncommitted_child": key, "parent_id": parent["cell_id"],
                              "in_memory_node_count": len(self), "recorded_at": local_time()})
            os._exit(FAULT_EXIT_CODE)

    def step(session, node):
        proxy = FailAfterInsert(session.state["nodes"], session)
        session.state["nodes"] = proxy
        try:
            return original(session, node)
        finally:
            if session.state["nodes"] is proxy:
                session.state["nodes"] = dict(proxy)

    _MethodSession.step = step


def worker(phase, directory, deadline):
    context = read_json(directory / "context.json")
    public = ROOT / context["public_path"]
    check_files({context["public_path"]: context["input_sha256"]})
    search_dir = directory / "search"
    if phase == "verify":
        if context["mode"] == "verifier_timeout":
            # Only this preregistered fault injects a non-cooperative verifier.
            write_json(directory / "verifier_fault.json", {"fault": "injected_non_cooperative_wait"})
            time.sleep(5.)
        from dualstar.evaluation.joint_coverage_replay import replay_method_coverage

        config = read_json(directory / "search_artifacts.json")
        result = replay_method_coverage(
            public, search_dir, expected_input_sha256=context["input_sha256"],
            expected_source_hash=context["source_hash"], expected_artifact_hashes=config,
            expected_method=context["method"], expected_task_sha256=context["task_hash"],
            expected_config=context["config"], deadline=deadline-PUBLISH_MARGIN, sqrt_bits=192,
        )
        proof = directory / "verify"
        for field, name in (("root_records", "roots.jsonl"), ("leaf_records", "leaves.jsonl")):
            write_jsonl(proof / name, result.pop(field))
        write_json(proof / "verification.json", {
            **result, "record_context": context, "search_artifact_sha256": config,
            "roots_sha256": sha256_file(proof / "roots.jsonl"), "leaves_sha256": sha256_file(proof / "leaves.jsonl"),
            **FLAGS,
        })
        return

    from dualstar.search.joint_session import MethodSearchConfig, search_method

    if phase == "fault_half_split":
        _inject_half_split(directory / "half_split_fault.json")
    step_pause = context.get("step_pause") if phase == "search" else None
    search_method(public, search_dir, config=MethodSearchConfig(**context["config"]),
                  task_sha256=context["task_hash"], resume=phase == "resume", stop_after_steps=step_pause,
                  stop_deadline=deadline-PUBLISH_MARGIN)


def _check_verified(directory, context, search_hashes, summary):
    path = directory / "verify"
    record = read_json(path / "verification.json")
    fail_unless(record["record_context"] == context and record["search_artifact_sha256"] == search_hashes
                and artifacts(directory / "search") == search_hashes, "Verification context changed")
    fail_unless(all(record[key] is False for key in FLAGS), "Verification overstates scope")
    roots, leaves = (read_jsonl(path / name) for name in ("roots.jsonl", "leaves.jsonl"))
    fail_unless(record["roots_sha256"] == sha256_file(path / "roots.jsonl")
                and record["leaves_sha256"] == sha256_file(path / "leaves.jsonl"), "Proof ledger changed")
    if not record["coverage_replay_complete"]:
        return record, roots, leaves, "REPLAY_INCOMPLETE"
    root_ids = {f"r{r}_t{a}_{s:+d}" for r in range(4) for a in range(3) for s in (-1, 1)}
    fail_unless(len(roots) == 24 and {r["cell_id"] for r in roots} == root_ids
                and len(leaves) == summary["frontier_count"]
                and sorted(r["cell_id"] for r in leaves) == summary["coverage_frontier_ids"],
                "Independent publication does not cover the full root and leaf roster")
    nodes = {r["cell_id"]: r for r in read_jsonl(directory / "search/cells.jsonl")}
    for row in [*roots, *leaves]:
        node = nodes[row["cell_id"]]
        fail_unless(row["cell_geometry_sha256"] == canonical_hash({k: node[k] for k in GEOMETRY})
                    and row["bound_method"] == context["method"]
                    and row["incumbent_version"] == summary["incumbent_version"]
                    and type(row["competition_lower_integer"]) is int and row["competition_lower_integer"] >= 0,
                    "Root/leaf proof geometry, method or version mismatch")
    lower = min(r["competition_lower_integer"] for r in leaves)
    fail_unless(record["minimum_competition_lower_integer"] == lower, "Global lower is not the leaf minimum")
    candidate = record["candidate_replay"]
    if candidate is None or candidate["feasible_upper_bound_proved"] is not True:
        return record, roots, leaves, "POSITIVE_DEPTH_NOT_PROVED"
    fail_unless(candidate["input_sha256"] == context["input_sha256"]
                and candidate["mapping_ids"] == summary["predicted_mapping"]
                and candidate["mapping_columns"] == summary["incumbent"]["mapping_columns"]
                and candidate["status"] == "passed", "Candidate upper is not bound to the final incumbent")
    upper = fraction(candidate["J_interval"]["upper"])
    fail_unless(fraction(record["competition_gap_lower_exact"]) == Fraction(lower, 1 << context["config"]["scale_bits"]) - upper,
                "Exact competition gap does not reconcile")
    return record, roots, leaves, None


def fraction(value):
    return Fraction(int(value["numerator"]), int(value["denominator"]))


def _metrics(context, summary, record, roots, leaves, directory):
    if summary is None:
        return {}
    leaf_ids = set(summary["coverage_frontier_ids"])
    nodes = read_jsonl(directory / "search/cells.jsonl")
    current_leaf = [r for r in nodes if r["cell_id"] in leaf_ids]
    rechecked_leaves = {r["cell_id"] for r in leaves if r["replay_complete"]}
    data = {"incumbent_version": summary["incumbent_version"], "total_nodes": summary["total_created_nodes"],
            "stop_reason": summary["stop_reason"], "node_steps": summary["steps_total"],
            "search_time_charged_s": summary["elapsed_seconds_cumulative"], "search_timing_s": summary["timing_seconds_cumulative"],
            "node_depth_max": max(n["depth"] for n in nodes), "frontier_count": len(current_leaf),
            "unevaluated_leaves": sum(n["bound_status"] == "not_evaluated" for n in current_leaf),
            "archived_trees": len(summary["archived_epochs"]),
            "root_replays": sum(r["replay_complete"] for r in roots), "leaf_replays": len(rechecked_leaves),
            "leaf_methods": dict(Counter(r["method"] for r in leaves)),
            "leaf_replay_seconds_by_method": {
                method: sum(row.get("replay_seconds", 0.) for row in leaves if row["method"] == method)
                for method in sorted({row["method"] for row in leaves})
            },
            "unresolved_leaf_ids": sorted(leaf_ids - rechecked_leaves),
            "minimum_competition_lower": 0., "exact_gap": None, "feasible_upper": None}
    if record and record["coverage_replay_complete"]:
        lower = record["minimum_competition_lower_integer"]
        candidate = record["candidate_replay"]
        data.update(minimum_competition_lower=float(Fraction(lower, 1 << context["config"]["scale_bits"])),
                    zero_competition_leaves=sum(r["competition_lower_integer"] == 0 for r in leaves))
        if candidate and candidate["feasible_upper_bound_proved"]:
            data.update(feasible_upper=float(fraction(candidate["J_interval"]["upper"])),
                        exact_gap=record["competition_gap_lower_exact"])
    return data


def run_case(registration, case):
    started = time.monotonic()
    search_deadline, deadline = started + WALL - RESERVE, started + WALL
    case_id = f'{case["scene"]}/{case["method"]}/{case["mode"]}'
    directory = RUN / "cases" / case_id
    directory.mkdir(parents=True)
    scene = registration["scenes"][case["scene"]]
    context = {**case, "public_path": scene["path"], "input_sha256": scene["input_sha256"],
               "config": registration["search"][case["method"]], "source_hash": solver_hash(registration["source_sha256"]),
               "task_hash": canonical_hash(scene), "registration_sha256": sha256_file(REG)}
    write_json(directory / "context.json", context)
    phases, recovery = {}, {}
    summary, record, roots, leaves = None, None, [], []
    reason = None

    def supervise_phase(phase, end):
        remaining = end - time.monotonic()
        if remaining <= 0:
            return "TIMEOUT"
        argv = [sys.executable, str(Path(__file__).resolve()), "worker", phase, str(directory), str(end)]
        result = supervise(argv, directory / (phase+"_monitor"), wall_time_s=remaining, max_rss_mib=RSS, cwd=ROOT)
        phases[phase] = result
        if result["wall_limit_exceeded_after_terminal"] or time.monotonic() >= end:
            return "TIMEOUT"
        if not result["worker_output_eligible_for_validation"]:
            return result["reason"] if result["reason"] != "success" else "WORKER_OUTPUT_INELIGIBLE"
        return None

    try:
        search_dir = directory / "search"
        if case["mode"] == "half_split":
            first = supervise_phase("fault_half_split", search_deadline)
            fail_unless(first == "worker_error" and phases["fault_half_split"]["returncode"] == FAULT_EXIT_CODE,
                        f"Unexpected half-split worker outcome: {first}")
            mark = read_json(directory / "half_split_fault.json")
            saved = read_json(search_dir / "checkpoint.json")
            journal = read_json(search_dir / "operation.json")
            payload = journal["payload"]
            fail_unless(mark["uncommitted_child"] not in saved["state"]["nodes"]
                        and payload["checkpoint_sha256"] == sha256_file(search_dir / "checkpoint.json")
                        and payload["operation"]["kind"] == "node_step", "Partial child was committed or reservation lost")
            write_json(directory / "before_recovery.json", {"checkpoint": saved, "journal": journal})
            reason = supervise_phase("resume", search_deadline)
            if reason is None:
                restored = read_json(search_dir / "checkpoint.json")
                fail_unless(restored["state"]["nodes"] == saved["state"]["nodes"]
                            and restored["state"]["total_created_nodes"] == saved["state"]["total_created_nodes"]
                            and restored["state"]["elapsed_seconds"] >= context["config"]["max_seconds"]
                            and restored["state"]["events"][-1].get("operation_kind") == "node_step"
                            and not (search_dir / "operation.json").exists(), "Interrupted split failed rollback")
                recovery = {"rolled_back_half_split": True, "uncommitted_child": mark["uncommitted_child"],
                            "old_created_nodes": saved["state"]["total_created_nodes"],
                            "new_created_nodes": restored["state"]["total_created_nodes"],
                            "reservation_s": payload["operation"]["reserved_seconds"]}
        else:
            reason = supervise_phase("search", search_deadline)
            if reason is None and case["mode"] == "pause_resume":
                before = read_json(search_dir / "checkpoint.json")
                paused = read_json(search_dir / "summary.json")
                fail_unless(paused["stop_reason"] == "step_pause", "Not the registered pause point")
                write_json(directory / "pause_summary.json", paused)
                reason = supervise_phase("resume", search_deadline)
                if reason is None:
                    after = read_json(search_dir / "checkpoint.json")
                    fail_unless(after["semantic_hash"] == before["semantic_hash"]
                                and after["state"]["elapsed_seconds"] > before["state"]["elapsed_seconds"]
                                and after["state"]["steps"] > before["state"]["steps"]
                                and after["state"]["total_created_nodes"] >= before["state"]["total_created_nodes"],
                                "Voluntary resume regenerated the budget or commit identity")
                    recovery = {"paused_steps": before["state"]["steps"], "resumed_steps": after["state"]["steps"],
                                "charged_before_s": before["state"]["elapsed_seconds"],
                                "charged_after_s": after["state"]["elapsed_seconds"]}
        if reason is None:
            summary = read_json(search_dir / "summary.json")
            state = read_json(search_dir / "checkpoint.json")["state"]
            fail_unless(state["total_created_nodes"] <= NODE_LIMIT and summary["pruned_count"] == 0,
                        "Search exceeded node budget or used numeric pruning")
            if summary["incumbent"] is None:
                reason = "NO_FEASIBLE_CANDIDATE"
            elif summary["stop_reason"] == "memory_limit":
                reason = "MEMORY_LIMIT"
        if reason is None:
            search_hashes = artifacts(search_dir)
            write_json(directory / "search_artifacts.json", search_hashes)
            verify_deadline = deadline
            if case["mode"] == "verifier_timeout":
                verify_deadline = min(deadline, time.monotonic() + registration["verifier_timeout_fault_seconds"])
            reason = supervise_phase("verify", verify_deadline)
            if reason is None:
                record, roots, leaves, reason = _check_verified(directory, context, search_hashes, summary)
        check_files({context["public_path"]: context["input_sha256"]})
        fail_unless(context["registration_sha256"] == sha256_file(REG), "Registration changed during run")
        metrics = _metrics(context, summary, record, roots, leaves, directory)
    except (ValueError, ArithmeticError, OSError, KeyError, TypeError) as exc:
        reason = "PIPELINE_ERROR"
        metrics = {}
        phases["error"] = {"type": type(exc).__name__, "message": str(exc)}
    output_hashes = artifacts(directory, omit=("receipt.json", "terminal.json"))
    terminal = {"case_id": case_id, "context": context, "reason": reason, "phases": phases, "recovery": recovery,
                "metrics": metrics, "status": "passed" if reason is None else "undetermined",
                "artifact_sha256": output_hashes, "confirmation_policy": "candidate_only", **FLAGS}
    write_json(directory / "terminal.json", terminal)
    elapsed = time.monotonic() - started
    clipped = elapsed >= WALL
    if clipped:
        metrics = {**metrics, "minimum_competition_lower": 0., "exact_gap": None, "feasible_upper": None}
    receipt = {"case_id": case_id, "status": "undetermined" if clipped else terminal["status"],
               "reason": "TIMEOUT" if clipped else reason, "budget_met_through_terminal": not clipped,
               "elapsed_s": elapsed, "max_sampled_rss_mib": max((r.get("sampled_peak_rss_mib", 0.) for r in phases.values())),
               "verification_worker_wall_s": phases.get("verify", {}).get("elapsed_s"),
               "terminal_sha256": sha256_file(directory / "terminal.json"), "metrics": metrics, **FLAGS}
    write_json(directory / "receipt.json", receipt)
    print(case_id, receipt["status"], receipt["reason"], f'{elapsed:.3f}s', flush=True)
    return receipt


def logical_search_digest(case_id):
    search_dir = RUN / "cases" / case_id / "search"
    checkpoint = read_json(search_dir / "checkpoint.json")["state"]
    for node in checkpoint["nodes"].values():
        for key in tuple(node):
            if key.endswith("_seconds"):
                node.pop(key)
    candidate_keys = ("attempt_id", "mapping_columns", "mapping_ids", "status", "upper_J", "J", "pose",
                      "source_cell_id", "source_incumbent_version")
    return canonical_hash({
        "nodes": checkpoint["nodes"], "incumbent": checkpoint["incumbent"],
        "candidates": [{k: r.get(k) for k in candidate_keys} for r in checkpoint["candidates"]],
        "steps": checkpoint["steps"], "total_created_nodes": checkpoint["total_created_nodes"],
    })


def run():
    reg = registered()
    fail_unless(not (RUN / "cases").exists(), "Frozen run outputs already exist")
    receipts = [run_case(reg, case) for case in reg["cases"]]
    registered()
    by_id = {r["case_id"]: r for r in receipts}
    pass_checks = {}
    for method in METHODS:
        prefix = f"artificial_permuted/{method}/"
        full, resumed = prefix+"continuous", prefix+"pause_resume"
        pass_checks[f"{method}:same_final_state_after_resume"] = (
            by_id[full]["status"] == by_id[resumed]["status"] == "passed"
            and logical_search_digest(full) == logical_search_digest(resumed)
        )
        truncated = by_id[prefix+"truncated"]
        pass_checks[f"{method}:truncated_unevaluated_leaves_replayed"] = (
            truncated["status"] == "passed" and truncated["metrics"]["unevaluated_leaves"] > 0
            and truncated["metrics"]["leaf_replays"] == truncated["metrics"]["frontier_count"]
        )
    expected_timeout = "artificial_permuted/joint_b1_v2/verifier_timeout"
    timeout = by_id[expected_timeout]
    timeout_terminal = read_json(RUN / "cases" / expected_timeout / "terminal.json")
    pass_checks["verifier_timeout_is_ineligible"] = bool(
        timeout["reason"] == "TIMEOUT" and timeout["status"] == "undetermined"
        and timeout["metrics"].get("exact_gap") is None and timeout["metrics"].get("unresolved_leaf_ids")
        and timeout_terminal["phases"].get("verify", {}).get("worker_output_eligible_for_validation") is False
        and (RUN / "cases" / expected_timeout / "verifier_fault.json").is_file()
    )
    pass_checks["all_other_modes_passed_under_budget"] = all(
        row["status"] == "passed" and row["budget_met_through_terminal"] and row["max_sampled_rss_mib"] <= RSS
        for row in receipts if row["case_id"] != expected_timeout
    )
    write_json(RUN / "audit.json", {"run_id": RUN_ID, "checks": pass_checks,
                                    "status": "PASS" if all(pass_checks.values()) else "HOLD",
                                    "cases": receipts, "gate": "STOP_BEFORE_PILOT32", **FLAGS})


def verify_receipts():
    reg = registered()
    audit = read_json(RUN / "audit.json")
    fail_unless(len(audit["cases"]) == len(reg["cases"]), "Unexpected case count")
    for row, case in zip(audit["cases"], reg["cases"], strict=True):
        case_id = f'{case["scene"]}/{case["method"]}/{case["mode"]}'
        fail_unless(row["case_id"] == case_id, "Case update/reordering")
        path = RUN / "cases" / case_id
        terminal = read_json(path / "terminal.json")
        fail_unless(row == read_json(path / "receipt.json")
                    and row["terminal_sha256"] == sha256_file(path / "terminal.json")
                    and terminal["artifact_sha256"] == artifacts(path, omit=("receipt.json", "terminal.json")),
                    f"Receipt or ledger changed: {case_id}")
    write_json(RUN / "receipt_verification.json", {"status": "PASS", "case_count": len(reg["cases"]),
                                                 "audit_sha256": sha256_file(RUN / "audit.json")})


def regression():
    registered()
    with tempfile.TemporaryDirectory(prefix="tca-joint-coverage-regression-") as name:
        isolated = Path(name)
        for directory in ("dualstar_assoc", "scripts", "docs", "configs", "env"):
            shutil.copytree(ROOT / directory, isolated / directory,
                            ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", "*.egg-info"))
        start = time.monotonic()
        env = {**os.environ, "PYTHONPATH": f"{isolated}/dualstar_assoc:{isolated}/scripts"}
        subprocess.run([sys.executable, "-m", "pytest", "-q", "-o", "addopts=", "-p", "no:cacheprovider",
                        "--junitxml", "regression.xml", "dualstar_assoc/tests"], cwd=isolated, env=env, check=True)
        suites = ET.parse(isolated / "regression.xml").getroot()
        write_json(RUN / "regression.json", {"status": "PASS", "tests": sum(int(s.get("tests", 0)) for s in suites),
                                             "errors": 0, "failures": 0, "seconds": time.monotonic()-start,
                                             "source_config_only": True, "python": sys.executable})
    registered()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "verify_receipts", "regression", "worker"))
    parser.add_argument("worker_phase", nargs="?", choices=("search", "fault_half_split", "resume", "verify"))
    parser.add_argument("worker_directory", nargs="?", type=Path)
    parser.add_argument("worker_deadline", nargs="?", type=float)
    args = parser.parse_args()
    if args.command == "worker":
        worker(args.worker_phase, args.worker_directory, args.worker_deadline)
    else:
        globals()[args.command]()


if __name__ == "__main__":
    main()
