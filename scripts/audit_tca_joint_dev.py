"""Preregister and run the bounded TCA joint-bound comparison on prior dev only."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from fractions import Fraction
import json
import os
from pathlib import Path
import shutil
import sys
import time

from dualstar.evaluation.exact_coverage_replay import read_json, read_jsonl
from dualstar.evaluation.process_supervisor import supervise
from dualstar.runner import _solver_sources
from dualstar.utils import canonical_hash, local_time, sha256_file, write_json

ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "20261121_tca_joint_dev_v1"
RUN = ROOT / "runs" / RUN_ID
REG = ROOT / "reports" / f"{RUN_ID}_registration.json"
SNAPSHOT = ROOT / "reports/reproducibility" / RUN_ID
PRIOR_REG = ROOT / "reports/20261118_tca_depth_v1_registration.json"
PRIOR_REPORT = ROOT / "reports/TCA深度诊断_20261118.md"
PLAN = ROOT / "docs/archive/技术实施方案_从零实现_完整版_20261117_v1.31.md"
ARTIFICIAL_AUDIT = ROOT / "runs/20261121_tca_joint_coverage_v1/audit.json"
ARTIFICIAL_REG = ROOT / "reports/20261121_tca_joint_coverage_v1_registration.json"
ARTIFICIAL_RECEIPTS = ROOT / "runs/20261121_tca_joint_coverage_v1/receipt_verification.json"
ARTIFICIAL_REGRESSION = ROOT / "runs/20261121_tca_joint_coverage_v1/regression.json"
METHODS = ("b0_b1_v1", "joint_b1_v2")
SCENES = ("061f0a8a68cf59d3", "3f07a7f2ce955a86", "6a5cd909e1b1bc3f")
WALL, VERIFY_RESERVE, RSS, NODE_LIMIT, SQRT_BITS = 60., 10., 2048, 1024, 192
PUBLISH_MARGIN = 2.
FLAGS = dict(interval_certified=False, coverage_closed=False, confirmed_match=False, pruning=False)
PACKAGE = "dualstar_assoc/dualstar/"
TESTS = ("dualstar_assoc/tests/test_tca_joint_session.py",
         "dualstar_assoc/tests/test_joint_coverage_replay.py",
         "dualstar_assoc/tests/test_tca_joint_coverage_audit.py",
         "dualstar_assoc/tests/test_tca_joint_dev_audit.py")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def exact_fraction(record):
    return Fraction(int(record["numerator"]), int(record["denominator"]))


def sources():
    solver = {PACKAGE + name: digest for name, digest in _solver_sources().items()}
    evaluator = {str(path.relative_to(ROOT)): sha256_file(path)
                 for path in sorted((ROOT / "dualstar_assoc/dualstar/evaluation").rglob("*.py"))}
    names = {**solver, **evaluator}
    for name in TESTS + ("scripts/audit_tca_joint_dev.py", "scripts/run_tca_joint_dev_screen.sh",
                         "dualstar_assoc/pyproject.toml"):
        names[name] = sha256_file(ROOT / name)
    names[str(PLAN.relative_to(ROOT))] = sha256_file(PLAN)
    names[str(PRIOR_REPORT.relative_to(ROOT))] = sha256_file(PRIOR_REPORT)
    return dict(sorted(names.items()))


def verify_sources(manifest):
    for name, expected in manifest.items():
        require(sha256_file(ROOT / name) == expected, f"Frozen source changed: {name}")


def register():
    from dualstar.search.joint_session import MethodSearchConfig

    require(not any(path.exists() for path in (RUN, REG, SNAPSHOT)), "Development registration already exists")
    prior = read_json(PRIOR_REG)
    artificial = read_json(ARTIFICIAL_AUDIT)
    require(artificial["status"] == "PASS" and all(artificial["checks"].values()),
            "Artificial coverage gate did not pass")
    artificial_receipts = read_json(ARTIFICIAL_RECEIPTS)
    require(artificial_receipts["status"] == "PASS"
            and artificial_receipts["audit_sha256"] == sha256_file(ARTIFICIAL_AUDIT),
            "Artificial receipts are not verified")
    require(read_json(ARTIFICIAL_REGRESSION)["status"] == "PASS", "Artificial regression did not pass")
    verify_sources(read_json(ARTIFICIAL_REG)["source_sha256"])
    selected, public = {}, {}
    for scene_id in SCENES:
        item = prior["selected_inputs"][scene_id]
        path = ROOT / item["public_input"]
        require(item["input_sha256"] == sha256_file(path), f"Prior registered dev input changed: {scene_id}")
        selected[scene_id] = {"path": str(Path("public") / f"{scene_id}.jsonl"),
                              "input_sha256": item["input_sha256"],
                              "prior_public_path": item["public_input"],
                              "prior_status": "previously_used_dev",
                              "selection_rule": "all three previously used dev parents in the frozen TCA depth registration"}
        public[scene_id] = path
    RUN.mkdir()
    (RUN / "public").mkdir()
    for scene_id, path in public.items():
        shutil.copyfile(path, RUN / selected[scene_id]["path"])
    config = {method: asdict(MethodSearchConfig(bound_method=method, max_seconds=WALL-VERIFY_RESERVE,
                                                max_nodes=NODE_LIMIT, seed=20261118))
              for method in METHODS}
    source_hashes = sources()
    for name in source_hashes:
        target = SNAPSHOT / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    inputs = {row["prior_public_path"]: row["input_sha256"] for row in selected.values()}
    for name, digest in ((str(PRIOR_REG.relative_to(ROOT)), sha256_file(PRIOR_REG)),
                         (str(ARTIFICIAL_REG.relative_to(ROOT)), sha256_file(ARTIFICIAL_REG)),
                         (str(ARTIFICIAL_AUDIT.relative_to(ROOT)), sha256_file(ARTIFICIAL_AUDIT)),
                         (str(ARTIFICIAL_RECEIPTS.relative_to(ROOT)), sha256_file(ARTIFICIAL_RECEIPTS)),
                         (str(ARTIFICIAL_REGRESSION.relative_to(ROOT)), sha256_file(ARTIFICIAL_REGRESSION))):
        inputs[name] = digest
        target = SNAPSHOT / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    plan = {"version": "v1.31", "path": str(PLAN.relative_to(ROOT)), "sha256": sha256_file(PLAN)}
    shutil.copyfile(PLAN, SNAPSHOT / "技术实施方案_从零实现_完整版_20261117.md")
    cases = [{"scene": scene, "method": method} for scene in SCENES for method in METHODS]
    registration = {
        "run_id": RUN_ID, "registered_at": local_time(), "plan": plan,
        "source_sha256": source_hashes, "input_sha256": inputs,
        "scenes": selected, "methods": list(METHODS), "search_config": config,
        "limits": {"wall_seconds": WALL, "verifier_reserve_seconds": VERIFY_RESERVE,
                   "publish_guard_seconds": PUBLISH_MARGIN, "max_rss_mib": RSS,
                   "cumulative_nodes_per_arm_scene": NODE_LIMIT, "sqrt_bits": SQRT_BITS,
                   "initialization_and_refinement_shared": True,
                   "same_input_and_task_identity_across_methods": True},
        "selection": {"population": "the three already-used dev parents in reports/20261118_tca_depth_v1_registration.json",
                      "selected": list(SCENES), "rule": "include the entire frozen three-parent depth-diagnostic dev subset; no outcome-based selection"},
        "cases": cases,
        "evaluation_scope": {"population": "previously_used_dev", "truth_read": False,
                             "accuracy_scored": False, "pilot32_runs": 0,
                             "confirmation_policy": "candidate_only"},
        "gate": "PILOT32_ELIGIBLE_ONLY_IF_A_REGISTERED_PARENT_HAS_BOTH_ARMS_COMPLETE_AND_JOINT_POSITIVE_GAP",
        "criterion": "same parent and arm budget; both arms independently replay 24 roots/current+archive/all final leaves and exact feasible upper; joint L_comp-U_hat > 0",
        **FLAGS,
    }
    write_json(SNAPSHOT / "registration.json", registration)
    write_json(SNAPSHOT / "reports" / REG.name, registration)
    write_json(REG, registration)


def registered():
    reg = read_json(REG)
    require(reg["run_id"] == RUN_ID and reg["source_sha256"] == sources(), "Dev registration/source changed")
    require(sha256_file(SNAPSHOT / "registration.json") == sha256_file(REG), "Snapshot registration mismatch")
    verify_sources(reg["source_sha256"])
    for name, digest in reg["input_sha256"].items():
        require(sha256_file(ROOT / name) == digest, f"Registered prior input changed: {name}")
    for name, digest in reg["source_sha256"].items():
        require(sha256_file(SNAPSHOT / name) == digest, f"Registered dev snapshot changed: {name}")
    for row in reg["scenes"].values():
        require(sha256_file(RUN / row["path"]) == row["input_sha256"], "Copied registered input changed")
    return reg


def solver_source_hash():
    return canonical_hash(_solver_sources())


def artifact_hashes(directory, *, omit=()):
    result = {}
    for path in sorted(Path(directory).rglob("*")):
        require(not path.is_symlink(), f"Symlink in artifact directory: {path}")
        if path.is_file() and str(path.relative_to(directory)) not in omit:
            result[str(path.relative_to(directory))] = sha256_file(path)
    return result


def _bwrap_command(phase, public, config_path, output, search_dir=None):
    bwrap = shutil.which("bwrap")
    require(bwrap is not None, "bubblewrap is required for the registered dev run")
    python = sys.executable
    script = SNAPSHOT / "scripts/audit_tca_joint_dev.py"
    argv = [bwrap, "--die-with-parent", "--unshare-all", "--clearenv",
            "--ro-bind", "/usr", "/usr", "--ro-bind", "/lib", "/lib",
            "--ro-bind", "/lib64", "/lib64", "--ro-bind", sys.prefix, sys.prefix,
            "--ro-bind", str(SNAPSHOT / "dualstar_assoc/dualstar"), "/app/dualstar_assoc/dualstar",
            "--ro-bind", str(script), "/app/scripts/audit_tca_joint_dev.py",
            "--ro-bind", str(public), "/input/public.jsonl",
            "--ro-bind", str(config_path), "/config.json",
            "--bind", str(output), "/output", "--proc", "/proc", "--dev", "/dev",
            "--tmpfs", "/tmp", "--chdir", "/app"]
    if search_dir is not None:
        argv += ["--ro-bind", str(search_dir), "/search"]
    for key, value in {"PYTHONPATH": "/app/dualstar_assoc", "PATH": f"{sys.prefix}/bin:/usr/bin",
                       "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1",
                       "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                       "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}.items():
        argv += ["--setenv", key, value]
    return argv + [python, "/app/scripts/audit_tca_joint_dev.py", "worker", phase,
                   "/input/public.jsonl", "/config.json", "/output"]


def worker(phase, public: Path, config_path: Path, output: Path):
    context = read_json(config_path)
    require(sha256_file(public) == context["input_sha256"], "Isolated public input changed")
    require(not Path(context["forbidden_project_root"]).exists()
            and sorted(p.name for p in public.parent.iterdir()) == [public.name],
            "Isolated worker can see the original project or additional public inputs")
    if phase == "search":
        from dualstar.search.joint_session import MethodSearchConfig, search_method

        search_method(public, output, config=MethodSearchConfig(**context["config"]),
                      task_sha256=context["task_sha256"],
                      stop_deadline=context["search_stop_deadline"])
        write_json(output / "isolation.json", {"phase": phase, "original_project_visible": False,
                                                "public_input_sha256": sha256_file(public),
                                                "single_public_input": True, "network_unshared": True})
        return
    from dualstar.evaluation.joint_coverage_replay import replay_method_coverage

    result = replay_method_coverage(
        public, output.parent / "search", expected_input_sha256=context["input_sha256"],
        expected_source_hash=context["solver_source_hash"],
        expected_artifact_hashes=context["search_artifact_sha256"],
        expected_method=context["method"], expected_task_sha256=context["task_sha256"],
        expected_config=context["config"], deadline=context["verification_deadline"]-PUBLISH_MARGIN,
        sqrt_bits=SQRT_BITS,
    )
    roots, leaves = result.pop("root_records"), result.pop("leaf_records")
    write_json(output / "verification.json", result)
    with (output / "roots.jsonl").open("x", encoding="utf-8") as handle:
        for row in roots:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False)+"\n")
    with (output / "leaves.jsonl").open("x", encoding="utf-8") as handle:
        for row in leaves:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False)+"\n")
    write_json(output / "isolation.json", {"phase": phase, "original_project_visible": False,
                                            "public_input_sha256": sha256_file(public),
                                            "single_public_input": True, "network_unshared": True})


def bound_ledgers(directory, context, summary, verification):
    method = context["method"]
    require(verification["input_sha256"] == context["input_sha256"]
            and verification["task_sha256"] == context["task_sha256"]
            and verification["bound_method"] == method
            and verification["config"] == context["config"]
            and verification["source_hash"] == context["solver_source_hash"]
            and verification["incumbent_version"] == summary["incumbent_version"]
            and artifact_hashes(directory / "search") == context["search_artifact_sha256"]
            and all(verification[key] is False for key in FLAGS), "Independent proof identity mismatch")
    for phase, output in (("search", "search"), ("verify", "verification")):
        isolation = read_json(directory / output / "isolation.json")
        require(isolation == {"phase": phase, "original_project_visible": False,
                              "public_input_sha256": context["input_sha256"], "single_public_input": True,
                              "network_unshared": True}, "Missing or invalid isolation evidence")
    roots = read_jsonl(directory / "verification/roots.jsonl")
    leaves = read_jsonl(directory / "verification/leaves.jsonl")
    root_ids = sorted(f"r{r}_t{a}_{s:+d}" for r in range(4) for a in range(3) for s in (-1, 1))
    require(sorted(row["cell_id"] for row in roots) == root_ids
            and sorted(row["cell_id"] for row in leaves) == summary["coverage_frontier_ids"],
            "Proof ledger omitted or duplicated a root or final leaf")
    nodes = {row["cell_id"]: row for row in read_jsonl(directory / "search/cells.jsonl")}
    geometry = ("rotation_chart", "translation_axis", "translation_sign", "lower", "upper")
    for row in [*roots, *leaves]:
        require(row["bound_method"] == method and row["input_sha256"] == context["input_sha256"]
                and row["incumbent_version"] == summary["incumbent_version"]
                and row["incumbent_mapping_columns"] == summary["incumbent"]["mapping_columns"]
                and row["cell_geometry_sha256"] == canonical_hash({k: nodes[row["cell_id"]][k] for k in geometry})
                and row["scale_bits"] == context["config"]["scale_bits"] and row["sqrt_bits"] == SQRT_BITS
                and type(row["competition_lower_integer"]) is int and row["competition_lower_integer"] >= 0,
                "Replay leaf identity or lower bound mismatch")
    return roots, leaves


def run_case(reg, case):
    started = time.monotonic()
    deadline, search_deadline = started+WALL, started+WALL-VERIFY_RESERVE
    scene_id, method = case["scene"], case["method"]
    directory = RUN / "cases" / scene_id / method
    (directory / "search").mkdir(parents=True)
    scene = reg["scenes"][scene_id]
    public = RUN / scene["path"]
    search_config = reg["search_config"][method]
    task = canonical_hash({"registered_scene": scene_id, "input_sha256": scene["input_sha256"],
                           "dataset": "v3_prior_dev", "run": RUN_ID})
    context = {"scene": scene_id, "method": method, "public_path": scene["path"],
               "input_sha256": scene["input_sha256"], "config": search_config,
               "task_sha256": task, "solver_source_hash": solver_source_hash(),
               "search_stop_deadline": search_deadline-PUBLISH_MARGIN,
               "verification_deadline": deadline, "registration_sha256": sha256_file(REG),
               "forbidden_project_root": str(ROOT)}
    config_path = directory / "worker_config.json"
    write_json(config_path, context)
    phases = {}
    reason = None

    def execute(phase, path, end, search_path=None):
        remaining = end-time.monotonic()
        if remaining <= 0:
            return None, "TIMEOUT"
        command = _bwrap_command(phase, public, config_path, path, search_path)
        receipt = supervise(command, directory / f"{phase}_monitor", wall_time_s=remaining,
                            max_rss_mib=RSS, cwd=ROOT)
        phases[phase] = receipt
        if receipt["wall_limit_exceeded_after_terminal"] or time.monotonic() >= end:
            return receipt, "TIMEOUT"
        if not receipt["worker_output_eligible_for_validation"]:
            return receipt, receipt["reason"] if receipt["reason"] != "success" else "WORKER_OUTPUT_INELIGIBLE"
        return receipt, None

    search_receipt, reason = execute("search", directory / "search", search_deadline)
    summary = None
    verification = None
    if reason is None:
        search_dir = directory / "search"
        summary = read_json(search_dir / "summary.json")
        checkpoint = read_json(search_dir / "checkpoint.json")
        if summary["stop_reason"] == "memory_limit":
            reason = "MEMORY_LIMIT"
        elif summary["incumbent"] is None:
            reason = "NO_FEASIBLE_CANDIDATE"
        elif checkpoint["state"]["total_created_nodes"] > NODE_LIMIT or summary["pruned_count"]:
            reason = "SEARCH_CONTRACT_VIOLATION"
    if reason is None:
        context["search_artifact_sha256"] = artifact_hashes(directory / "search")
        write_json(config_path, context)
        (directory / "verification").mkdir()
        _, reason = execute("verify", directory / "verification", deadline, directory / "search")
        if reason is None:
            verification = read_json(directory / "verification/verification.json")
            roots, leaves = bound_ledgers(directory, context, summary, verification)
            if not verification["coverage_replay_complete"]:
                reason = "REPLAY_INCOMPLETE"
            elif not verification["feasible_upper_bound_proved"]:
                reason = "POSITIVE_DEPTH_NOT_PROVED"
    require(context["registration_sha256"] == sha256_file(REG), "Registration changed during the case")
    if reason is None:
        lower = exact_fraction(verification["minimum_competition_lower_exact"])
        gap = exact_fraction(verification["competition_gap_lower_exact"])
        candidate = verification["candidate_replay"]
        upper = exact_fraction(candidate["J_interval"]["upper"])
        require(all(row["replay_complete"] for row in [*roots, *leaves])
                and lower == Fraction(min(row["competition_lower_integer"] for row in leaves),
                                      1 << search_config["scale_bits"])
                and upper >= 0 and gap == lower-upper
                and candidate["input_sha256"] == context["input_sha256"]
                and candidate["mapping_ids"] == summary["predicted_mapping"]
                and candidate["feasible_upper_bound_proved"] is True and candidate["positive_depth_proved"] is True,
                "Exact candidate upper, lower gap or root/leaf replay did not reconcile")
        metrics = {"incumbent_version": verification["incumbent_version"],
                   "all_epoch_tree_count": verification["route"]["all_epoch_tree_count"],
                   "all_epoch_node_count": verification["route"]["all_epoch_node_count"],
                   "total_created_nodes": checkpoint["state"]["total_created_nodes"],
                   "search_stop_reason": summary["stop_reason"], "search_elapsed_s": summary["elapsed_seconds_cumulative"],
                   "search_timing_seconds": summary["timing_seconds_cumulative"],
                   "max_depth": max(node["depth"] for node in checkpoint["state"]["nodes"].values()),
                   "frontier_count": len(leaves), "unresolved_leaf_count": 0,
                   "leaf_method_counts": verification["methods"],
                   "minimum_competition_lower_integer": verification["minimum_competition_lower_integer"],
                   "minimum_competition_lower_exact": verification["minimum_competition_lower_exact"],
                   "feasible_upper_exact": candidate["J_interval"]["upper"],
                   "global_gap_exact": verification["competition_gap_lower_exact"],
                   "global_gap_positive": gap > 0, "coverage_replay_seconds": verification["elapsed_seconds"],
                   "replayed_roots": verification["replayed_root_count"],
                   "replayed_leaves": verification["replayed_leaf_count"],
                   "cache_reused_leaves": sum(row["cache_reused"] for row in leaves),
                   "leaf_replay_seconds_by_method": {
                       name: sum(row["replay_seconds"] for row in leaves if row["method"] == name)
                       for name in verification["methods"]},
                   "leaf_lower_zero_count": sum(row["competition_lower_integer"] == 0 for row in leaves),
                   "mapping_columns": verification["incumbent_mapping_columns"],
                   "candidate_upper_float": float(exact_fraction(candidate["J_interval"]["upper"])),
                   "global_lower_float": float(lower)}
    else:
        metrics = {"unresolved": True, "reason": reason, "global_gap_positive": False,
                   "unresolved_leaf_count": (len(verification["unprocessed_leaf_ids"]) if verification else
                                             summary["frontier_count"] if summary else None)}
    hashes = artifact_hashes(directory)
    terminal = {"case_id": f"{scene_id}/{method}", "status": "passed" if reason is None else "undetermined",
               "reason": reason,
               "peak_rss_mib": max((phase.get("sampled_peak_rss_mib", 0.) for phase in phases.values()), default=0.),
               "search_receipt": phases.get("search"), "verification_receipt": phases.get("verify"),
               "metrics": metrics, "recorded_at": local_time(),
               "artifact_sha256": hashes, **FLAGS}
    write_json(directory / "terminal.json", terminal)
    elapsed = time.monotonic()-started
    receipt = {**terminal, "elapsed_s": elapsed, "budget_met": elapsed < WALL,
               "terminal_sha256": sha256_file(directory / "terminal.json")}
    if elapsed >= WALL:
        receipt.update(status="undetermined", reason="TIMEOUT", metrics={"unresolved": True, "global_gap_positive": False})
    write_json(directory / "receipt.json", receipt)
    print(receipt["case_id"], receipt["status"], reason, f'{receipt["elapsed_s"]:.3f}s', flush=True)
    return receipt


def run():
    reg = registered()
    require(not (RUN / "cases").exists(), "Dev cases already exist")
    results = [run_case(reg, case) for case in reg["cases"]]
    positives = eligible_parents(results)
    report = {"run_id": RUN_ID, "status": "PASS" if all(row["status"] == "passed" for row in results) else "HOLD",
              "cases": results, "pilot32_eligible": bool(positives),
              "positive_parent_ids": positives,
              "criterion": reg["criterion"], "gate": reg["gate"], "recorded_at": local_time(), **FLAGS}
    write_json(RUN / "audit.json", report)
    registered()


def eligible_parents(rows):
    by_case = {row["case_id"]: row for row in rows if row["status"] == "passed" and row["budget_met"]}
    return [scene for scene in SCENES if {f"{scene}/{method}" for method in METHODS} <= by_case.keys()
            and by_case[f"{scene}/joint_b1_v2"]["metrics"]["global_gap_positive"]]


def verify():
    reg = registered()
    audit = read_json(RUN / "audit.json")
    require(len(audit["cases"]) == len(reg["cases"]), "Dev comparison case count changed")
    require([row["case_id"] for row in audit["cases"]] == [f'{c["scene"]}/{c["method"]}' for c in reg["cases"]],
            "Registered case roster changed")
    for row in audit["cases"]:
        scene, method = row["case_id"].split("/")
        directory = RUN / "cases" / scene / method
        receipt = read_json(directory / "receipt.json")
        require(receipt == row and (row["budget_met"] or row["reason"] == "TIMEOUT")
                and row["terminal_sha256"] == sha256_file(directory / "terminal.json")
                and row["artifact_sha256"] == artifact_hashes(directory, omit=("receipt.json", "terminal.json")),
                f"Invalid, changed or over-budget receipt: {row['case_id']}")
        require(all(row[key] is False for key in FLAGS), "A proof-scope flag was overstated")
        if row["status"] == "passed":
            proof = read_json(directory / "verification/verification.json")
            context = read_json(directory / "worker_config.json")
            require(proof["coverage_replay_complete"] and proof["feasible_upper_bound_proved"]
                    and proof["input_sha256"] == reg["scenes"][scene]["input_sha256"]
                    and proof["bound_method"] == method
                    and proof["task_sha256"] == context["task_sha256"], f"Proof identity failed: {row['case_id']}")
            summary = read_json(directory / "search/summary.json")
            bound_ledgers(directory, context, summary, proof)
            require(row["metrics"]["global_gap_positive"] == (exact_fraction(proof["competition_gap_lower_exact"]) > 0),
                    "Receipt positivity differs from the exact rational gap")
    expected = bool(eligible_parents(audit["cases"]))
    require(audit["pilot32_eligible"] is expected, "Pilot32 eligibility mismatch")
    write_json(RUN / "receipt_verification.json", {"status": "PASS", "audit_sha256": sha256_file(RUN / "audit.json"),
                                                   "case_count": len(audit["cases"]),
                                                   "pilot32_eligible": expected})


def regression():
    import subprocess
    env = {**os.environ, "PYTHONPATH": f"{ROOT/'dualstar_assoc'}:{ROOT/'scripts'}",
           "PYTHONDONTWRITEBYTECODE": "1", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
           "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}
    subprocess.run([sys.executable, "-m", "pytest", "-q", "-o", "addopts=", "-p", "no:cacheprovider",
                    *TESTS], cwd=ROOT, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("register", "run", "verify", "regression", "worker"))
    parser.add_argument("phase", nargs="?", choices=("search", "verify"))
    parser.add_argument("public", nargs="?", type=Path)
    parser.add_argument("config", nargs="?", type=Path)
    parser.add_argument("output", nargs="?", type=Path)
    args = parser.parse_args()
    if args.command == "worker":
        worker(args.phase, args.public, args.config, args.output)
    else:
        {"register": register, "run": run, "verify": verify, "regression": regression}[args.command]()


if __name__ == "__main__":
    main()
