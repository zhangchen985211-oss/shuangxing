#!/usr/bin/env python3
"""Run or read-only verify the N=5 fixed-pool selective-output development study."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
import time

import numpy as np

import run_v3_rebuild_v1_geometry_dev_20261125 as geom
import run_v3_rebuild_v1_completion_dev_20261125 as completion
import v3_rebuild_v1_selective as policy
from v3_rebuild_v1_completion_protocol import AS_BYTES, METHOD_SRC, PUBLISH_RESERVE_S, load, source_receipt
from dualstar.geometry.refinement import check_positive_depth
from dualstar.geometry.objective import observations_for_mapping

ROOT = geom.ROOT
RUN = ROOT / "runs/20261125_v3_rebuild_v1_selective_competition_dev_v1"
PLAN = ROOT / "docs/archive/技术实施方案_从零实现_完整版_20261117_v1.60.md"
SPEC = ROOT / "docs/审查附件/v3_rebuild_v1选择性输出与竞争解释对照预登记_v1.1.md"
WORKER = Path(__file__).with_name("v3_rebuild_v1_selective_worker.py").resolve()
LAUNCHER = Path(__file__).with_name("run_v3_rebuild_v1_selective_screen_20261125.sh").resolve()
STAGES = completion.STAGES
CALIBRATION = ((0, 2), (1,), (0,), (1, 3), (0, 2))
FIRST_SEED = 202611253301
WALL_S = 30.
PROCESS_S = 29.
PARALLEL_CASES = 3
FIT_PARAMS = completion.request("completion")["params"]
ROLES = ("calibration", "evaluation")


def specs() -> list[dict]:
    """Same distribution as completion dev, with a new seed range and RNG domain."""
    parents = []
    for stage_index, stage in enumerate(STAGES):
        for index in range(4):
            seed = FIRST_SEED + 4 * stage_index + index
            rng = geom.rng(seed, "selective-competition-dev-v1-physics")
            speed = .22 if stage == "motion_rotation" else .14
            xy = rng.uniform(-.73, .73, size=(5, 2))
            z = rng.uniform(5.7, 9., size=5)
            velocities = rng.uniform(-speed, speed, size=(5, 3))
            if stage == "clustered":
                xy[:3] = rng.uniform(-.30, .30, size=2) + rng.uniform(-.12, .12, size=(3, 2))
                z[:3] = rng.uniform(6., 7.4) + rng.uniform(-.25, .25, size=3)
                velocities[:3] *= .55
            separation = (.075, .15) if stage == "low_parallax" else (.27, .45)
            yaw = (.115, .16) if stage == "motion_rotation" else (.025, .09)
            direction = int(rng.choice((-1, 1)))
            row = {"parent_id": f"sdev_{stage}_{index:02d}", "stage": stage, "seed": seed,
                   "split": "calibration" if index in CALIBRATION[stage_index] else "evaluation",
                   "sigma_rad": 4e-4 if stage == "high_noise" else 2e-4,
                   "C_B": [direction * float(rng.uniform(*separation)), float(rng.uniform(-.065, .065)),
                           float(rng.uniform(-.035, .035))],
                   "yaw_rad": direction * float(rng.uniform(*yaw)),
                   "X0": np.column_stack((xy, z)).tolist(), "V": velocities.tolist()}
            parents.append(row | {"signature": geom.parent_signature(row)})
    return parents


def history() -> tuple[set[str], set[int], dict[str, str]]:
    signatures, seeds, files = set(), set(), {}
    for old in (geom.RUN_ROOT, completion.RUN):
        registration_path = old / "registration.json"
        generation_path = old / "generation_lock.json"
        manifest_path = old / "dataset/manifest.json"
        reg, gen, man = map(load, (registration_path, generation_path, manifest_path))
        if (gen["registration_sha256"] != geom.sha_file(registration_path) or
                man["registration_sha256"] != gen["registration_sha256"] or
                gen["manifest_sha256"] != geom.sha_file(manifest_path)):
            raise RuntimeError(f"previous signature chain drifted: {old.name}")
        roster = {row["parent_id"]: row["signature"] for row in reg["parents"]}
        if {(row["parent_id"], row["parent_signature"]) for row in man["cases"]} != set(roster.items()):
            raise RuntimeError(f"previous signature roster changed: {old.name}")
        signatures.update(roster.values())
        seeds.update(row["seed"] for row in reg["parents"])
        files.update({str(p.relative_to(ROOT)): geom.sha_file(p) for p in
                      (registration_path, generation_path, manifest_path)})
    return signatures, seeds, files


def registration() -> dict:
    parents = specs()
    prior_signatures, prior_seeds, prior_files = history()
    signatures = {row["signature"] for row in parents}
    seeds = {row["seed"] for row in parents}
    if len(parents) != 20 or len(signatures) != 20 or len(seeds) != 20 or (
            prior_signatures & signatures or prior_seeds & seeds):
        raise RuntimeError("new physical parent or seed duplicates registered geometry")
    if Counter(row["split"] for row in parents) != {"calibration": 8, "evaluation": 12} or any(
            {row["stage"] for row in parents if row["split"] == role} != set(STAGES) for role in ROLES):
        raise RuntimeError("the registered split does not cover all stages")
    return {"schema_version": "v3-selective-dev-registration-v1", "run_id": RUN.name,
            "date": "2026-11-25", "role": "development_only", "N": 5, "K": [2, 3],
            "parents": parents, "known_history": {"signatures": sorted(prior_signatures),
                                                   "seeds": sorted(prior_seeds), "files": prior_files},
            "params": FIT_PARAMS, "rules": list(policy.RULES),
            "resources": {"wall_s": WALL_S, "algorithm_deadline_s": WALL_S - PUBLISH_RESERVE_S,
                          "process_stop_s": PROCESS_S, "threads": 1, "address_space_bytes": AS_BYTES,
                          "parallel_cases": PARALLEL_CASES, "retries_after_terminal_receipt": 0},
            "diagnostic": {"shared_starts": policy.START_COUNT, "tie_relative_to_max1_J": policy.J_TIE},
            "sources": source_receipt(Path(__file__).resolve(), Path(completion.__file__).resolve(),
                                      Path(policy.__file__).resolve(), WORKER, LAUNCHER, PLAN, SPEC),
            "python": {"path": str(geom.PYTHON), "version": sys.version.split()[0]}}


def seal(path: Path, value: dict, *, verify: bool) -> str:
    raw = geom.canonical(value)
    if verify or path.exists():
        if not path.is_file() or path.read_bytes() != raw:
            raise RuntimeError(f"missing or changed immutable receipt: {path}")
    else:
        geom.store(path, value)
    return geom.sha_bytes(raw)


def load_dataset(reg: dict, reg_hash: str, *, verify: bool) -> tuple[Path, list[dict], str]:
    dataset = RUN / "dataset"
    if not dataset.exists():
        if verify or (RUN / "generation_lock.json").exists() or (RUN / "anonymous").exists():
            raise RuntimeError("sealed dataset is missing")
        with tempfile.TemporaryDirectory(dir=RUN, prefix=".generate-") as directory:
            staging = Path(directory) / "dataset"
            staging.mkdir(mode=0o700)
            cases = [geom.make_case(staging, parent, k) for parent in reg["parents"] for k in (2, 3)]
            geom.store(staging / "manifest.json", {"registration_sha256": reg_hash, "cases": cases})
            staging.rename(dataset)
    manifest = load(dataset / "manifest.json")
    cases = manifest["cases"]
    expected = [(p["parent_id"], k, geom.opaque_id(p["parent_id"], k), p["signature"])
                for p in reg["parents"] for k in (2, 3)]
    if (manifest["registration_sha256"] != reg_hash or len({c["opaque_id"] for c in cases}) != 40 or
            [(c["parent_id"], c["K"], c["opaque_id"], c["parent_signature"]) for c in cases] != expected):
        raise RuntimeError("generated roster does not match registered parents")
    public = {"registration_sha256": reg_hash, "cases": {c["opaque_id"]: c["public_sha256"] for c in cases}}
    public_hash = seal(RUN / "public_manifest.json", public, verify=verify)
    receipt = {"registration_sha256": reg_hash, "manifest_sha256": geom.sha_file(dataset / "manifest.json"),
               "public_manifest_sha256": public_hash}
    lock = seal(RUN / "generation_lock.json", receipt, verify=verify)
    return dataset, cases, lock


def worker_command(case_path: Path, deadline: float) -> list[str]:
    original = geom.worker_command(case_path, {})
    argv = original[:original.index("/runtime/bin/python")]
    index = argv.index("--remount-ro")
    for path in (METHOD_SRC, WORKER, Path(policy.__file__).resolve()):
        argv[index:index] = ["--ro-bind", str(path), f"/app/{path.name}"]
    request = {"params": FIT_PARAMS, "deadline": deadline}
    return argv + ["/usr/bin/prlimit", f"--as={AS_BYTES}:{AS_BYTES}", "--",
                   "/runtime/bin/python", "-B", f"/app/{WORKER.name}", json.dumps(request, sort_keys=True)]


def parse_packets(stdout: bytes, terminal: str) -> tuple[dict, str | None]:
    """Preserve the valid flushed prefix, even if the competition frame fails."""
    expected = ("candidates", "competition")
    packets = {}
    *lines, tail = stdout.split(b"\n")
    for index, line in enumerate(lines):
        try:
            packet = json.loads(line)
            geom.canonical(packet)  # Reject JSON extensions such as nonfinite numbers.
        except (ValueError, RecursionError):
            return packets, "malformed worker packet"
        if index >= len(expected) or not isinstance(packet, dict) or packet.get("packet") != expected[index]:
            return packets, "unexpected worker packet order"
        packets[expected[index]] = packet
    if tail:
        return packets, "unterminated worker packet"
    if terminal == "returned" and len(packets) != len(expected):
        return packets, "missing worker packet"
    return packets, None


def run_worker(case_path: Path, case: dict, path: Path, registration_hash: str, *, verify: bool) -> dict:
    identity = {"schema_version": "v3-selective-anonymous-receipt-v1", "registration_sha256": registration_hash,
                "scene_id": case["opaque_id"], "public_sha256": case["public_sha256"]}
    if geom.public_hashes(case_path / "public") != identity["public_sha256"]:
        raise RuntimeError("worker public mount hash drift")
    if verify or path.exists():
        receipt = load(path)
        if (any(receipt.get(key) != value for key, value in identity.items()) or
                receipt["output_sha256"] != geom.sha_bytes(geom.canonical(receipt["output"]))):
            raise RuntimeError(f"anonymous receipt binding changed: {path}")
        return receipt
    path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    argv = worker_command(case_path, started + WALL_S - PUBLISH_RESERVE_S)
    try:
        result = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True,
                                timeout=max(0., started + PROCESS_S - time.monotonic()))
    except subprocess.TimeoutExpired as exc:
        terminal = "wall_timeout"
        stdout, stderr, exit_code = exc.stdout or b"", exc.stderr or b"", None
    else:
        stdout, stderr, exit_code = result.stdout, result.stderr, result.returncode
        terminal = "returned" if exit_code == 0 and not stderr.strip() else "worker_failed"
    packets, protocol_error = parse_packets(stdout, terminal)
    if protocol_error and terminal == "returned":
        terminal = "worker_failed"
    output = {"terminal": terminal, "packets": packets}
    if protocol_error:
        output["protocol_error"] = protocol_error
    if terminal == "worker_failed" or stderr.strip():
        output.update(exit_code=exit_code, stderr=stderr[-2000:].decode(errors="replace"))
    raw = geom.canonical(output)
    # Same measurement boundary as completion dev; publication of the
    # receipt envelope and batch indexes is not scored compute time.
    with tempfile.TemporaryFile(dir=path.parent) as spool:
        write_started = time.monotonic()
        spool.write(raw)
        spool.flush()
        os.fsync(spool.fileno())
        stopped = time.monotonic()
    receipt = {**identity, "output": output, "output_sha256": geom.sha_bytes(raw),
               "result_fsync_wall_s": stopped - started, "result_write_fsync_s": stopped - write_started}
    geom.store(path, receipt)
    print(f"locked {case['parent_id']}/k{case['K']} {terminal} {receipt['result_fsync_wall_s']:.3f}s", flush=True)
    return receipt


def close(a: float | None, b: float | None) -> bool:
    return (a is None and b is None) or (a is not None and b is not None and
                                         math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-8))


def validate_diagnostic(batch, top: list[dict], diagnostic: dict) -> None:
    state, attempts = diagnostic["state"], diagnostic["attempts"]
    allowed = {"complete", "timeout", "fit_incomplete"} if len(top) == 2 else {"no_second_candidate"}
    if state not in allowed or len(attempts) > 2 * policy.START_COUNT or (
            state == "no_second_candidate" and attempts) or (state == "complete" and len(attempts) != 24):
        raise RuntimeError("diagnostic status or 12-start ledger changed")
    observations = [observations_for_mapping(batch, row["mapping_columns"]) for row in top]
    for index, fit in enumerate(attempts):
        if (fit["start"], fit["rank"]) != divmod(index, 2) or (
                fit["state"] != "complete" and (index != len(attempts) - 1 or fit["state"] != state)):
            raise RuntimeError("diagnostic pair ordering changed")
        if fit["state"] == "complete" and (
                not 0 < fit["nfev"] <= FIT_PARAMS["max_nfev"] or not fit["residual_calls"] or
                fit["J"] is None or not (fit["solver_success"] or (fit["nfev"] == FIT_PARAMS["max_nfev"] and
                    "maximum number of function evaluations" in fit["message"].lower()))):
            raise RuntimeError("incomplete diagnostic fit marked complete")
        r, t = (np.asarray(fit["pose"][key], dtype=float) for key in ("R", "t"))
        if r.shape != (3, 3) or t.shape != (3,) or not np.all(np.isfinite(r)) or not np.all(np.isfinite(t)) or (
                not np.allclose(r.T @ r, np.eye(3), rtol=0., atol=1e-9) or
                not close(float(np.linalg.det(r)), 1.) or not close(float(np.linalg.norm(t)), 1.)):
            raise RuntimeError("invalid diagnostic pose")
        obs = observations[fit["rank"]]
        item = geom.replay_pose(batch, obs.mapping, fit["pose"], FIT_PARAMS["v_floor"])
        _, _, _, depth = check_positive_depth(r, t, obs)
        if (fit["positive_depth"] != item["positive_depth"] or not close(fit["depth_min"], depth["depth_min"]) or
                not close(fit["parallax_sine_min"], depth["parallax_sine_min"]) or
                (fit["J"] is not None and not close(fit["J"], item["J"]))):
            raise RuntimeError("diagnostic cost/depth replay drifted")


def validate_case(receipt: dict, case: dict, batch) -> dict:
    output = receipt["output"]
    packets, terminal = output["packets"], output["terminal"]
    wall, write = receipt["result_fsync_wall_s"], receipt["result_write_fsync_s"]
    complete_frames = {"candidates", "competition"}
    if (not math.isfinite(wall) or not 0 <= write <= wall or terminal not in {
            "returned", "worker_failed", "wall_timeout"} or set(packets) not in (set(), {"candidates"}, complete_frames)
            or (terminal == "returned" and (set(packets) != complete_frames or "protocol_error" in output))):
        raise RuntimeError("invalid worker lifecycle or timing receipt")
    for name, packet in packets.items():
        if (packet["packet"], packet["scene_id"], packet["input_sha256"]) != (
                name, case["opaque_id"], case["input_sha256"]) or not 0 <= packet["elapsed_s"] <= wall:
            raise RuntimeError("anonymous packet input or duration drifted")
    candidate_packet, competition_packet = packets.get("candidates"), packets.get("competition")
    top, pool, feasible_pool = [], set(), set()
    candidate_state, rss, candidate_s = "unavailable", None, None
    candidate_complete, candidate_timeout = False, False
    if candidate_packet:
        resources = candidate_packet["resources"]
        if ((candidate_packet["N"], candidate_packet["K"], candidate_packet["core_reasons"]) != (5, case["K"], []) or
                candidate_packet["isolation"] != {"private_not_mounted": True, "public_read_only": True} or
                (resources["as_bytes"], resources["numeric_threads"]) != (AS_BYTES, 1)):
            raise RuntimeError("candidate worker isolation/resource drifted")
        solver = candidate_packet["solver"]
        checked = completion.check_completion(solver, batch)
        top = solver["top_candidates"]
        pool = checked["pool"] if checked["complete"] else checked["base_pool"]
        feasible_pool = {m for m in pool if geom.feasible_j(checked["fit"][m]) is not None}
        candidate_state, candidate_complete, candidate_timeout = solver["status"], checked["complete"], checked["timed_out"]
        rss, candidate_s = resources["peak_rss_kib"], candidate_packet["elapsed_s"]
        if not 0 < rss <= AS_BYTES // 1024 or not {tuple(row["mapping_columns"]) for row in top} <= feasible_pool:
            raise RuntimeError("candidate worker RSS or decision pool drifted")
    diagnostic = {"state": "unavailable", "attempts": []}
    diagnostic_s = None
    if competition_packet:
        diagnostic = competition_packet["evidence"]
        diagnostic_s = competition_packet["elapsed_s"]
        if rss is None or not rss <= competition_packet["peak_rss_kib"] <= AS_BYTES // 1024 or (
                candidate_s + diagnostic_s > wall):
            raise RuntimeError("diagnostic worker RSS or staged timing drifted")
        rss = competition_packet["peak_rss_kib"]
        validate_diagnostic(batch, top, diagnostic)
    timed_out = terminal == "wall_timeout" or wall > WALL_S or candidate_timeout or diagnostic["state"] == "timeout"
    features = policy.competition_features(top, diagnostic, candidates_complete=candidate_complete,
                                           resources_ok=terminal == "returned" and not timed_out)
    return {"top": top, "pool": sorted(pool), "feasible_pool": sorted(feasible_pool), "features": features,
            "resources": {"worker_state": terminal, "candidate_state": candidate_state,
                          "competition_state": diagnostic["state"], "timed_out": timed_out,
                          "complete": "COMPETITION_UNRESOLVED" not in features["flags"], "wall_s": wall,
                          "candidate_s": candidate_s, "competition_s": diagnostic_s, "write_fsync_s": write,
                          "peak_rss_kib": rss}}


def read_truth(dataset: Path, case: dict, batch) -> list[int]:
    raw = (geom.case_path(dataset, case) / "private/truth.json").read_bytes()
    data = json.loads(raw)
    truth = data["true_mapping_columns"]
    if (geom.sha_bytes(raw) != case["truth_sha256"] or tuple(truth) not in geom.ALL_MAPPINGS or
            (data["parent_id"], data["K"], data["opaque_id"]) != (case["parent_id"], case["K"], case["opaque_id"]) or
            data["a_ids_sorted"] != batch.tracklet_ids_a.tolist() or data["b_ids_sorted"] != batch.tracklet_ids_b.tolist()):
        raise RuntimeError("private scoring binding changed")
    r = np.asarray(data["geometry"]["R_AB"])
    t = -r @ np.asarray(data["geometry"]["C_B"])
    if not geom.replay_pose(batch, tuple(truth), {"R": r, "t": t}, FIT_PARAMS["v_floor"])["positive_depth"]:
        raise RuntimeError("generator pose failed positive-depth replay")
    return truth


def score(case: dict, stage: str, result: dict, exported: dict, truth: list[int]) -> dict:
    coverage = {"full_pool": tuple(truth) in result["pool"], "feasible_pool": tuple(truth) in result["feasible_pool"],
                "top2": truth in exported["candidate_set"]}
    scores = {name: policy.quality(exported["unique_mappings"][name], truth) for name in policy.POLICIES}
    forced, selective = scores["forced_top1"], scores["selective_top1"]
    if selective["committed"] and selective != forced:
        raise RuntimeError("selective output changed the locked top-1")
    cause = ("correct" if forced["full_correct"] else
             "candidate_unavailable" if result["resources"]["candidate_state"] == "unavailable" else
             "pool_miss" if not coverage["full_pool"] else
             "no_feasible_truth_fit" if not coverage["feasible_pool"] else
             "outside_top2" if not coverage["top2"] else "top2_misselection")
    return {"parent_id": case["parent_id"], "K": case["K"], "stage": stage, "opaque_id": case["opaque_id"],
            "physical_signature": case["parent_signature"], "truth": truth, "prediction": exported,
            "scores": scores, "coverage": coverage, "forced_outcome": cause, "features": result["features"],
            "resources": result["resources"]}


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    resources = [row["resources"] for row in rows]
    timing = {}
    for key in ("wall_s", "candidate_s", "competition_s", "write_fsync_s"):
        values = sorted(r[key] for r in resources if r[key] is not None)
        timing[key] = {"n": len(values), "median": median(values) if values else None,
                       "p95": values[math.ceil(.95 * len(values)) - 1] if values else None,
                       "max": max(values, default=None)}
    arms = {}
    for name in policy.POLICIES:
        counts = {key: sum(row["scores"][name][key] for row in rows)
                  for key in ("committed", "wrong", "rejected", "full_correct", "tp", "fp", "fn")}
        counts.update(wrong_per_scene=counts["wrong"] / n, wrong_per_commitment=(
            counts["wrong"] / counts["committed"] if counts["committed"] else None))
        arms[name] = counts
    return {"scenes": n, "physical_parents": len({row["physical_signature"] for row in rows}), "arms": arms,
            "truth_coverage": {key: sum(row["coverage"][key] for row in rows)
                               for key in ("full_pool", "feasible_pool", "top2")},
            "forced_outcomes": dict(Counter(row["forced_outcome"] for row in rows)),
            "flags": dict(Counter(flag for row in rows for flag in row["features"]["flags"])),
            "challenger_ties_or_beats_scenes": sum(row["features"]["challenger_ties_or_beats"] for row in rows),
            "challenger_ties_or_beats_parents": len({row["physical_signature"] for row in rows
                                                    if row["features"]["challenger_ties_or_beats"]}),
            "wrong_withheld": sum(row["scores"]["forced_top1"]["wrong"] and row["scores"]["selective_top1"]["rejected"]
                                  for row in rows),
            "correct_withheld": sum(row["scores"]["forced_top1"]["full_correct"] and row["scores"]["selective_top1"]["rejected"]
                                    for row in rows),
            "resources": {"timing": timing, "peak_rss_kib": max((r["peak_rss_kib"] for r in resources
                                                                if r["peak_rss_kib"] is not None), default=None),
                          "timeouts": sum(r["timed_out"] for r in resources),
                          "incomplete": sum(not r["complete"] for r in resources),
                          "worker_failures": sum(r["worker_state"] == "worker_failed" for r in resources),
                          "worker_states": dict(Counter(r["worker_state"] for r in resources)),
                          "candidate_states": dict(Counter(r["candidate_state"] for r in resources)),
                          "competition_states": dict(Counter(r["competition_state"] for r in resources))}}


def summarize_split(rows: list[dict]) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[row["parent_id"]].append(row)
    paired = {}
    for parent, mates in groups.items():
        a, b = sorted(mates, key=lambda row: row["K"])
        if (a["K"], b["K"]) != (2, 3) or a["truth"] != b["truth"]:
            raise RuntimeError("invalid paired parent outcomes")
        paired[parent] = {"same_forced_mapping": bool(a["prediction"]["unique_mappings"]["forced_top1"]) and (
                            a["prediction"]["unique_mappings"]["forced_top1"] == b["prediction"]["unique_mappings"]["forced_top1"]),
                          "K_results": {str(row["K"]): {"coverage": row["coverage"],
                              "forced_outcome": row["forced_outcome"], "selective": row["scores"]["selective_top1"],
                              "challenger_ties_or_beats": row["features"]["challenger_ties_or_beats"]} for row in (a, b)}}
    return {"overall": summarize(rows), "by_K": {str(k): summarize([r for r in rows if r["K"] == k]) for k in (2, 3)},
            "by_stage_and_K": {stage: {str(k): summarize([r for r in rows if r["stage"] == stage and r["K"] == k])
                                       for k in (2, 3)} for stage in STAGES}, "paired_parents": paired}


def decision(cal: dict, evaluation: dict, rule: dict | None) -> dict:
    overall, by_k = evaluation["overall"], evaluation["by_K"]
    forced, selected = (overall["arms"][arm] for arm in ("forced_top1", "selective_top1"))
    checks = {"calibrated_rule": rule is not None, "forced_has_errors": forced["wrong"] > 0,
              "strict_error_reduction": selected["wrong"] < forced["wrong"],
              "minimum_commitments": selected["committed"] >= 12 and all(
                  group["arms"]["selective_top1"]["committed"] >= 6 for group in by_k.values()),
              "pool_coverage": overall["truth_coverage"]["full_pool"] >= 22 and all(
                  group["truth_coverage"]["full_pool"] >= 11 for group in by_k.values()),
              "top2_coverage": overall["truth_coverage"]["top2"] >= 20 and all(
                  group["truth_coverage"]["top2"] >= 10 for group in by_k.values()),
              "complete_resource_contract": cal["overall"]["resources"]["incomplete"] == overall["resources"]["incomplete"] == 0}
    return {"decision": "PASS_SELECTIVE_DEV" if all(checks.values()) else "STOP_SELECTIVE_DEV",
            "checks": checks, "repeated_low_cost_competitor": overall["challenger_ties_or_beats_parents"] >= 2,
            "zero_error_baseline": forced["wrong"] == 0, "zero_commitments": selected["committed"] == 0}


def check_checkpoints() -> None:
    """Never silently regenerate upstream artifacts after a downstream phase exists."""
    chain = ("registration.json", "dataset/manifest.json", "public_manifest.json", "generation_lock.json",
             "prediction_lock.json", "diagnostic_lock.json")
    previous = []
    for name in chain + ("calibration_scores", "rule_lock.json", "evaluation_output_lock.json",
                         "scores", "summary.json"):
        if (RUN / name).exists() and any(not (RUN / member).exists() for member in previous):
            raise RuntimeError(f"upstream checkpoint missing before {name}")
        previous.append(name)
    if (RUN / "anonymous").exists() and any(not (RUN / member).exists() for member in chain[:4]):
        raise RuntimeError("upstream dataset checkpoint missing before anonymous run")


def execute(*, resume: bool = False, verify: bool = False) -> dict:
    reg = registration()
    if not verify:
        RUN.mkdir(mode=0o700, exist_ok=resume)
    check_checkpoints()
    reg_hash = seal(RUN / "registration.json", reg, verify=verify)
    dataset, cases, gen_hash = load_dataset(reg, reg_hash, verify=verify)
    batches = completion.read_public(dataset, cases)
    parents = {row["parent_id"]: row for row in reg["parents"]}
    cases_by_role = {role: [c for c in cases if parents[c["parent_id"]]["split"] == role] for role in ROLES}
    sealed_predictions = (RUN / "prediction_lock.json").is_file()

    def run_and_verify(case: dict) -> tuple[str, dict, dict, str]:
        opaque = case["opaque_id"]
        path = RUN / "anonymous" / f"{opaque}.json"
        worker = run_worker(geom.case_path(dataset, case), case, path, reg_hash, verify=verify or sealed_predictions)
        view = validate_case(worker, case, batches[opaque])
        raw = geom.canonical(worker)
        if path.read_bytes() != raw:
            raise RuntimeError(f"anonymous receipt changed before batch seal: {opaque}")
        return opaque, view, worker["output"]["packets"], geom.sha_bytes(raw)

    with ThreadPoolExecutor(max_workers=PARALLEL_CASES) as executor:
        records = {opaque: (computed, packets, sha) for opaque, computed, packets, sha in
                   executor.map(run_and_verify, cases)}
    if registration() != reg or load_dataset(reg, reg_hash, verify=True)[2] != gen_hash:
        raise RuntimeError("registration or dataset drift during anonymous run")
    completion.read_public(dataset, cases)
    pred_data, diag_data = {}, {}
    for opaque, (view, packets, sha) in records.items():
        if geom.sha_file(RUN / "anonymous" / f"{opaque}.json") != sha:
            raise RuntimeError(f"anonymous receipt changed before sealing: {opaque}")
        pred_data[opaque] = {"anonymous_sha256": sha, "candidate_packet_sha256": geom.sha_bytes(
            geom.canonical(packets.get("candidates")))}
        diag_data[opaque] = {"anonymous_sha256": sha, "competition_packet_sha256": geom.sha_bytes(
            geom.canonical(packets.get("competition"))), "features": view["features"]}
    pred_hash = seal(RUN / "prediction_lock.json", {"registration_sha256": reg_hash,
                     "generation_lock_sha256": gen_hash, "cases": pred_data}, verify=verify)
    diag_hash = seal(RUN / "diagnostic_lock.json", {"prediction_lock_sha256": pred_hash,
                     "cases": diag_data}, verify=verify)

    sealed_rule = (RUN / "rule_lock.json").is_file()
    calibration, cal_truth, cal_hashes = [], {}, {}
    for case in cases_by_role["calibration"]:
        opaque = case["opaque_id"]
        view = records[opaque][0]
        truth = read_truth(dataset, case, batches[opaque])
        cal_truth[opaque] = truth
        exported = policy.outputs(view["top"], view["features"], None)
        evidence = {"diagnostic_lock_sha256": diag_hash, "K": case["K"], "features": view["features"],
                    "truth_sha256": case["truth_sha256"],
                    "forced_wrong": policy.quality(exported["unique_mappings"]["forced_top1"], truth)["wrong"]}
        cal_hashes[opaque] = seal(RUN / "calibration_scores" / f"{opaque}.json", evidence,
                                  verify=verify or sealed_rule)
        calibration.append(evidence)
    rule, options = policy.choose_rule(calibration)
    rule_hash = seal(RUN / "rule_lock.json", {"diagnostic_lock_sha256": diag_hash,
                     "calibration_score_sha256": cal_hashes, "rule": rule, "evaluated_rules": options,
                     "state": "calibrated" if rule else "candidate_only"}, verify=verify)

    exported = {}
    for opaque, (view, _, _) in records.items():
        batch = batches[opaque]
        prediction = policy.outputs(view["top"], view["features"], rule)
        prediction["candidate_id_pairs"] = [
            [[int(a), int(batch.tracklet_ids_b[b])] for a, b in zip(batch.tracklet_ids_a, mapping, strict=True)]
            for mapping in prediction["candidate_set"]]
        prediction["candidate_witnesses"] = [{key: candidate[key] for key in ("mapping_columns", "J", "pose")}
                                             for candidate in view["top"]]
        exported[opaque] = prediction
    eval_lock = {"rule_lock_sha256": rule_hash, "diagnostic_lock_sha256": diag_hash,
                 "outputs": {c["opaque_id"]: exported[c["opaque_id"]] for c in cases_by_role["evaluation"]}}
    output_hash = seal(RUN / "evaluation_output_lock.json", eval_lock, verify=verify)

    sealed_summary = (RUN / "summary.json").is_file()
    summaries, score_hashes = {}, {}
    for role in ROLES:
        rows = []
        score_hashes[role] = {}
        for case in cases_by_role[role]:
            opaque = case["opaque_id"]
            truth = cal_truth[opaque] if role == "calibration" else read_truth(dataset, case, batches[opaque])
            row = score(case, parents[case["parent_id"]]["stage"], records[opaque][0], exported[opaque], truth)
            row.update(role=role, rule_lock_sha256=rule_hash, anonymous_sha256=records[opaque][2],
                       truth_sha256=case["truth_sha256"], evaluation_output_lock_sha256=(
                           output_hash if role == "evaluation" else None))
            score_hashes[role][opaque] = seal(RUN / "scores" / role / f"{opaque}.json", row,
                                             verify=verify or sealed_summary)
            rows.append(row)
        summaries[role] = summarize_split(rows)
    summary = {"schema_version": "v3-selective-dev-summary-v1", "status": "SELECTIVE_COMPETITION_DEV_SCORED",
               "registration_sha256": reg_hash, "generation_lock_sha256": gen_hash,
               "prediction_lock_sha256": pred_hash, "diagnostic_lock_sha256": diag_hash,
               "rule_lock_sha256": rule_hash, "evaluation_output_lock_sha256": output_hash,
               "anonymous_receipts": len(records), "scoring_receipts": len(cases), "rule": rule,
               "splits": summaries, "score_sha256": score_hashes,
               "gate": decision(summaries["calibration"], summaries["evaluation"], rule)}
    seal(RUN / "summary.json", summary, verify=verify)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume", action="store_true")
    group.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if Path(sys.executable).resolve() != geom.PYTHON.resolve():
        raise RuntimeError(f"use the registered environment: {geom.PYTHON}")
    if not args.verify_only and not os.environ.get("STY"):
        raise RuntimeError("run in GNU screen using the selective-dev launcher")
    mutex = RUN.parent / f".{RUN.name}.supervisor.lock"
    with mutex.open("r" if args.verify_only else "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB if args.verify_only else fcntl.LOCK_EX | fcntl.LOCK_NB)
        summary = execute(resume=args.resume, verify=args.verify_only)
    print(json.dumps({"status": summary["status"], "verified_read_only": args.verify_only,
                      "registration_sha256": summary["registration_sha256"], "rule": summary["rule"],
                      "evaluation": summary["splits"]["evaluation"]["overall"], "gate": summary["gate"]},
                     ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
