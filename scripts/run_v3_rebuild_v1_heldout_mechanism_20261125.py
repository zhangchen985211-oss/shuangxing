#!/usr/bin/env python3
"""Freeze endpoint explanations, score their held-out middle, and replay the gate."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

import run_v3_rebuild_v1_geometry_dev_20261125 as geom
from dualstar.geometry.objective import observations_for_mapping
from dualstar.io.v3_reader import read_scene
from v3_rebuild_v1_completion_protocol import load, source_receipt
import v3_rebuild_v1_heldout as ho

ROOT, PYTHON = geom.ROOT, geom.PYTHON
OLD = ROOT / "runs/20261125_v3_rebuild_v1_mechanism_v1"
RUN = ROOT / "runs/20261125_v3_rebuild_v1_heldout_mechanism_v1"
SPEC = ROOT / "docs/审查附件/v3_rebuild_v1固定候选留出观测机制门预登记_v1.0.md"
PLAN = ROOT / "docs/archive/技术实施方案_从零实现_完整版_20261117_v1.61.md"
WORKER = Path(ho.__file__).resolve()
LAUNCHER = Path(__file__).with_name("run_v3_rebuild_v1_heldout_mechanism_screen_20261125.sh").resolve()
FAMILIES = ("informative", "lowinfo", "nominal")


def seal(path: Path, value, verify: bool) -> str:
    raw = geom.canonical(value)
    if verify or path.exists():
        if path.is_symlink() or not path.is_file() or path.read_bytes() != raw:
            raise RuntimeError(f"Missing or changed immutable receipt: {path}")
    else:
        geom.store(path, value)
    return geom.sha_bytes(raw)


def read_source(public: Path, expected: dict):
    if geom.public_hashes(public) != expected["public_sha256"]:
        raise RuntimeError(f"Source public mount changed: {public}")
    scene = public / f"solver_input/{expected['opaque']}.jsonl"
    batch = read_scene(scene, scene_id=expected["opaque"])
    if batch.input_hash != expected["input_sha256"] or batch.k != expected["K"]:
        raise RuntimeError(f"Source scene identity mismatch: {scene}")
    batch.require_core(n_supported=(5,), k_supported=(expected["K"],))
    return scene, batch


def registration() -> dict:
    """Bind earlier fixture receipts; do not open K=3 observations or private files."""
    old_reg, old_gate = (OLD / name for name in ("registration.json", "verification.json"))
    old_hash = geom.sha_file(old_reg)
    gate = load(old_gate)
    audit_path = OLD / "independent_replay_audit.json"
    audit = load(audit_path)
    if (gate["status"] != "PASS_ARTIFICIAL_MECHANISM_GATE" or gate["registration_sha256"] != old_hash
            or audit["status"] != "PASS_INDEPENDENT_MECHANISM_RECEIPT_AUDIT"
            or audit["original_verification_sha256"] != geom.sha_file(old_gate)):
        raise RuntimeError("Source artificial gate or audit is missing or changed")
    cases = {(row["family"], row["K"]): row["opaque"] for row in load(old_reg)["cases"]}
    parents = []
    for family in FAMILIES:
        metadata = {}
        for k in (2, 3):
            base = OLD / family / f"k{k}"
            pred, case_verify = (base / name for name in ("prediction_lock.json", "case_verification.json"))
            if geom.sha_file(case_verify) != gate["case_sha256"][f"{family}/k{k}"]:
                raise RuntimeError(f"Source case verification changed: {base}")
            check, lock = load(case_verify), load(pred)
            opaque = cases[family, k]
            if (check["prediction_lock_sha256"] != geom.sha_file(pred) or lock["registration_sha256"] != old_hash
                    or lock["public_sha256"][f"solver_input/{opaque}.jsonl"] != check["input_sha256"]):
                raise RuntimeError(f"Source prediction chain changed: {base}")
            metadata[str(k)] = {"opaque": opaque, "K": k, "input_sha256": check["input_sha256"],
                                "public_sha256": lock["public_sha256"], "truth_sha256": check["truth_pose_sha256"]}
            if k == 2:
                pair = sorted([check["truth"], check["swap"]])
                if pair[0] == pair[1] or any(tuple(m) not in geom.ALL_MAPPINGS for m in pair):
                    raise RuntimeError("Invalid fixture pair")
                if int(geom.sha_bytes(f"heldout-order|{opaque}".encode())[-1], 16) % 2:
                    pair.reverse()
        parents.append({"family": family, "mappings": pair, "views": metadata})
    return {"schema_version": "v3-heldout-mechanism-registration-v1", "run_id": RUN.name,
            "date": "2026-11-25", "role": "artificial_control_only", "N": 5, "parents": parents,
            "upstream": {str(p.relative_to(ROOT)): geom.sha_file(p) for p in (old_reg, old_gate, audit_path)},
            "fit": ho.FIT, "endpoint_seed_rule": ho.SEEDS, "joint_starts": "both locked endpoint poses",
            "scoring": {"tie_relative": ho.TIE_REL, "middle_min_J_gap": ho.MIN_GAP,
                        "policy": "candidate_only", "private_open_after_prediction_locks": True},
            "resources": {"wall_s_per_fit_worker": ho.WALL_S, "solver_s": ho.WALL_S - 2,
                          "as_bytes": ho.AS_BYTES, "threads": 1, "terminal_retries": 0},
            "sources": source_receipt(Path(__file__).resolve(), WORKER, LAUNCHER, SPEC, PLAN),
            "python": {"path": str(PYTHON), "version": sys.version.split()[0]}}


def endpoint_rows(path: Path) -> list:
    return sorted(geom.canonical({key: value for key, value in row.items() if key != "epoch"})
                  for line in path.read_bytes().splitlines() if (row := json.loads(line))["frame_time_s"] in (0., 1.))


def worker_command(case_dir: Path, request: dict) -> list[str]:
    cmd = geom.worker_command(case_dir, {})
    argv = cmd[:cmd.index("/runtime/bin/python")]
    mount = argv.index("--remount-ro")
    argv[mount:mount] = ["--ro-bind", str(WORKER), f"/app/{WORKER.name}"]
    return argv + ["/usr/bin/prlimit", f"--as={ho.AS_BYTES}:{ho.AS_BYTES}", "--", "/runtime/bin/python", "-B",
                   f"/app/{WORKER.name}", json.dumps(request, sort_keys=True)]


def run_fit(path: Path, case_dir: Path, view: dict, reg_hash: str, mappings: list, *,
            verify: bool, shared_starts: list | None = None) -> dict:
    request = {"mappings": mappings, "budget_s": ho.WALL_S - 2, "shared_starts": shared_starts}
    identity = {"registration_sha256": reg_hash, "public": view["public_sha256"], "request": request}
    if verify or path.exists():
        receipt = load(path)
        if (any(receipt.get(key) != value for key, value in identity.items())
                or receipt["payload_sha256"] != geom.sha_bytes(geom.canonical(receipt["payload"]))):
            raise RuntimeError(f"Fit terminal receipt drift: {path}")
        return receipt
    started = time.monotonic()
    try:
        proc = subprocess.run(worker_command(case_dir, request), stdin=subprocess.DEVNULL,
                              capture_output=True, timeout=ho.WALL_S)
    except subprocess.TimeoutExpired:
        payload = {"state": "wall_timeout"}
    else:
        if proc.returncode or proc.stderr.strip():
            payload = {"state": "worker_failed", "exit_code": proc.returncode,
                       "stderr": proc.stderr[-2000:].decode(errors="replace")}
        else:
            try:
                result = json.loads(proc.stdout)
                geom.canonical(result)
                if not isinstance(result, dict):
                    raise ValueError("invalid fit result")
                payload = {"state": "returned", "result": result}
            except (ValueError, TypeError, UnicodeError) as exc:
                payload = {"state": "worker_failed", "reason": str(exc)}
    receipt = {**identity, "payload": payload, "payload_sha256": geom.sha_bytes(geom.canonical(payload)),
               "process_wall_s": time.monotonic() - started}
    seal(path, receipt, verify=False)
    print(f"locked {path.parent.name}/{path.stem}: {payload['state']} {receipt['process_wall_s']:.3f}s", flush=True)
    return receipt


def best_pair(receipt: dict, batch, expected_mappings: list) -> list | None:
    payload = receipt["payload"]
    if payload["state"] in ("wall_timeout", "worker_failed"):
        return None
    result = payload["result"]
    if ((payload["state"], result["scene_id"], result["input_sha256"], result["N"], result["K"],
         result["confirmation_policy"], result["public_read_only"], result["private_not_mounted"],
         result["numeric_threads"], result["as_bytes"]) !=
            ("returned", batch.scene_id, batch.input_hash, 5, batch.k, "candidate_only", True, True, 1, ho.AS_BYTES)
            or not 0 < result["peak_rss_kib"] <= ho.AS_BYTES // 1024
            or not 0 <= result["elapsed_s"] <= receipt["process_wall_s"]):
        raise RuntimeError("Fit input, isolation or resource binding drift")
    fits = result["fits"]
    if [row["mapping_columns"] for row in fits] != expected_mappings:
        raise RuntimeError("Fixed candidate set changed")
    best = []
    for row in fits:
        starts, attempts = row["starts"], row["attempts"]
        expected_shared = receipt["request"]["shared_starts"]
        if (expected_shared is not None and [start["pose"] for start in starts] != expected_shared
                or len(attempts) > len(starts) or [a["start"] for a in attempts] != list(range(len(attempts)))
                or row["complete"] != (bool(starts) and len(starts) == len(attempts)
                                       and not row["seed_provenance"].get("timed_out", False)
                                       and all(a["complete"] for a in attempts))
                or row["best"] != ho.ranked_fit_rows(attempts)):
            raise RuntimeError("Seed, attempt or best-feasible ledger drift")
        for start in starts:
            ho.unpack_pose(start["pose"])
        pick = row["best"]
        if not row["complete"] or pick is None:
            return None
        replay = ho.inspect(observations_for_mapping(batch, row["mapping_columns"]), pick["pose"])
        if not replay["positive_depth"] or not close(replay["J"], pick["J"]):
            raise RuntimeError("Best feasible pose cannot replay")
        best.append(pick)
    return best if receipt["process_wall_s"] <= ho.WALL_S else None


def close(a, b) -> bool:
    return math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-8)


def verify_middle(batch, poses: list, mappings: list, cross: list) -> None:
    """Independently recompute the middle via tangent projection and 2-column LS."""
    for i, pose in enumerate(poses):
        r, t = ho.unpack_pose(pose)
        essential = np.cross(t, r.T).T
        for j, mapping in enumerate(mappings):
            squared, depths = [], []
            for a, bcol in enumerate(mapping):
                ua, ub = batch.bearing_a[1, a], batch.bearing_b[1, bcol]
                sa, sb = batch.sigma_a_rad[1, a], batch.sigma_b_rad[1, bcol]
                ea, etb = essential @ ua, essential.T @ ub
                var = sa**2 * np.linalg.norm(np.cross(ua, etb))**2 + sb**2 * np.linalg.norm(np.cross(ub, ea))**2
                squared.append(float((ub @ ea)**2 / max(var, ho.V_FLOOR)))
                ru = r @ ua
                if np.linalg.norm(np.cross(ru, ub)) > 1e-10:
                    depths.extend(np.linalg.lstsq(np.column_stack((ru, -ub)), -t, rcond=None)[0])
            score = cross[i][j]
            positive = len(depths) == 10 and min(depths) > 1e-9
            if not np.allclose(squared, np.square(score["whitened"]), rtol=1e-8, atol=1e-8) or (
                    not close(sum(squared), score["J"]) or bool(positive) != score["positive_depth"]):
                raise RuntimeError("Independent middle projection/depth replay disagrees")


def truth_columns(path: Path, view: dict, batch) -> list[int]:
    if geom.sha_file(path) != view["truth_sha256"]:
        raise RuntimeError("Private truth binding changed")
    truth = load(path)
    if truth["K"] != batch.k or truth["opaque_id"] != batch.scene_id:
        raise RuntimeError("Wrong private truth scene")
    a_ids, b_ids = (truth["tracklet_ids_by_target"][cam] for cam in ("A", "B"))
    return [batch.tracklet_ids_b.tolist().index(b_ids[a_ids.index(a)]) for a in batch.tracklet_ids_a.tolist()]


def mark_checks(family: str, truth_slot: int, endpoint: dict, middle: dict, joint: dict) -> dict:
    resolved = endpoint["complete"] and middle["complete"] and joint["complete"]
    k2 = endpoint["decision"]
    h = middle["decision"]
    checks = {"complete": resolved}
    if family in ("informative", "lowinfo"):
        checks["k2_keep_both"] = k2["state"] == "keep_both" and all(
            row["J"] <= ho.TIE_REL for row in endpoint["best"])
    if family == "informative":
        checks["middle_separates"] = h["index"] == truth_slot and all(
            decision["index"] == truth_slot for decision in middle.get("shared_pose_decisions", []))
    elif family == "lowinfo":
        checks["middle_keeps_both"] = h["state"] == "keep_both" and all(
            decision["state"] == "keep_both" for decision in middle.get("shared_pose_decisions", []))
    else:
        checks["correct_kept"] = k2["index"] == h["index"] == truth_slot
    return checks


def run(*, verify: bool) -> dict:
    reg = registration()
    reg_hash = seal(RUN / "registration.json", reg, verify)
    cases = reg["parents"]
    endpoints, k2_batches, k2_paths, endpoint_hashes = {}, {}, {}, {}
    for case in cases:
        family, view = case["family"], case["views"]["2"]
        case_dir = OLD / family / "k2"
        k2_paths[family], batch = read_source(case_dir / "public", view)
        k2_batches[family] = batch
        path = RUN / "endpoint_fits" / f"{family}.json"
        receipt = run_fit(path, case_dir, view, reg_hash, case["mappings"], verify=verify)
        best = best_pair(receipt, batch, case["mappings"])
        endpoints[family] = {"mappings": case["mappings"], "best": best or [], "complete": best is not None,
                             "receipt_sha256": geom.sha_file(path), "K": 2, "middle_read": False,
                             "decision": ho.winner(best or [])}
        endpoint_hashes[family] = seal(RUN / "endpoint_decisions" / f"{family}.json", endpoints[family], verify)
    ep_lock = seal(RUN / "endpoint_lock.json", {"registration_sha256": reg_hash, "endpoints": endpoint_hashes}, verify)

    k3_batches, middles, middle_hashes = {}, {}, {}
    for case in cases:
        family, view, mappings = case["family"], case["views"]["3"], case["mappings"]
        scene, batch = read_source(OLD / family / "k3/public", view)
        k3_batches[family] = batch
        k2_ep, k3_ep = endpoint_rows(k2_paths[family]), endpoint_rows(scene)
        if len(k2_ep) != 20 or k2_ep != k3_ep or (
                set(batch.times_a_s[:, 0]) != {0., .5, 1.} or
                any(not np.array_equal(getattr(batch, key), getattr(k2_batches[family], key))
                    for key in ("tracklet_ids_a", "tracklet_ids_b"))):
            raise RuntimeError("K=3 endpoints are not identical to the sealed K=2 inputs")
        best = endpoints[family]["best"]
        result = {"complete": False, "decision": ho.winner([])}
        if best:
            poses = [row["pose"] for row in best]
            result = ho.fixed_middle(batch, mappings, poses)
            verify_middle(batch, poses, mappings, result["cross_middle"])
            for i, row in enumerate(result["full_fixed"]):
                if not close(row["J"], best[i]["J"] + result["cross_middle"][i][i]["J"]):
                    raise RuntimeError("Fixed-pose objective did not decompose across epochs")
            result["complete"] = result["decision"]["state"] != "unresolved"
        middles[family] = {**result, "mappings": mappings, "K": 3, "candidate_only": True,
                           "input_sha256": batch.input_hash, "endpoint_lock_sha256": ep_lock,
                           "identical_endpoint_rows": len(k2_ep)}
        middle_hashes[family] = seal(RUN / "middle_scores" / f"{family}.json", middles[family], verify)
    mid_lock = seal(RUN / "middle_score_lock.json", {"endpoint_lock_sha256": ep_lock, "scores": middle_hashes}, verify)

    joints, joint_hashes = {}, {}
    for case in cases:
        family, view, mappings = case["family"], case["views"]["3"], case["mappings"]
        poses = [row["pose"] for row in endpoints[family]["best"]]
        best, fit_hash = None, None
        if poses:
            path = RUN / "joint_fits" / f"{family}.json"
            receipt = run_fit(path, OLD / family / "k3", view, reg_hash, mappings, verify=verify, shared_starts=poses)
            best = best_pair(receipt, k3_batches[family], mappings)
            fit_hash = geom.sha_file(path)
        joints[family] = {"mappings": mappings, "best": best or [], "complete": best is not None,
                          "receipt_sha256": fit_hash, "decision": ho.winner(best or []),
                          "middle_score_lock_sha256": mid_lock}
        joint_hashes[family] = seal(RUN / "joint_decisions" / f"{family}.json", joints[family], verify)
    joint_lock = seal(RUN / "joint_lock.json", {"middle_score_lock_sha256": mid_lock, "decisions": joint_hashes}, verify)

    private_scores, score_hashes = {}, {}
    for case in cases:
        family, mappings = case["family"], case["mappings"]
        truth2 = truth_columns(OLD / family / "k2/private/truth_pose.json", case["views"]["2"], k2_batches[family])
        truth3 = truth_columns(OLD / family / "k3/private/truth_pose.json", case["views"]["3"], k3_batches[family])
        if truth2 != truth3 or truth2 not in mappings:
            raise RuntimeError("Truth differs across K or outside the supplied control pair")
        slot = mappings.index(truth2)
        endpoint, mid, joint = endpoints[family], middles[family], joints[family]
        checks = mark_checks(family, slot, endpoint, mid, joint)
        score = {"scope": "presupplied artificial candidate pair", "truth_slot": slot, "truth_columns": truth2,
                 "checks": checks, "K2_endpoint": endpoint["decision"], "K3_heldout": mid["decision"],
                 "K3_joint": joint["decision"], "joint_lock_sha256": joint_lock,
                 "J_endpoint_by_slot": [row["J"] for row in endpoint["best"]],
                 "J_middle_cross_pose_by_mapping": [[item["J"] for item in row] for row in mid.get("cross_middle", [])],
                 "J_full_frozen_by_slot": [row["J"] for row in mid.get("full_fixed", [])],
                 "J_joint_by_slot": [row["J"] for row in joint["best"]]}
        private_scores[family] = score
        score_hashes[family] = seal(RUN / "private_scores" / f"{family}.json", score, verify)
    complete = all(row["checks"]["complete"] for row in private_scores.values())
    passed = all(all(row["checks"].values()) for row in private_scores.values())
    status = ("PASS_HELDOUT_MECHANISM_GATE" if passed else "STOP_HELDOUT_MECHANISM_GATE" if complete
              else "UNRESOLVED_HELDOUT_MECHANISM_GATE")
    summary = {"status": status, "registration_sha256": reg_hash, "endpoint_lock_sha256": ep_lock,
               "middle_score_lock_sha256": mid_lock, "joint_lock_sha256": joint_lock, "scores_sha256": score_hashes,
               "confirmation_policy": "candidate_only", "independent_development_samples": 0,
               "physical_fixture_count": len(cases), "scene_view_count": 2 * len(cases), "cases": private_scores}
    seal(RUN / "summary.json", summary, verify)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true")
    mode.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise RuntimeError(f"Use the shuangxing environment: {PYTHON}")
    if args.verify_only:
        if not (RUN / "summary.json").is_file():
            raise RuntimeError("No terminal summary to verify; resume the experiment first")
        summary = run(verify=True)
        print(f"Read-only replay (no fit workers): {summary['status']}", flush=True)
    else:
        with (RUN.parent / f".{RUN.name}.supervisor.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            RUN.mkdir(mode=0o700, exist_ok=args.resume)
            summary = run(verify=False)
            print(f"{summary['status']}: {RUN / 'summary.json'}", flush=True)
    return int(summary["status"].startswith("UNRESOLVED"))


if __name__ == "__main__":
    sys.exit(main())
