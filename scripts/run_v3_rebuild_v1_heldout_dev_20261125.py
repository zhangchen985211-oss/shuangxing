#!/usr/bin/env python3
"""Register, run, resume and read-only verify the N=5 held-out selection study."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np

import run_v3_rebuild_v1_geometry_dev_20261125 as geom
import run_v3_rebuild_v1_completion_dev_20261125 as completion
import run_v3_rebuild_v1_selective_dev_20261125 as prior
import run_v3_rebuild_v1_heldout_mechanism_20261125 as mechanism
import v3_rebuild_v1_completion_protocol as protocol
import v3_rebuild_v1_heldout as ho
import v3_rebuild_v1_heldout_dev_worker as mid
import v3_rebuild_v1_selective as policy

ROOT = geom.ROOT
RUN = ROOT / "runs/20261125_v3_rebuild_v1_heldout_dev_v1"
PLAN = ROOT / "docs/archive/技术实施方案_从零实现_完整版_20261117_v1.62.md"
SPEC = ROOT / "docs/审查附件/v3_rebuild_v1留出终选独立开发预登记_v1.0.md"
LAUNCHER = Path(__file__).with_name("run_v3_rebuild_v1_heldout_dev_screen_20261125.sh").resolve()
WALL_S = 30.0
PARALLEL = 3
FIRST_SEED = 202611254401
STAGES = completion.STAGES
ARMS = ("endpoint", "heldout", "full_completion", "g0")
load = protocol.load
seal = prior.seal


def specs() -> list[dict]:
    parents = []
    for j, stage in enumerate(STAGES):
        for i in range(4):
            seed = FIRST_SEED + 4*j + i
            rng = geom.rng(seed, "heldout-dev-v1-physics")
            speed = .22 if stage == "motion_rotation" else .14
            xy = rng.uniform(-.73, .73, size=(5, 2))
            z = rng.uniform(5.7, 9., size=5)
            v = rng.uniform(-speed, speed, size=(5, 3))
            if stage == "clustered":
                xy[:3] = rng.uniform(-.30, .30, size=2) + rng.uniform(-.12, .12, size=(3, 2))
                z[:3] = rng.uniform(6., 7.4) + rng.uniform(-.25, .25, size=3)
                v[:3] *= .55
            separation = (.075, .15) if stage == "low_parallax" else (.27, .45)
            yaw = (.115, .16) if stage == "motion_rotation" else (.025, .09)
            direction = int(rng.choice((-1, 1)))
            row = {"parent_id": f"hdev_{stage}_{i:02d}", "stage": stage, "seed": seed,
                   "sigma_rad": 4e-4 if stage == "high_noise" else 2e-4,
                   "C_B": [direction * float(rng.uniform(*separation)), float(rng.uniform(-.065, .065)),
                           float(rng.uniform(-.035, .035))],
                   "yaw_rad": direction * float(rng.uniform(*yaw)),
                   "X0": np.column_stack((xy, z)).tolist(), "V": v.tolist()}
            parents.append({**row, "signature": geom.parent_signature(row)})
    return parents


def input_history() -> dict:
    sigs, seeds, files = prior.history()
    reg, gen, manifest = (prior.RUN / p for p in ("registration.json", "generation_lock.json", "dataset/manifest.json"))
    old, locked, seen = map(load, (reg, gen, manifest))
    reg_sha = geom.sha_file(reg)
    roster = {(p["parent_id"], k, p["signature"]) for p in old["parents"] for k in (2, 3)}
    entries = seen["cases"]
    if (locked["registration_sha256"] != reg_sha or seen["registration_sha256"] != reg_sha
            or locked["manifest_sha256"] != geom.sha_file(manifest)
            or len(entries) != 40 or len(roster) != 40
            or {(p["parent_id"], p["K"], p["parent_signature"]) for p in entries} != roster):
        raise RuntimeError("selective parent roster or generation lock changed")
    sigs.update(p["signature"] for p in old["parents"])
    seeds.update(p["seed"] for p in old["parents"])
    files.update({str(p.relative_to(ROOT)): geom.sha_file(p) for p in (reg, gen, manifest)})
    return {"signatures": sorted(sigs), "seeds": sorted(seeds), "files": files}


def registration() -> dict:
    gate_path = mechanism.RUN / "summary.json"
    gate = load(gate_path)
    if (gate["status"], gate["confirmation_policy"], gate["independent_development_samples"]) != (
            "PASS_HELDOUT_MECHANISM_GATE", "candidate_only", 0):
        raise RuntimeError("held-out artificial mechanism gate not passed")
    upstream = {"summary.json": geom.sha_file(gate_path)}
    for name, key in (("registration", "registration"), ("endpoint_lock", "endpoint_lock"),
                      ("middle_score_lock", "middle_score_lock"), ("joint_lock", "joint_lock")):
        path = mechanism.RUN / f"{name}.json"
        upstream[path.name] = geom.sha_file(path)
        if upstream[path.name] != gate[f"{key}_sha256"]:
            raise RuntimeError(f"held-out mechanism receipt drift: {path}")
    history = input_history()
    parents = specs()
    sigs = {p["signature"] for p in parents}
    seeds = {p["seed"] for p in parents}
    if (len(parents) != 20 or len(sigs) != 20 or len(seeds) != 20
            or sigs.intersection(history["signatures"]) or seeds.intersection(history["seeds"])):
        raise RuntimeError("duplicate physical parents or seeds")
    paths = [Path(m.__file__).resolve() for m in (completion, prior, mechanism, ho, mid, policy)]
    return {"schema_version": "v3-heldout-dev-registration-v1", "run_id": RUN.name, "date": "2026-11-25",
            "role": "development_only", "N": 5, "K": [2, 3], "parents": parents,
            "known_history": history, "mechanism_gate": upstream,
            "requests": {name: completion.request(name) for name in ("completion", "g0")},
            "rule": {"id": "own_pose_middle_strict_order", "tie_rel": ho.TIE_REL,
                     "both_positive_depth": True, "fallback": "endpoint_top1", "calibration": None,
                     "confirmation_policy": "candidate_only"},
            "resources": {"wall_s": WALL_S, "publish_reserve_s": protocol.PUBLISH_RESERVE_S,
                          "address_space_bytes": protocol.AS_BYTES, "threads": 1, "parallel": PARALLEL,
                          "after_terminal_retries": 0, "metric": "sum_stage_input_to_result_fsync"},
            "sources": protocol.source_receipt(Path(__file__).resolve(), *paths, PLAN, SPEC, LAUNCHER),
            "python": {"path": str(geom.PYTHON), "version": sys.version.split()[0]}}


def stage_command(case_path: Path, request: dict) -> list[str]:
    if request["mode"] != "midpoint":
        return protocol.command(case_path, request)
    original = geom.worker_command(case_path, {})
    argv = original[:original.index("/runtime/bin/python")]
    idx = argv.index("--remount-ro")
    for path in (Path(mid.__file__).resolve(), Path(ho.__file__).resolve()):
        argv[idx:idx] = ["--ro-bind", str(path), f"/app/{path.name}"]
    return argv + ["/usr/bin/prlimit", f"--as={protocol.AS_BYTES}:{protocol.AS_BYTES}", "--",
                   "/runtime/bin/python", "-B", f"/app/{Path(mid.__file__).name}", json.dumps(request, sort_keys=True)]


def worker_payload(case_path: Path, request: dict, absolute: float) -> dict:
    if absolute - time.monotonic() <= protocol.PUBLISH_RESERVE_S:
        return {"worker_state": "wall_timeout", "reason": "no_remaining_publish_reserve"}
    argv = stage_command(case_path, {**request, "deadline": absolute - protocol.PUBLISH_RESERVE_S})
    try:
        p = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True,
                           timeout=max(0., absolute - time.monotonic()))
    except subprocess.TimeoutExpired:
        return {"worker_state": "wall_timeout", "reason": "process_deadline"}
    except OSError as exc:
        return {"worker_state": "worker_failed", "reason": str(exc)}
    if p.returncode or p.stderr.strip():
        return {"worker_state": "worker_failed", "exit_code": p.returncode,
                "stderr": p.stderr[-1500:].decode(errors="replace")}
    try:
        payload = json.loads(p.stdout)
        if not isinstance(payload, dict) or payload.get("worker_state") != "returned":
            raise ValueError("unexpected terminal payload")
        geom.canonical(payload)
    except (ValueError, RecursionError):
        return {"worker_state": "worker_failed", "reason": "malformed worker output"}
    return payload


def run_stage(case: dict, dataset: Path, role: str, request: dict, reg_sha: str, limit: float, *, sealed: bool):
    path = RUN / "anonymous" / case["opaque_id"] / f"{role}.json"
    identity = {"schema_version": "v3-heldout-dev-stage-v1", "registration_sha256": reg_sha,
                "opaque": case["opaque_id"], "role": role, "request": request,
                "public_sha256": case["public_sha256"], "wall_limit_s": limit}
    started = time.monotonic()
    case_path = geom.case_path(dataset, case)
    if geom.public_hashes(case_path / "public") != identity["public_sha256"]:
        raise RuntimeError("public mount hash drift")
    existing = path.exists()
    if sealed or existing:
        receipt = load(path)
        if (set(receipt) != set(identity) | {"payload", "output_sha256", "result_fsync_wall_s"}
                or any(receipt[key] != val for key, val in identity.items())
                or receipt["output_sha256"] != geom.sha_bytes(geom.canonical(receipt["payload"]))):
            raise RuntimeError(f"stage receipt drift: {path}")
    else:
        payload = worker_payload(case_path, request, started + limit)
        raw = geom.canonical(payload)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=path.parent) as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
            wall = time.monotonic() - started
        receipt = {**identity, "payload": payload, "output_sha256": geom.sha_bytes(raw),
                   "result_fsync_wall_s": wall}
    sha = seal(path, receipt, verify=sealed or existing)
    if not existing:
        print(f"locked {case['parent_id']}/k{case['K']} {role}: {receipt['payload']['worker_state']} "
              f"{receipt['result_fsync_wall_s']:.3f}s", flush=True)
    return receipt, sha


def resource_view(receipt: dict, case: dict) -> dict:
    ok = protocol.returned(receipt, case)  # Validates measured elapsed, public isolation and AS limit.
    payload, wall = receipt["payload"], receipt["result_fsync_wall_s"]
    return {"status": "wall_budget_overrun" if wall > receipt["wall_limit_s"] else payload["worker_state"],
            "wall_s": wall, "peak_rss_kib": payload["resources"]["peak_rss_kib"] if ok else None}


def solver_view(receipt: dict, case: dict, batch, name: str) -> dict:
    resources = resource_view(receipt, case)
    payload = receipt["payload"]
    top, pool, feasible = [], set(), set()
    if payload["worker_state"] == "returned":
        solver = payload["solver"]
        if name == "completion":
            checked = completion.check_completion(solver, batch)
            top = solver["top_candidates"]
        else:
            checked = completion.check_g0(solver, "g0", batch)
            top = checked["top"]
        pool = checked["pool"]
        ranked = completion.best_from_ledger(checked["fit"])
        feasible = {m for _, m in ranked}
        if not set(pool) <= geom.ALL_MAPPINGS or not feasible <= set(pool):
            raise RuntimeError("invalid coverage ledger")
        if checked["complete"] and [(r["J"], tuple(r["mapping_columns"])) for r in top] != ranked[:2]:
            raise RuntimeError("natural top two disagrees with completed fit ledger")
        if resources["status"] == "returned" and not checked["complete"]:
            resources["status"] = "solver_timeout" if checked["timed_out"] else "fit_incomplete"
    top = [{key: row[key] for key in ("mapping_columns", "pose", "J")} for row in top]
    return {"top": top, "pool": [list(m) for m in sorted(pool)], "feasible": [list(m) for m in sorted(feasible)],
            "chosen": top[0]["mapping_columns"] if top and resources["status"] == "returned" else [],
            "resource": resources}


def heldout_view(endpoint: dict, middle: dict | None, case: dict, batch, ep_sha: str) -> tuple[dict, dict]:
    top = endpoint["top"]
    resource = endpoint["resource"].copy()
    scores = None
    if middle is not None:
        mr = resource_view(middle, case)
        resource["wall_s"] += mr["wall_s"]
        resource["peak_rss_kib"] = max(x for x in (mr["peak_rss_kib"], resource["peak_rss_kib"]) if x is not None)
        resource["status"] = "wall_budget_overrun" if resource["wall_s"] > WALL_S else mr["status"]
        if middle["payload"]["worker_state"] == "returned":
            payload = middle["payload"]
            scores = payload["scores"]
            if (payload["endpoint_lock_sha256"] != ep_sha
                    or [s["mapping_columns"] for s in scores] != [r["mapping_columns"] for r in top]):
                raise RuntimeError("midpoint handoff changed frozen candidate slots")
            for row, score in zip(top, scores, strict=True):
                mechanism.verify_middle(batch, [row["pose"]], [row["mapping_columns"]], [[score]])
                # Replay full feasibility and the identity J_full_fixed = J_endpoint + J_mid.
                full = geom.replay_pose(batch, tuple(row["mapping_columns"]), row["pose"], ho.V_FLOOR)
                if (not math.isclose(full["J"], row["J"] + score["J"], rel_tol=1e-8, abs_tol=1e-8)
                        or full["positive_depth"] != score["positive_depth"]):
                    raise RuntimeError("frozen-window objective or depth did not decompose")
    if case["K"] == 2:
        if middle is not None:
            raise RuntimeError("K=2 read an extra observation")
        choice, code = endpoint["chosen"], "k2_unchanged"
    else:
        choice, code = mid.select(top, scores, failed=resource["status"] != "returned")
    return {**endpoint, "chosen": choice, "resource": resource}, {
        "reason": code, "scores": scores,
        "midpoint_wall_s": middle["result_fsync_wall_s"] if middle else None}


def preexisting_chain(verify: bool) -> None:
    stages = ("registration.json", "dataset/manifest.json", "public_manifest.json", "generation_lock.json",
              "anonymous", "endpoint_lock.json", "prediction_lock.json", "scores", "summary.json")
    found = [p for p in stages if (RUN / p).exists()]
    if verify and tuple(found) != stages or found != list(stages[:len(found)]):
        raise RuntimeError(f"missing stage before a sealed downstream artifact: {found}")


def score_row(case: dict, stage: str, truth: list[int], prediction: dict, pred_sha: str) -> dict:
    arms = {}
    for name, arm in prediction["arms"].items():
        cover = {"in_pool": truth in arm["pool"], "in_feasible_pool": truth in arm["feasible"],
                 "in_top2": any(row["mapping_columns"] == truth for row in arm["top"])}
        score = policy.quality(arm["chosen"], truth)
        outcome = ("execution_failure" if arm["resource"]["status"] != "returned" else
                   "correct" if score["full_correct"] else "pool_miss" if not cover["in_pool"] else
                   "truth_fit_infeasible" if not cover["in_feasible_pool"] else
                   "truth_outside_top2" if not cover["in_top2"] else "top2_wrong_selection")
        arms[name] = {**cover, **score, "resource": arm["resource"], "outcome": outcome, "chosen": arm["chosen"]}
    return {"parent_id": case["parent_id"], "physical_signature": case["parent_signature"],
            "K": case["K"], "stage": stage, "truth": truth, "prediction_sha256": pred_sha,
            "truth_sha256": case["truth_sha256"], "arms": arms, "middle": prediction["middle"]}


def paired(rows: list[dict], left: str, right: str) -> dict:
    rescue, regress, change = [], [], []
    for row in rows:
        a, b = (row["arms"][name] for name in (left, right))
        key = f"{row['parent_id']}/k{row['K']}"
        if a["chosen"] != b["chosen"]:
            change.append(key)
        if not a["full_correct"] and b["full_correct"]:
            rescue.append(key)
        if a["full_correct"] and not b["full_correct"]:
            regress.append(key)
    return {"rescues": rescue, "regressions": regress, "changes": change, "net_full_correct": len(rescue)-len(regress)}


def summarize(rows: list[dict]) -> dict:
    results = {}
    for name in ARMS:
        arms = [r["arms"][name] for r in rows]
        times = sorted(a["resource"]["wall_s"] for a in arms)
        rss = [a["resource"]["peak_rss_kib"] for a in arms if a["resource"]["peak_rss_kib"] is not None]
        results[name] = {field: sum(a[field] for a in arms) for field in (
            "in_pool", "in_feasible_pool", "in_top2", "committed", "wrong", "rejected", "full_correct", "tp", "fp", "fn")}
        results[name].update(outcomes=dict(Counter(a["outcome"] for a in arms)),
                             resource_states=dict(Counter(a["resource"]["status"] for a in arms)),
                             median_wall_s=statistics.median(times), p95_wall_s=times[math.ceil(.95*len(times))-1],
                             max_wall_s=max(times), max_peak_rss_kib=max(rss, default=None))
    return {"denominator": len(rows), "parents": len({r["physical_signature"] for r in rows}),
            "arms": results, "midpoint_reasons": dict(Counter(r["middle"]["reason"] for r in rows)),
            "heldout_vs_endpoint": paired(rows, "endpoint", "heldout"),
            "heldout_vs_full_completion": paired(rows, "full_completion", "heldout")}


def verdict(by_k: dict) -> dict:
    ep_cmp = by_k["3"]["heldout_vs_endpoint"]
    checks = {"k2_unchanged": not by_k["2"]["heldout_vs_endpoint"]["changes"],
              "net_full_correct_positive": ep_cmp["net_full_correct"] > 0,
              "zero_original_correct_regressions": not ep_cmp["regressions"],
              "all_arms_within_resources_and_complete": all(
                  a["resource_states"] == {"returned": group["denominator"]}
                  for group in by_k.values() for a in group["arms"].values())}
    keep = all(checks.values())
    full_net = by_k["3"]["heldout_vs_full_completion"]["net_full_correct"]
    return {"status": "PASS_HELDOUT_DEV" if keep else "STOP_HELDOUT_DEV", "checks": checks,
            "reconsider_scale_on_new_registration": keep and full_net >= 0,
            "formal_promotion": False}


def execute(mode: str) -> dict:
    verify = mode == "verify"
    reg = registration()
    if mode in ("register", "initial"):
        RUN.mkdir(mode=0o700)
    preexisting_chain(verify)
    reg_sha = seal(RUN / "registration.json", reg, verify=mode in ("resume", "verify"))
    if mode == "register":
        return {"status": "HELDOUT_DEV_REGISTERED", "sha256": reg_sha, "physical_parents": len(reg["parents"])}
    print(f"registration {reg_sha}, mode={mode}; 20 physics parents, K=2/3", flush=True)
    # Reuse the generator's staging and manifest checks with the new registered roster.
    dataset = RUN / "dataset"
    if not dataset.exists():
        with tempfile.TemporaryDirectory(dir=RUN, prefix=".generate-") as tmp:
            stage = Path(tmp) / "dataset"
            stage.mkdir(mode=0o700)
            cases = [geom.make_case(stage, p, k) for p in reg["parents"] for k in (2, 3)]
            geom.store(stage / "manifest.json", {"registration_sha256": reg_sha, "cases": cases})
            stage.rename(dataset)
    manifest_path = dataset / "manifest.json"
    manifest = load(manifest_path)
    cases = manifest["cases"]
    expected = [(p["parent_id"], k, geom.opaque_id(p["parent_id"], k), p["signature"])
                for p in reg["parents"] for k in (2, 3)]
    if (manifest["registration_sha256"] != reg_sha or len({c["opaque_id"] for c in cases}) != len(expected)
            or [(c["parent_id"], c["K"], c["opaque_id"], c["parent_signature"]) for c in cases] != expected):
        raise RuntimeError("generated roster drift")
    pub_sha = seal(RUN / "public_manifest.json", {"cases": {c["opaque_id"]: c["public_sha256"] for c in cases},
                                                 "registration_sha256": reg_sha}, verify=verify)
    gen_sha = seal(RUN / "generation_lock.json", {"manifest_sha256": geom.sha_file(manifest_path),
                 "public_manifest_sha256": pub_sha, "registration_sha256": reg_sha}, verify=verify)
    batch = completion.read_public(dataset, cases)
    k2 = [c for c in cases if c["K"] == 2]
    ep_sealed = verify or (RUN / "endpoint_lock.json").exists()
    pred_sealed = verify or (RUN / "prediction_lock.json").exists()
    scores_sealed = verify or (RUN / "summary.json").exists()

    def endpoint(case):
        rec, sha = run_stage(case, dataset, "endpoint", reg["requests"]["completion"], reg_sha, WALL_S, sealed=ep_sealed)
        return case["parent_id"], (case["opaque_id"], solver_view(rec, case, batch[case["opaque_id"]], "completion"), sha)

    with ThreadPoolExecutor(max_workers=PARALLEL) as pool:
        endpoints = dict(pool.map(endpoint, k2))
    ep_sha = seal(RUN / "endpoint_lock.json", {"generation_lock_sha256": gen_sha, "registration_sha256": reg_sha,
                  "endpoint_receipts": {o: sha for o, _, sha in endpoints.values()}}, verify=verify)
    print(f"endpoint lock {ep_sha}: {len(endpoints)} K=2 receipts; opening K=3 workers now", flush=True)

    def finish(item):
        index, case = item
        opaque, parent = case["opaque_id"], case["parent_id"]
        ep_opaque, ep, ep_case_sha = endpoints[parent]
        middle, mids = None, None
        full = ep
        hashes = {f"{ep_opaque}/endpoint": ep_case_sha}
        roles = ["g0", "full_completion", "midpoint"] if case["K"] == 3 else ["g0"]
        offset = index % len(roles)
        for role in roles[offset:] + roles[:offset]:
            if role == "midpoint":
                if len(ep["top"]) < 2 or ep["resource"]["status"] != "returned":
                    continue
                request = {"mode": "midpoint", "endpoint_lock_sha256": ep_sha,
                           "candidates": [{key: r[key] for key in ("mapping_columns", "pose")} for r in ep["top"]]}
                middle, sha = run_stage(case, dataset, role, request, reg_sha,
                                        WALL_S - ep["resource"]["wall_s"], sealed=pred_sealed)
                hashes[f"{opaque}/{role}"] = sha
            else:
                name = "g0" if role == "g0" else "completion"
                rec, sha = run_stage(case, dataset, role, reg["requests"][name], reg_sha, WALL_S, sealed=pred_sealed)
                hashes[f"{opaque}/{role}"] = sha
                view = solver_view(rec, case, batch[opaque], name)
                if role == "g0":
                    g0 = view
                else:
                    full = view
        held, mids = heldout_view(ep, middle, case, batch[opaque], ep_sha)
        return opaque, {"K": case["K"], "input_sha256": case["input_sha256"], "confirmation_policy": "candidate_only",
                        "arms": {"endpoint": ep, "heldout": held, "full_completion": full, "g0": g0},
                        "middle": mids, "anonymous_receipts": hashes}

    with ThreadPoolExecutor(max_workers=PARALLEL) as pool:
        pred = dict(pool.map(finish, enumerate(cases)))
    if registration() != reg or geom.sha_file(manifest_path) != load(RUN / "generation_lock.json")["manifest_sha256"]:
        raise RuntimeError("sources or generation lock drift during execution")
    completion.read_public(dataset, cases)
    indexed = {key: sha for row in pred.values() for key, sha in row["anonymous_receipts"].items()}
    actual = {str(p.relative_to(RUN / "anonymous").with_suffix("")): geom.sha_file(p)
              for p in (RUN / "anonymous").glob("*/*.json")}
    if indexed != actual:
        raise RuntimeError("anonymous end-of-run receipt inventory changed")
    pred_sha = seal(RUN / "prediction_lock.json", {"endpoint_lock_sha256": ep_sha, "generation_lock_sha256": gen_sha,
                    "registration_sha256": reg_sha, "predictions": pred}, verify=verify)
    print(f"sealed all predictions {pred_sha}: {len(indexed)} worker receipts; opening private truth now", flush=True)
    truth = {c["opaque_id"]: prior.read_truth(dataset, c, batch[c["opaque_id"]]) for c in cases}
    k2_truth = {c["parent_id"]: truth[c["opaque_id"]] for c in k2}
    stage_by_parent = {p["parent_id"]: p["stage"] for p in reg["parents"]}
    rows, hashes = [], {}
    for case in cases:
        parent, opaque, k = case["parent_id"], case["opaque_id"], case["K"]
        if k2_truth[parent] != truth[opaque]:
            raise RuntimeError("K pairing changed private mapping")
        row = score_row(case, stage_by_parent[parent], truth[opaque], pred[opaque], pred_sha)
        rows.append(row)
        hashes[f"{parent}/k{k}"] = seal(RUN / "scores" / parent / f"k{k}.json", row, verify=scores_sealed)
    by_k = {str(k): summarize([r for r in rows if r["K"] == k]) for k in (2, 3)}
    gate = verdict(by_k)
    summary = {"status": gate["status"], "gate": gate, "registration_sha256": reg_sha, "generation_lock_sha256": gen_sha,
               "endpoint_lock_sha256": ep_sha, "prediction_lock_sha256": pred_sha, "confirmation_policy": "candidate_only",
               "physical_parents": len(endpoints), "prediction_cases": len(pred), "worker_receipts": len(indexed),
               "score_sha256": hashes, "by_K": by_k,
               "by_parent": {parent: summarize([r for r in rows if r["parent_id"] == parent]) for parent in endpoints},
               "by_stage_K": {stage: {str(k): summarize([r for r in rows if r["stage"] == stage and r["K"] == k])
                                      for k in (2, 3)} for stage in STAGES}}
    seal(RUN / "summary.json", summary, verify=verify)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for opt in ("register-only", "resume", "verify-only"):
        mode.add_argument(f"--{opt}", action="store_true")
    args = parser.parse_args()
    if Path(sys.executable).resolve() != geom.PYTHON.resolve():
        raise RuntimeError("use the existing shuangxing environment")
    if not (args.register_only or args.verify_only or os.environ.get("STY")):
        raise RuntimeError("run the development batch in GNU screen")
    mutex = RUN.parent / f".{RUN.name}.supervisor.lock"
    with mutex.open("r" if args.verify_only else "a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = execute("verify" if args.verify_only else "resume" if args.resume else
                         "register" if args.register_only else "initial")
    if args.verify_only:
        print("read-only replay: no worker subprocesses", flush=True)
    print(json.dumps({k: v for k, v in result.items() if k not in {"by_parent", "by_stage_K", "score_sha256"}},
                     ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
