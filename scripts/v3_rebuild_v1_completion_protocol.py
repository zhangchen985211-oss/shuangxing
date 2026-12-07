"""Anonymous resource/receipt helpers shared by the probe and fresh comparison."""

from __future__ import annotations

import importlib.metadata
import json
import math
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

import run_v3_rebuild_v1_geometry_dev_20261125 as geom
from v3_rebuild_v1_completion import EXTRA_SLOTS, PARTIALS, RANK_RATIO_FLOOR

HERE = Path(__file__).resolve().parent
WORKER = HERE / "v3_rebuild_v1_completion_worker.py"
METHOD_SRC = HERE / "v3_rebuild_v1_completion.py"
AS_BYTES = 2**31
PUBLISH_RESERVE_S = 2.0


def load(path: Path):
    return json.loads(path.read_bytes())


def source_receipt(*paths: Path) -> dict:
    return {"dualstar": geom.source_hashes(),
            "other": {str(path.relative_to(geom.ROOT)): geom.sha_file(path)
                      for path in (Path(__file__).resolve(), WORKER, METHOD_SRC, Path(geom.__file__), *paths)},
            "distributions": {p: importlib.metadata.version(p) for p in
                              ("numpy", "scipy", "opencv-python-headless", "threadpoolctl")}}


def command(case_path: Path, request: dict) -> list[str]:
    # Reuse the mounted roots, private-file exclusion, and single-thread env
    # of the registered geometry worker, not its inline program or arguments.
    original = geom.worker_command(case_path, {})
    boundary = original.index("/runtime/bin/python")
    argv = original[:boundary]
    mount_index = argv.index("--remount-ro")
    for path in (WORKER, METHOD_SRC):
        argv[mount_index:mount_index] = ["--ro-bind", str(path), f"/app/{path.name}"]
    return argv + ["/usr/bin/prlimit", f"--as={AS_BYTES}:{AS_BYTES}", "--",
                   "/runtime/bin/python", "-B", f"/app/{WORKER.name}", json.dumps(request, sort_keys=True)]


def lock_worker(path: Path, case_path: Path, case: dict, role: str, request: dict,
                reg_hash: str, *, wall_s: float, verify_only: bool = False) -> dict:
    request_identity = {key: value for key, value in request.items() if key != "deadline"}
    identity = {"schema_version": "v3-completion-anonymous-lock-v1", "registration_sha256": reg_hash,
                "scene_id": case["opaque_id"], "role": role, "public_sha256": case["public_sha256"],
                "request": request_identity, "wall_limit_s": wall_s}
    if geom.public_hashes(case_path / "public") != case["public_sha256"]:
        raise RuntimeError("mounted public input drift")
    if path.is_file():
        row = load(path)
        if (any(row.get(key) != expected for key, expected in identity.items())
                or row["output_sha256"] != geom.sha_bytes(geom.canonical(row["payload"]))):
            raise RuntimeError(f"invalid existing anonymous lock: {path}")
        if set(row) != set(identity) | {"output_sha256", "payload", "result_fsync_wall_s"}:
            raise RuntimeError("unexpected anonymous lock field")
        return row
    if verify_only:
        raise RuntimeError(f"missing anonymous lock: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    absolute = started + wall_s
    try:
        argv = command(case_path, {**request_identity, "deadline": absolute - PUBLISH_RESERVE_S})
        process = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                 timeout=max(0., absolute - time.monotonic()))
    except subprocess.TimeoutExpired:
        payload = {"worker_state": "wall_timeout"}
    else:
        if process.returncode == 0 and not process.stderr.strip():
            payload = json.loads(process.stdout)
        else:
            payload = {"worker_state": "worker_failed", "exit_code": process.returncode,
                       "stderr": process.stderr[-1500:]}
    raw = geom.canonical(payload)
    # Include process startup, input/solver/serialization, and writing and
    # fsyncing the worker result. Atomic receipt/verification overhead is kept
    # out of this metric and is never used to rescale a numerical budget.
    with tempfile.TemporaryFile(dir=path.parent) as stream:
        stream.write(raw)
        stream.flush()
        import os
        os.fsync(stream.fileno())
        elapsed = time.monotonic() - started
    row = {**identity, "result_fsync_wall_s": elapsed, "output_sha256": geom.sha_bytes(raw), "payload": payload}
    geom.store(path, row)
    print(f"locked {role} {case['parent_id']}/k{case['K']} {payload['worker_state']} {elapsed:.3f}s", flush=True)
    return row


def returned(row: dict, case: dict) -> bool:
    payload = row["payload"]
    wall = row["result_fsync_wall_s"]
    if not math.isfinite(wall) or wall < 0.:
        raise RuntimeError("invalid timing receipt")
    if payload["worker_state"] != "returned":
        if payload["worker_state"] not in {"wall_timeout", "worker_failed"}:
            raise RuntimeError("unknown worker terminal state")
        return False
    if (payload["scene_id"], payload["input_sha256"], payload["N"], payload["K"], payload["core_reasons"]) != (
            case["opaque_id"], case["input_sha256"], 5, case["K"], []):
        raise RuntimeError("isolated worker input binding mismatch")
    resources = payload["resources"]
    if (payload["isolation"] != {"public_read_only": True, "private_not_mounted": True}
            or resources["as_bytes"] != AS_BYTES or resources["numeric_threads"] != 1
            or not 0 < resources["peak_rss_kib"] <= AS_BYTES // 1024
            or not 0. <= payload["algorithm_elapsed_s"] <= wall):
        raise RuntimeError("isolated worker resource binding mismatch")
    return True


def replay(batch, row: dict) -> None:
    pose = row["pose"]
    rotation, translation = np.asarray(pose["R"]), np.asarray(pose["t"])
    if (rotation.shape != (3, 3) or translation.shape != (3,) or not np.all(np.isfinite(rotation))
            or not np.all(np.isfinite(translation)) or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-9)
            or not math.isclose(float(np.linalg.det(rotation)), 1., abs_tol=1e-9)
            or not math.isclose(float(np.linalg.norm(translation)), 1., abs_tol=1e-9)):
        raise RuntimeError("invalid pose in witness")
    check = geom.replay_pose(batch, tuple(row["mapping_columns"]), pose, geom.PRODUCTION["v_floor"])
    if not check["positive_depth"] or not math.isclose(check["J"], row["J"], abs_tol=1e-8, rel_tol=1e-8):
        raise RuntimeError("positive-depth or J replay disagrees")


def validate_proposal(proposal: dict, batch, base: set[tuple[int, ...]]) -> list[tuple[int, ...]]:
    rows = proposal["selected"]
    if proposal["status"] == "timeout":
        if rows or not 0 <= proposal["partials_started"] <= len(PARTIALS):
            raise RuntimeError("timed-out proposal leaked partial selection")
        return []
    if (proposal["status"] != "complete" or proposal["partials_started"] != len(PARTIALS)
            or proposal["five_point_calls"] + proposal["rank_deficient"] != len(PARTIALS)
            or not 0 <= proposal["unique_novel"] <= proposal["unique_witnessed"] <= len(geom.ALL_MAPPINGS)
            or len(rows) != min(EXTRA_SLOTS, proposal["unique_novel"])):
        raise RuntimeError("proposal completion ledger mismatch")
    mappings = [tuple(row["mapping_columns"]) for row in rows]
    if len(set(mappings)) != len(mappings) or not set(mappings) <= geom.ALL_MAPPINGS or set(mappings) & base:
        raise RuntimeError("proposal overlaps baseline, is duplicated, or is not a bijection")
    order = [(row["J"], mapping) for row, mapping in zip(rows, mappings, strict=True)]
    if order != sorted(order):
        raise RuntimeError("proposal output order changed")
    for row, mapping in zip(rows, mappings, strict=True):
        ac, bc = tuple(row["partial_a"]), tuple(row["partial_b"])
        subset = tuple(row["seed_rows"])
        if ((ac, bc) not in PARTIALS or tuple(mapping[a] for a in ac) != bc or len(subset) != 5
                or tuple(sorted(set(subset))) != subset or not set(subset) <= set(range(6))
                or not RANK_RATIO_FLOOR < row["seed_rank_ratio"] <= 1.):
            raise RuntimeError("unreplayable partial hypothesis provenance")
        replay(batch, row)
    return mappings
