#!/usr/bin/env python3
"""Pre-register, generate, run and score the first independent N=5 geometry dev."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import fcntl
import hashlib
import importlib.metadata
import itertools
import json
import math
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "dualstar_assoc"
PLAN = ROOT / "docs/archive/技术实施方案_从零实现_完整版_20261117_v1.58.md"
SPEC = ROOT / "docs/审查附件/v3_rebuild_v1_geometry_dev预登记修订_v1.1.md"
RUN_ID = "20261125_v3_rebuild_v1_geometry_dev_v2"
RUN_ROOT = ROOT / "runs" / RUN_ID
PYTHON = Path("/home/ps/anaconda3/envs/shuangxing/bin/python")
VERSION = "v3_rebuild_v1"
ROLE = "geometry_dev"
N = 5
FOV_HALF_DEG = 20.0
TIMES = (0.0, 0.5, 1.0)
ORDERED_A = (17, 46, 71, 108, 149)
ORDERED_B = (1023, 1041, 1079, 1093, 1129)
PUBLIC_META = {"schema_version": "v3.2", "fov_half_deg": FOV_HALF_DEG, "window_s": 1.0, "note": ""}
PARALLEL_WORKERS = 4
ALL_MAPPINGS = frozenset(itertools.permutations(range(N)))
REPLAY_TOLERANCE = 1e-8
sys.path.insert(0, str(PACKAGE))

PRODUCTION = {
    "mode": "beam", "seed": 2026112503, "budget_s": 30.0,
    "beam_width": 4, "five_point_subsets": 1, "max_nfev": 60,
    "seed_family": "v3_rebuild_v1_geometry_dev_production_v1",
    "v_floor": 1e-24, "ftol": 1e-10, "xtol": 1e-10, "gtol": 1e-10,
}
FULL_DISCRETE_SAME_FIT = {
    "mode": "exhaustive", "seed": 2026112503, "budget_s": 120.0,
    "beam_width": 120, "five_point_subsets": 1, "max_nfev": 60,
    "seed_family": "v3_rebuild_v1_geometry_dev_production_v1",
    "v_floor": 1e-24, "ftol": 1e-10, "xtol": 1e-10, "gtol": 1e-10,
}
HIGH_REFERENCE = {
    "mode": "exhaustive", "seed": 2026112504, "budget_s": 180.0,
    "beam_width": 120, "five_point_subsets": 2, "max_nfev": 200,
    "seed_family": "v3_rebuild_v1_geometry_dev_reference_v1",
    "v_floor": 1e-24, "ftol": 1e-10, "xtol": 1e-10, "gtol": 1e-10,
}
WORKER_TIMEOUT = {"production": 50.0, "full_discrete_same_fit": 150.0, "high_reference": 220.0}
SOLVER_ROLES = {"production": PRODUCTION, "full_discrete_same_fit": FULL_DISCRETE_SAME_FIT,
                "high_reference": HIGH_REFERENCE}
# Keep all five conditions unchanged. The nominal and high-noise conditions
# share physical geometry and form one statistical block, not two families.
PARENT_SPECS: tuple[dict[str, Any], ...] = (
    {
        "parent_id": "p00_nominal", "seed": 202611251001, "sigma_rad": 2e-4,
        "C_B": [0.35, -0.04, 0.02], "yaw_rad": 0.08,
        "X0": [[-0.82, -0.45, 4.8], [0.42, -0.88, 6.2], [1.08, 0.61, 7.5],
               [-0.56, 1.08, 8.8], [0.67, -0.13, 5.7]],
        "V": [[0.16, 0.10, 0.05], [-0.11, 0.19, -0.07], [0.04, -0.13, -0.10],
              [0.22, 0.04, 0.12], [-0.07, -0.21, 0.03]],
    },
    {
        "parent_id": "p01_low_parallax", "seed": 202611251002, "sigma_rad": 2e-4,
        "C_B": [0.14, 0.01, 0.01], "yaw_rad": 0.045,
        "X0": [[-0.90, -0.40, 5.1], [0.45, -0.84, 6.4], [1.02, 0.55, 7.6],
               [-0.52, 1.00, 8.6], [0.64, -0.10, 5.9]],
        "V": [[0.13, 0.08, 0.04], [-0.10, 0.16, -0.06], [0.03, -0.11, -0.08],
              [0.18, 0.03, 0.10], [-0.06, -0.17, 0.02]],
    },
    {
        "parent_id": "p02_high_noise", "seed": 202611251003, "sigma_rad": 4e-4,
        "C_B": [0.35, -0.04, 0.02], "yaw_rad": 0.08,
        "X0": [[-0.82, -0.45, 4.8], [0.42, -0.88, 6.2], [1.08, 0.61, 7.5],
               [-0.56, 1.08, 8.8], [0.67, -0.13, 5.7]],
        "V": [[0.16, 0.10, 0.05], [-0.11, 0.19, -0.07], [0.04, -0.13, -0.10],
              [0.22, 0.04, 0.12], [-0.07, -0.21, 0.03]],
    },
    {
        "parent_id": "p03_clustered", "seed": 202611251004, "sigma_rad": 2e-4,
        "C_B": [0.35, -0.04, 0.02], "yaw_rad": 0.08,
        "X0": [[-0.18, -0.16, 5.8], [0.02, -0.04, 5.95], [0.19, 0.12, 6.1],
               [-0.80, 0.92, 8.0], [0.72, -0.82, 7.2]],
        "V": [[0.10, 0.05, 0.03], [-0.08, 0.09, -0.02], [0.07, -0.06, -0.04],
              [0.20, 0.03, 0.08], [-0.05, -0.18, 0.02]],
    },
    {
        "parent_id": "p04_motion_rotation", "seed": 202611251005, "sigma_rad": 2e-4,
        "C_B": [0.42, -0.06, 0.03], "yaw_rad": 0.16,
        "X0": [[-0.78, -0.38, 4.9], [0.40, -0.82, 6.0], [1.00, 0.58, 7.3],
               [-0.52, 1.00, 8.4], [0.62, -0.08, 5.5]],
        "V": [[0.28, 0.16, 0.08], [-0.18, 0.25, -0.11], [0.08, -0.20, -0.15],
              [0.34, 0.08, 0.18], [-0.12, -0.28, 0.05]],
    },
)


PUBLIC_WORKER = r'''
import csv
import errno
import json
from pathlib import Path
import sys
import cv2
from dualstar.baselines.g0 import solve_g0
from dualstar.io.v3_reader import read_public_meta, read_scene

cv2.setNumThreads(1)
public = Path('/input')
tasks = list(csv.reader((public / 'tasks.csv').read_text(encoding='utf-8').splitlines()))
if len(tasks) != 2 or tasks[0] != ['opaque_id'] or len(tasks[1]) != 1:
    raise ValueError('invalid task list')
opaque, = tasks[1]
if len(opaque) != 16 or any(c not in '0123456789abcdef' for c in opaque):
    raise ValueError('invalid opaque id')
scene_path = public / f'solver_input/{opaque}.jsonl'
expected = {'tasks.csv', 'solver_input/_meta.json', f'solver_input/{opaque}.jsonl'}
actual = {str(p.relative_to(public)) for p in public.rglob('*') if p.is_file()}
if actual != expected or any(Path(p).exists() for p in ('/input/private', '/private', '/home', '/app/scripts')):
    raise RuntimeError('invalid or non-isolated public mount')
try:
    (public / 'write_probe').touch()
except OSError as exc:
    if exc.errno != errno.EROFS:
        raise
else:
    raise RuntimeError('public payload is writable')
read_public_meta(scene_path.with_name('_meta.json'))
batch = read_scene(scene_path, scene_id=opaque)
batch.require_core()
params = json.loads(sys.argv[1])
result = solve_g0(batch, **params)
print(json.dumps({'scene_id': opaque, 'input_sha256': batch.input_hash, 'worker_state': 'returned',
                  'N': batch.n_a, 'K': batch.k, 'core_reasons': batch.core_reasons(),
                  'isolation': {'public_read_only': True, 'private_not_mounted': True},
                  'solver': result}, allow_nan=False, sort_keys=True))
'''


def canonical(value: Any) -> bytes:
    return (json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def sha_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha_file(path: Path) -> str:
    return sha_bytes(path.read_bytes())


def store(path: Path, value: Any) -> None:
    raw = canonical(value)
    if path.exists():
        if path.read_bytes() != raw:
            raise RuntimeError(f"immutable checkpoint drift: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temp = Path(stream.name)
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def domain(seed: int, label: str) -> int:
    return int(hashlib.sha256(f"{VERSION}|{seed}|{label}".encode()).hexdigest()[:32], 16)


def rng(seed: int, label: str) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(domain(seed, label)))


def rotation_y(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=float)


def observed_ray(point: np.ndarray, offset: np.ndarray) -> np.ndarray:
    unit = point / np.linalg.norm(point)
    axis = np.array([1.0, 0.0, 0.0])
    if abs(float(unit @ axis)) > 0.95:
        axis = np.array([0.0, 1.0, 0.0])
    e1 = axis - unit[0] * unit if axis[0] == 1.0 else axis - unit[1] * unit
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(unit, e1)
    delta = offset[0] * e1 + offset[1] * e2
    theta = math.hypot(float(offset[0]), float(offset[1]))
    ray = math.cos(theta) * unit + math.sin(theta) / theta * delta if theta else unit
    return ray / np.linalg.norm(ray)


def parent_signature(spec: dict[str, Any]) -> str:
    return sha_bytes(canonical({key: spec[key] for key in ("C_B", "yaw_rad", "X0", "V")}))


def opaque_id(parent: str, k: int) -> str:
    return sha_bytes(f"{VERSION}|{ROLE}|{parent}|k{k}".encode())[:16]


def case_path(root: Path, case: dict[str, Any]) -> Path:
    return root / case["parent_id"] / f"k{case['K']}"


def make_case(root: Path, spec: dict[str, Any], k: int) -> dict[str, Any]:
    if k not in (2, 3):
        raise ValueError(f"unsupported K={k}")
    parent = spec["parent_id"]
    case = root / parent / f"k{k}"
    public = case / "public"
    private = case / "private"
    public_scene = public / "solver_input"
    public_scene.mkdir(parents=True, exist_ok=False)
    private.mkdir(mode=0o700)
    seed = int(spec["seed"])
    opaque = opaque_id(parent, k)
    x0 = np.asarray(spec["X0"], dtype=float)
    velocity = np.asarray(spec["V"], dtype=float)
    c_b = np.asarray(spec["C_B"], dtype=float)
    rot = rotation_y(float(spec["yaw_rad"]))
    points_a = np.asarray(TIMES)[:, None, None] * velocity[None, :, :] + x0[None, :, :]
    points_b = (points_a - c_b) @ rot.T
    offsets = {camera: rng(seed, f"noise-{camera}").normal(0.0, float(spec["sigma_rad"]), size=(3, N, 2))
               for camera in ("A", "B")}
    ids = {"A": rng(seed, "permute-A").permutation(np.asarray(ORDERED_A)).tolist(),
           "B": rng(seed, "permute-B").permutation(np.asarray(ORDERED_B)).tolist()}
    rows_by_time: dict[int, list[dict[str, Any]]] = {}
    for time_index, frame_time in enumerate(TIMES):
        rows: list[dict[str, Any]] = []
        for camera, points in (("A", points_a), ("B", points_b)):
            for target, tracklet in enumerate(ids[camera]):
                point = points[time_index, target]
                bearing = observed_ray(point, offsets[camera][time_index, target])
                if bearing[2] < math.cos(math.radians(FOV_HALF_DEG)):
                    raise ValueError(f"out-of-field observation for {parent}/{camera}/{time_index}")
                rows.append({"epoch": time_index, "camera": camera, "tracklet": int(tracklet),
                             "bearing": [float(v) for v in bearing], "sigma_rad": float(spec["sigma_rad"]),
                             "frame_time_s": float(frame_time)})
        rows_by_time[time_index] = rows
    selected_times = (0, 2) if k == 2 else (0, 1, 2)
    row_order = rng(seed, f"row-order-k{k}").permutation(len(selected_times) * 2 * N)
    all_rows = [dict(row, epoch=epoch) for epoch, index in enumerate(selected_times) for row in rows_by_time[index]]
    all_rows = [all_rows[int(index)] for index in row_order]
    scene = public_scene / f"{opaque}.jsonl"
    scene.write_bytes(b"".join(canonical(row) for row in all_rows))
    (public_scene / "_meta.json").write_bytes(canonical(PUBLIC_META))
    (public / "tasks.csv").write_text(f"opaque_id\n{opaque}\n", encoding="utf-8")
    a_sorted = sorted(ids["A"])
    b_sorted = sorted(ids["B"])
    target_by_a = {int(tracklet): target for target, tracklet in enumerate(ids["A"])}
    truth_columns = [b_sorted.index(int(ids["B"][target_by_a[int(a_id)]])) for a_id in a_sorted]
    geometry = {"X_A_true": points_a.tolist(), "X_B_true": points_b.tolist(),
                "R_AB": rot.tolist(), "C_B": c_b.tolist(), "noise_A_tangent": offsets["A"].tolist(),
                "noise_B_tangent": offsets["B"].tolist()}
    truth = {"parent_id": parent, "K": k, "opaque_id": opaque, "true_mapping_columns": truth_columns,
             "a_ids_sorted": a_sorted, "b_ids_sorted": b_sorted, "geometry": geometry}
    store(private / "truth.json", truth)
    return {"parent_id": parent, "K": k, "opaque_id": opaque, "public_sha256": public_hashes(public),
            "input_sha256": sha_file(scene), "truth_sha256": sha_bytes(canonical(truth)),
            "parent_signature": parent_signature(spec)}


def public_hashes(public: Path) -> dict[str, str]:
    expected = {public / "tasks.csv", public / "solver_input/_meta.json"}
    scenes = list((public / "solver_input").glob("*.jsonl"))
    if len(scenes) != 1:
        raise RuntimeError(f"unexpected public scene count: {public}")
    expected.add(scenes[0])
    if (public.is_symlink() or set(public.rglob("*")) != expected | {public / "solver_input"}
            or (public / "solver_input").is_symlink()
            or any(not p.is_file() or p.is_symlink() or p.stat().st_nlink != 1 for p in expected)):
        raise RuntimeError(f"public whitelist mismatch: {public}")
    return {str(p.relative_to(public)): sha_file(p) for p in sorted(expected)}


def source_hashes() -> dict[str, str]:
    return {str(path.relative_to(ROOT)): sha_file(path)
            for path in sorted((PACKAGE / "dualstar").rglob("*.py"))}


def registration() -> dict[str, Any]:
    parents = []
    groups: dict[str, list[str]] = {}
    for spec in PARENT_SPECS:
        sig = parent_signature(spec)
        groups.setdefault(sig, []).append(spec["parent_id"])
        parents.append({"parent_id": spec["parent_id"], "seed": spec["seed"], "signature": sig,
                        "parameters": {key: spec[key] for key in spec if key != "seed"}})
    if [members for members in groups.values() if len(members) > 1] != [["p00_nominal", "p02_high_noise"]]:
        raise RuntimeError("unregistered physical geometry duplication or loss of the noise control")
    return {
        "schema_version": "v3-rebuild-geometry-dev-registration-v1",
        "run_id": RUN_ID, "resource_version": VERSION, "role": ROLE,
        "date": "2026-11-25", "condition_count": len(parents), "N": N,
        "K_roles": [2, 3], "effective_statistical_units": len(groups), "physical_blocks": groups,
        "pairing": "K=2/K=3 share endpoints; nominal/high-noise are a paired same-geometry noise contrast",
        "retry_policy": {"max_retries": 0, "failure_action": "fail_closed"},
        "duplicate_rule": "physical signature excludes ID, seed and sigma; only the declared noise block may repeat",
        "parents": parents,
        "public_schema": {"fields": ["epoch", "camera", "tracklet", "bearing", "sigma_rad", "frame_time_s"],
                          "fov_half_deg": FOV_HALF_DEG, "window_s": 1.0},
        "solver_roles": SOLVER_ROLES, "worker_timeouts_s": WORKER_TIMEOUT,
        "execution": {"max_parallel_workers": PARALLEL_WORKERS, "threads_per_worker": 1,
                      "candidate_replay_tolerance": REPLAY_TOLERANCE},
        "prohibited_claims": ["continuous-pose global optimum", "identity confirmation", "uniqueness", "v4 accuracy gain", "formal test result"],
        "sources": {"plan": {"path": str(PLAN.relative_to(ROOT)), "sha256": sha_file(PLAN)},
                    "spec": {"path": str(SPEC.relative_to(ROOT)), "sha256": sha_file(SPEC)},
                    "runner": {"path": str(Path(__file__).relative_to(ROOT)), "sha256": sha_file(Path(__file__))},
                    "dualstar": source_hashes(), "python": str(PYTHON),
                    "python_version": sys.version.split()[0], "numpy": np.__version__,
                    "scipy": importlib.metadata.version("scipy"),
                    "opencv": importlib.metadata.version("opencv-python-headless")},
        "public_worker_sha256": sha_bytes(PUBLIC_WORKER.encode()),
    }


def worker_command(case: Path, params: dict[str, Any]) -> list[str]:
    bwrap = shutil.which("bwrap")
    if bwrap is None:
        raise RuntimeError("Bubblewrap is required")
    command = [bwrap, "--die-with-parent", "--new-session", "--unshare-all", "--cap-drop", "ALL", "--clearenv"]
    for path in ("/usr", "/lib", "/lib64"):
        if Path(path).is_dir():
            command += ["--ro-bind", path, path]
    command += ["--ro-bind", str(PYTHON.parent.parent), "/runtime", "--dir", "/app",
                "--ro-bind", str(PACKAGE / "dualstar"), "/app/dualstar",
                "--ro-bind", str(case / "public"), "/input", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
                "--remount-ro", "/", "--chdir", "/app", "--setenv", "PYTHONPATH", "/app",
                "--setenv", "PYTHONNOUSERSITE", "1"]
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        command += ["--setenv", key, "1"]
    return command + ["/runtime/bin/python", "-B", "-c", PUBLIC_WORKER, json.dumps(params, sort_keys=True)]


def run_worker(case: Path, role: str, params: dict[str, Any]) -> dict[str, Any]:
    started = time.monotonic()
    try:
        process = subprocess.run(worker_command(case, params), stdin=subprocess.DEVNULL,
                                 capture_output=True, text=True, timeout=WORKER_TIMEOUT[role])
    except subprocess.TimeoutExpired:
        return {"worker_state": "wall_timeout", "supervisor_elapsed_s": time.monotonic() - started}
    if process.returncode != 0 or process.stderr.strip():
        raise RuntimeError(f"{role} worker exited {process.returncode}: {process.stderr.strip()}")
    lines = process.stdout.splitlines()
    if len(lines) != 1:
        raise RuntimeError(f"{role} worker returned {len(lines)} stdout lines")
    return json.loads(lines[0])


def fit_rows(solver: dict[str, Any]) -> dict[tuple[int, ...], dict[str, Any]]:
    rows = solver.get("diagnostics", {}).get("mapping_fit", [])
    by_mapping = {tuple(row["mapping_columns"]): row for row in rows}
    if len(by_mapping) != len(rows) or not set(by_mapping) <= ALL_MAPPINGS:
        raise RuntimeError("invalid or duplicate discrete mapping")
    return by_mapping


def feasible_j(row: dict[str, Any]) -> float | None:
    return min((float(item["J"]) for item in row.get("fit_attempts", [])
                if item.get("feasible") is True and item.get("J") is not None), default=None)


def read_batch(scene: Path, opaque: str):
    from dualstar.io.v3_reader import read_scene
    return read_scene(scene, scene_id=opaque)


def replay_pose(batch, mapping: tuple[int, ...], pose: dict[str, Any], v_floor: float) -> dict[str, Any]:
    from dualstar.geometry.essential import essential_from_pose, unit_vector
    from dualstar.geometry.objective import evaluate_objective, observations_for_mapping
    from dualstar.geometry.refinement import check_positive_depth

    obs = observations_for_mapping(batch, mapping)
    rotation, translation = np.asarray(pose["R"]), unit_vector(pose["t"])
    value = evaluate_objective(essential_from_pose(rotation, translation), obs, v_floor=v_floor)
    feasible, _, _, diagnostics = check_positive_depth(rotation, translation, obs)
    return {"mapping_columns": list(mapping), "J": value.J, "q": value.q,
            "positive_depth": feasible, "min_depth": diagnostics["depth_min"]}


def validate_payload(payload: dict[str, Any], case: dict[str, Any], role: str, batch) -> list[dict[str, Any]]:
    if payload["worker_state"] == "wall_timeout":
        if (set(payload) != {"worker_state", "supervisor_elapsed_s"}
                or payload["supervisor_elapsed_s"] < WORKER_TIMEOUT[role] - 1.0):
            raise RuntimeError("invalid supervisor timeout record")
        return []
    if (payload["worker_state"], payload["scene_id"], payload["input_sha256"], payload["N"], payload["K"], payload["core_reasons"]) != (
            "returned", case["opaque_id"], case["input_sha256"], N, case["K"], []):
        raise RuntimeError(f"{role} input identity drift for {case['parent_id']}/k{case['K']}")
    if payload["isolation"] != {"public_read_only": True, "private_not_mounted": True}:
        raise RuntimeError("invalid public worker isolation")
    solver = payload["solver"]
    params = SOLVER_ROLES[role]
    diag = solver["diagnostics"]
    expected = {("five_point_subsets_requested" if key == "five_point_subsets" else key): value
                for key, value in params.items()}
    if (solver["scene_id"] != case["opaque_id"] or solver["objective_version"] != "objective_v1"
            or solver["confirmation_policy"] != "candidate_only" or solver["method"] != f"g0-{params['mode']}"
            or solver["state"] not in ("candidate_match", "undetermined")
            or any(diag.get(key) != value for key, value in expected.items())):
        raise RuntimeError(f"{role} solver contract drift")
    rows = fit_rows(solver)
    if len(rows) != diag["mappings_started"] or sum(row["completed"] for row in rows.values()) != diag["mappings_completed"]:
        raise RuntimeError("mapping completion ledger mismatch")
    if diag["completion_state"] == "complete" and (set(rows) != ALL_MAPPINGS or not solver["discrete_exhaustive"]):
        raise RuntimeError("false full-discrete completion")
    top = diag.get("top_candidates", [])
    feasible = sorted((j, mapping) for mapping, row in rows.items() if (j := feasible_j(row)) is not None)
    if ([(item["J"], tuple(item["mapping_columns"])) for item in top] != feasible[:2]
            or bool(top) != (solver["state"] == "candidate_match")
            or (top and (top[0] != diag["best_candidate"] or top[0]["J"] != solver["J"]))):
        raise RuntimeError("selected candidate and fit ledgers disagree")
    if top:
        pairs = [[int(a), int(batch.tracklet_ids_b[b])]
                 for a, b in zip(batch.tracklet_ids_a, top[0]["mapping_columns"], strict=True)]
        if pairs != solver["predicted_mapping"]:
            raise RuntimeError("mapping columns and exported IDs disagree")
    elif solver["predicted_mapping"]:
        raise RuntimeError("undetermined result exported an ID mapping")
    replays = []
    for item in top:
        replay = replay_pose(batch, tuple(item["mapping_columns"]), item["pose"], params["v_floor"])
        if not replay["positive_depth"] or not math.isclose(replay["J"], item["J"], rel_tol=REPLAY_TOLERANCE, abs_tol=REPLAY_TOLERANCE):
            raise RuntimeError("candidate pose cannot replay positive depth and objective")
        replays.append(replay)
    return replays


def classify_case(truth: tuple[int, ...], results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    by_role = {}
    for role, payload in results.items():
        solver = payload.get("solver", {})
        diag = solver.get("diagnostics", {})
        rows = fit_rows(solver)
        selected = diag.get("best_candidate", {}).get("mapping_columns")
        timed_out = payload["worker_state"] == "wall_timeout" or bool(diag.get("timed_out"))
        production = role == "production"
        expected_count = PRODUCTION["beam_width"] if production else len(ALL_MAPPINGS)
        expected_state = "beam_complete" if production else "complete"
        complete = (not timed_out and diag.get("completion_state") == expected_state
                    and diag.get("mappings_completed") == len(rows) == expected_count
                    and diag.get("mappings_ranked") == len(ALL_MAPPINGS)
                    and diag.get("ranking_complete") is True
                    and (production or solver.get("discrete_exhaustive") is True))
        truth_row = rows.get(truth)
        competitors = sorted((value, mapping) for mapping, row in rows.items() if mapping != truth
                             and (value := feasible_j(row)) is not None)
        by_role[role] = {
            "selected": selected, "full_correct": selected == list(truth),
            "candidate_returned": selected is not None, "complete": complete,
            "timed_out": timed_out, "worker_wall_timeout": payload["worker_state"] == "wall_timeout",
            "mappings_completed": diag.get("mappings_completed", 0),
            "truth_in_fit_pool": truth in rows if production else None,
            "truth_feasible_J": feasible_j(truth_row) if truth_row else None,
            "truth_fit_completed": truth_row["completed"] if truth_row else False,
            "feasible_competitor_count": len(competitors),
            "best_competitor_mapping": list(competitors[0][1]) if competitors else None,
            "best_competitor_J": competitors[0][0] if competitors else None,
            "best_competitor_minus_truth_J": competitors[0][0] - feasible_j(truth_row)
            if competitors and truth_row and feasible_j(truth_row) is not None else None,
            "elapsed_s": solver.get("elapsed_s", payload.get("supervisor_elapsed_s")),
            "reason_codes": solver.get("reason_codes", ["SUPERVISOR_WALL_TIMEOUT"]),
        }
    prod, same, high = (by_role[role] for role in SOLVER_ROLES)
    in_shortlist = prod["truth_in_fit_pool"] if prod["complete"] else None
    if not all(row["complete"] for row in by_role.values()) or not (same["candidate_returned"] and high["candidate_returned"]):
        stage = "EVIDENCE_INSUFFICIENT"
    elif prod["full_correct"]:
        stage = "CORRECT_SELECTION"
    elif in_shortlist is False:
        stage = "CANDIDATE_TRUNCATION"
    elif high["truth_feasible_J"] is None:
        stage = "EVIDENCE_INSUFFICIENT"
    elif prod["truth_feasible_J"] is None or high["full_correct"]:
        stage = "REFINEMENT_OR_SELECTION_FAILURE"
    elif high["best_competitor_minus_truth_J"] is not None and high["best_competitor_minus_truth_J"] <= 0.0:
        stage = "COMPETING_FEASIBLE_EXPLANATION"
    else:
        stage = "REFINEMENT_OR_SELECTION_FAILURE"
    return {"stage": stage, "truth_columns": list(truth),
            "truth_in_production_shortlist": in_shortlist,
            "same_fit_rescue_from_truncation": stage == "CANDIDATE_TRUNCATION" and same["full_correct"],
            "roles": by_role}


def scene_path(root: Path, case: dict[str, Any]) -> Path:
    return case_path(root, case) / "public/solver_input" / f"{case['opaque_id']}.jsonl"


def validate_cases(root: Path, cases: list[dict[str, Any]]) -> dict[str, Any]:
    expected = [(spec["parent_id"], k, opaque_id(spec["parent_id"], k), parent_signature(spec))
                for spec in PARENT_SPECS for k in (2, 3)]
    actual = [(case["parent_id"], case["K"], case["opaque_id"], case["parent_signature"]) for case in cases]
    if actual != expected:
        raise RuntimeError("case universe drift")
    batches, endpoints = {}, {}
    for case in cases:
        if set(case) != {"parent_id", "K", "opaque_id", "public_sha256", "input_sha256", "truth_sha256", "parent_signature"}:
            raise RuntimeError("unexpected manifest field")
        public = case_path(root, case) / "public"
        scene = scene_path(root, case)
        private_truth = case_path(root, case) / "private/truth.json"
        if ({p.relative_to(public).as_posix() for p in public.rglob("*") if p.is_file()}
                != {"tasks.csv", "solver_input/_meta.json", f"solver_input/{case['opaque_id']}.jsonl"}
                or public_hashes(public) != case["public_sha256"] or sha_file(scene) != case["input_sha256"]
                or {p.relative_to(case_path(root, case) / "private").as_posix()
                    for p in (case_path(root, case) / "private").rglob("*") if p.is_file()} != {"truth.json"}
                or list(csv.reader((public / "tasks.csv").read_text().splitlines())) != [["opaque_id"], [case["opaque_id"]]]
                or json.loads((public / "solver_input/_meta.json").read_bytes()) != PUBLIC_META):
            raise RuntimeError("public input or sidecar drift")
        batch = read_batch(scene, case["opaque_id"])
        batch.require_core(n_supported=(N,), k_supported=(2, 3))
        if batch.k != case["K"] or batch.input_hash != case["input_sha256"]:
            raise RuntimeError("public shape or hash drift")
        rows = list(map(json.loads, scene.read_bytes().splitlines()))
        ends = sorted(canonical({key: value for key, value in row.items() if key != "epoch"})
                      for row in rows if row["frame_time_s"] in (0.0, 1.0))
        expected_times = {0.0, 1.0} if case["K"] == 2 else set(TIMES)
        if len(ends) != 4 * N or {row["frame_time_s"] for row in rows} != expected_times:
            raise RuntimeError("unexpected paired observation times")
        parent = case["parent_id"]
        if parent in endpoints and ends != endpoints[parent]:
            raise RuntimeError("K=2/K=3 endpoint observations differ")
        endpoints[parent] = ends
        batches[case["opaque_id"]] = batch
    return batches


def generate_dataset(run: Path, reg_hash: str) -> None:
    with tempfile.TemporaryDirectory(prefix=".generation-", dir=run) as temporary:
        staged = Path(temporary) / "dataset"
        staged.mkdir(mode=0o700)
        cases = [make_case(staged, spec, k) for spec in PARENT_SPECS for k in (2, 3)]
        validate_cases(staged, cases)
        store(staged / "manifest.json", {"registration_sha256": reg_hash, "cases": cases})
        staged.rename(run / "dataset")


def build_lock(case: dict[str, Any], role: str, reg_hash: str, payload: dict[str, Any]) -> dict[str, Any]:
    return {"schema_version": "v3-rebuild-geometry-dev-anonymous-lock-v1", "registration_sha256": reg_hash,
            "role": role, "opaque_id": case["opaque_id"], "public_sha256": case["public_sha256"],
            "payload": payload, "payload_sha256": sha_bytes(canonical(payload))}


def aggregate(receipts: list[dict[str, Any]]) -> dict[str, Any]:
    stages = [receipt["summary"]["stage"] for receipt in receipts]
    coverage = [receipt["summary"]["truth_in_production_shortlist"] for receipt in receipts]
    return {"condition_count": len(receipts),
            "physical_geometry_blocks": len({receipt["case"]["parent_signature"] for receipt in receipts}),
            "stage_counts": {stage: stages.count(stage) for stage in sorted(set(stages))},
            "shortlist_contains_truth": coverage.count(True), "shortlist_excludes_truth": coverage.count(False),
            "shortlist_unknown": coverage.count(None),
            "same_fit_rescue_from_truncation": sum(receipt["summary"]["same_fit_rescue_from_truncation"] for receipt in receipts),
            "roles": {role: {
                **{field: sum(receipt["summary"]["roles"][role][field] for receipt in receipts)
                   for field in ("full_correct", "candidate_returned", "timed_out", "worker_wall_timeout", "complete")},
                "median_elapsed_s": median(receipt["summary"]["roles"][role]["elapsed_s"] for receipt in receipts),
            } for role in SOLVER_ROLES}}


def execute(run: Path, *, resume: bool, verify_only: bool) -> dict[str, Any]:
    reg = registration()
    if resume:
        if json.loads((run / "registration.json").read_bytes()) != reg:
            raise RuntimeError("registration, source or runtime drift on resume")
    else:
        run.mkdir(mode=0o700)
        store(run / "registration.json", reg)
    reg_hash = sha_file(run / "registration.json")
    dataset = run / "dataset"
    if not dataset.exists():
        if verify_only:
            raise RuntimeError("no committed dataset to verify")
        generate_dataset(run, reg_hash)
    manifest_path = dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    if manifest["registration_sha256"] != reg_hash:
        raise RuntimeError("case manifest registration drift")
    cases = manifest["cases"]
    batches = validate_cases(dataset, cases)
    manifest_hash = sha_file(manifest_path)
    store(run / "generation_lock.json", {"manifest_sha256": manifest_hash, "registration_sha256": reg_hash})
    locked, pending = {}, []
    for role in SOLVER_ROLES:
        for case in cases:
            opaque = case["opaque_id"]
            path = run / "anonymous" / opaque / f"{role}.json"
            if path.exists():
                record = json.loads(path.read_bytes())
                payload = record["payload"]
                if record != build_lock(case, role, reg_hash, payload):
                    raise RuntimeError(f"anonymous lock drift: {path}")
                locked[opaque, role] = (path, payload, validate_payload(payload, case, role, batches[opaque]))
            else:
                pending.append((path, case, role))
    if pending and (verify_only or (run / "prediction_lock.json").exists()):
        raise RuntimeError("prediction set is missing already sealed locks")
    print(f"registered {reg_hash}: {len(cases)} scenes, restored {len(locked)}/30 locks", flush=True)
    if pending:
        def worker(item):
            path, case, role = item
            payload = run_worker(case_path(dataset, case), role, SOLVER_ROLES[role])
            replay = validate_payload(payload, case, role, batches[case["opaque_id"]])
            store(path, build_lock(case, role, reg_hash, payload))
            print(f"locked {role} {case['parent_id']}/k{case['K']} {payload['worker_state']}", flush=True)
            return (case["opaque_id"], role), (path, payload, replay)

        with ThreadPoolExecutor(max_workers=PARALLEL_WORKERS) as executor:
            for future in as_completed([executor.submit(worker, item) for item in pending]):
                key, value = future.result()
                locked[key] = value
    validate_cases(dataset, cases)
    if sha_file(manifest_path) != manifest_hash or registration() != reg:
        raise RuntimeError("manifest or sources drifted during anonymous execution")
    if len(locked) != len(cases) * len(SOLVER_ROLES):
        raise RuntimeError("incomplete prediction set")
    lock_index = {f"{opaque}/{role}": sha_file(path) for (opaque, role), (path, _, _) in sorted(locked.items())}
    for case in cases:
        for role in SOLVER_ROLES:
            path, payload, _ = locked[case["opaque_id"], role]
            if path.read_bytes() != canonical(build_lock(case, role, reg_hash, payload)):
                raise RuntimeError("prediction file changed before seal")
    store(run / "prediction_lock.json", {"registration_sha256": reg_hash, "manifest_sha256": manifest_hash,
                                         "locks": lock_index})

    receipts = []
    for case in cases:
        opaque = case["opaque_id"]
        truth_path = case_path(dataset, case) / "private/truth.json"
        truth_data = json.loads(truth_path.read_bytes())
        truth = tuple(truth_data["true_mapping_columns"])
        batch = batches[opaque]
        if (sha_file(truth_path) != case["truth_sha256"] or truth not in ALL_MAPPINGS
                or (truth_data["parent_id"], truth_data["K"], truth_data["opaque_id"])
                != (case["parent_id"], case["K"], opaque)
                or truth_data["a_ids_sorted"] != batch.tracklet_ids_a.tolist()
                or truth_data["b_ids_sorted"] != batch.tracklet_ids_b.tolist()):
            raise RuntimeError("private truth identity or hash drift")
        payloads = {role: locked[opaque, role][1] for role in SOLVER_ROLES}
        summary = classify_case(truth, payloads)
        geometry = truth_data["geometry"]
        rotation = np.asarray(geometry["R_AB"])
        translation = -rotation @ np.asarray(geometry["C_B"])
        generator_replay = replay_pose(batch, truth, {"R": rotation, "t": translation}, PRODUCTION["v_floor"])
        if not generator_replay["positive_depth"]:
            raise RuntimeError("ground-truth mapping failed positive-depth generator replay")
        summary["generator_pose_replay"] = generator_replay
        summary["top_candidate_replays"] = {role: locked[opaque, role][2] for role in SOLVER_ROLES}
        receipt = {"schema_version": "v3-rebuild-geometry-dev-case-receipt-v1", "case": case,
                   "anonymous_lock_sha256": {role: lock_index[f"{opaque}/{role}"] for role in SOLVER_ROLES},
                   "summary": summary}
        store(run / "receipts" / case["parent_id"] / f"k{case['K']}.json", receipt)
        receipts.append(receipt)

    groups = reg["physical_blocks"]
    summary = {"schema_version": "v3-rebuild-geometry-dev-summary-v1",
               "status": "PASS_GEOMETRY_DEV_COMPLETED", "registration_sha256": reg_hash,
               "prediction_lock_sha256": sha_file(run / "prediction_lock.json"),
               "condition_count": len(PARENT_SPECS), "effective_statistical_units": len(groups),
               "overall_descriptive": aggregate(receipts),
               "by_K_descriptive": {str(k): aggregate([r for r in receipts if r["case"]["K"] == k])
                                    for k in (2, 3)},
               "by_physical_block": {"+".join(members): aggregate([r for r in receipts if r["case"]["parent_id"] in members])
                                     for members in groups.values()},
               "prohibited_claims": reg["prohibited_claims"],
               "receipt_sha256": {f"{r['case']['parent_id']}/k{r['case']['K']}": sha_bytes(canonical(r)) for r in receipts}}
    store(run / "summary.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise RuntimeError(f"start this runner with {PYTHON}")
    with (RUN_ROOT.parent / f".{RUN_ID}.supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        summary = execute(RUN_ROOT, resume=args.resume or args.verify_only, verify_only=args.verify_only)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

