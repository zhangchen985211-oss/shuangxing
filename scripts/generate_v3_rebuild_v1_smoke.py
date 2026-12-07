#!/usr/bin/env python3
"""Generate only the registered v3_rebuild_v1 nominal-a artificial fixture."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import sys
from zipfile import ZipFile, ZipInfo

import numpy as np


VERSION = "v3_rebuild_v1"
FAMILY = "nominal-a"
SEED = "f4a2d6f87653a6b1c3ea88749ad27b10"
LABELS = ("noise-A", "noise-B", "permute-A", "permute-B", "row-order", "opaque")
TIMES = (0.0, 1.0)
SIGMA_RAD = 2e-4
FOV_HALF_DEG = 20.0
ORDERED_IDS = {"A": (17, 46, 71, 108, 149), "B": (1023, 1041, 1079, 1093, 1129)}
X0 = np.array([[-.82, -.45, 4.8], [.42, -.88, 6.2], [1.08, .61, 7.5], [-.56, 1.08, 8.8], [.67, -.13, 5.7]])
VELOCITY = np.array([[.16, .10, .05], [-.11, .19, -.07], [.04, -.13, -.10], [.22, .04, .12], [-.07, -.21, .03]])
C_B = np.array([.35, -.04, .02])
YAW_RAD = .08


def create_output(path: Path) -> Path:
    """Create an exclusive root. Never run the fixture over an earlier output or dataset."""
    workspace = Path(__file__).resolve().parents[1]
    output = path.parent.resolve(strict=True) / path.name
    if not output.is_relative_to(workspace / "runs"):
        raise ValueError("Workspace output must be a new directory under runs/")
    output.mkdir(mode=0o700, exist_ok=False)
    return output


def encode(value: object) -> str:
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"


def write_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Write a small deterministic NPZ without wall-clock ZIP metadata."""
    with ZipFile(path, "x") as archive:
        for name in sorted(arrays):
            raw = io.BytesIO()
            np.save(raw, np.asarray(arrays[name]), allow_pickle=False)
            info = ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            archive.writestr(info, raw.getvalue())


def observed_ray(point: np.ndarray, offset: np.ndarray) -> list[float]:
    unit = point / np.linalg.norm(point)
    x_axis = np.array([1., 0., 0.])
    e1 = x_axis - unit[0] * unit
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(unit, e1)
    delta = offset[0] * e1 + offset[1] * e2
    theta = math.hypot(*offset)
    ray = math.cos(theta) * unit + np.sinc(theta / math.pi) * delta
    return (ray / np.linalg.norm(ray)).tolist()


def generate(output: Path) -> None:
    root = create_output(output)
    public = root / "public/solver_input"
    private = root / "private"
    public.mkdir(parents=True)
    private.mkdir(mode=0o700)
    (private / "secret_truth").mkdir()

    domains = {label: hashlib.sha256(f"{VERSION}|{SEED}|{FAMILY}|{label}".encode("utf-8")).hexdigest() for label in LABELS}

    def rng(label: str) -> np.random.Generator:
        return np.random.Generator(np.random.PCG64(int(domains[label][:32], 16)))

    opaque = domains["opaque"][:16]
    ids = {camera: rng(f"permute-{camera}").permutation(base).tolist() for camera, base in ORDERED_IDS.items()}
    c, s = math.cos(YAW_RAD), math.sin(YAW_RAD)
    rotation = np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])
    times = np.asarray(TIMES)
    points_a = X0 + times[:, None, None] * VELOCITY
    camera_points = {"A": points_a, "B": (points_a - C_B) @ rotation.T}
    offsets = {camera: rng(f"noise-{camera}").normal(0., SIGMA_RAD, size=(len(TIMES), len(X0), 2))
               for camera in camera_points}
    rows = []
    for camera, points in camera_points.items():
        for epoch, time in enumerate(TIMES):
            for target, tracklet in enumerate(ids[camera]):
                rows.append({"epoch": epoch, "camera": camera, "tracklet": tracklet,
                             "bearing": observed_ray(points[epoch, target], offsets[camera][epoch, target]),
                             "sigma_rad": SIGMA_RAD, "frame_time_s": time})
    scene = public / f"{opaque}.jsonl"
    scene.write_text("".join(encode(rows[index]) for index in rng("row-order").permutation(len(rows))), encoding="utf-8")
    meta = public / "_meta.json"
    meta.write_text(encode({"schema_version": "v3.2", "fov_half_deg": FOV_HALF_DEG,
                            "window_s": TIMES[-1] - TIMES[0], "note": ""}), encoding="utf-8")
    tasks = root / "public/tasks.csv"
    tasks.write_text(f"opaque_id\n{opaque}\n", encoding="utf-8")

    b_row = {tracklet: index for index, tracklet in enumerate(sorted(ids["B"]))}
    rows_truth = [b_row[ids["B"][target]] for target in sorted(range(len(X0)), key=ids["A"].__getitem__)]
    truth = private / f"secret_truth/{opaque}.npz"
    write_npz(truth, {"true_rows_solver": np.asarray(rows_truth, dtype="<i8")})
    geometry = private / "geometry.npz"
    write_npz(geometry, {
        "C_B": C_B, "R_AB": rotation, "V": VELOCITY, "X_A_true": points_a,
        "X_B_true": camera_points["B"], "noise_A_tangent": offsets["A"],
        "noise_B_tangent": offsets["B"],
    })
    manifest = {
        "resource_version": VERSION, "role": "artificial_smoke", "parent_family": FAMILY,
        "opaque_id": opaque, "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "runtime": {"executable": sys.executable, "python": sys.version.split()[0], "numpy": np.__version__},
        "seed_lineage": {"seed": SEED, "derivation": "SHA-256 UTF-8 version|seed|family|label; PCG64 first 128 bits",
                         "domain_sha256": domains},
        "fixture": {"times_s": TIMES, "sigma_rad": SIGMA_RAD, "fov_half_deg": FOV_HALF_DEG, "yaw_rad": YAW_RAD,
                    "C_B": C_B.tolist(), "X0": X0.tolist(), "V": VELOCITY.tolist(), "R_AB": rotation.tolist(),
                    "t_AB": (-rotation @ C_B).tolist(), "tracklet_by_target": ids},
        "files_sha256": {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in (tasks, meta, scene, truth, geometry)},
    }
    (private / "manifest.json").write_text(encode(manifest), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        generate(args.output)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"fixture generation failed: {exc}\n")
    print(encode({"status": "GENERATED_ARTIFICIAL_FIXTURE", "scene_count": 1}), end="")


if __name__ == "__main__":
    main()
