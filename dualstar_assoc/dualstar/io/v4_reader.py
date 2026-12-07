"""Read a materialized v4 public sequence and select original exposure pairs."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
import json
import math
from pathlib import Path
import re

import numpy as np
from numpy.typing import NDArray


PUBLIC_FILES = frozenset({"A.npz", "B.npz", "camera.json"})
CAMERA_FIELDS = frozenset({"K", "width", "height", "distortion_coefficients", "exposure_s",
                           "time_convention", "pixel_convention"})
TIME_CONVENTION = "known actual exposure midpoint; seconds since synthetic epoch; no clock error"
PIXEL_CONVENTION = "zero-based centers; array [frame,v,u]; u right, v down; optical +z"


@dataclass(frozen=True)
class PublicCamera:
    intrinsics: NDArray[np.float64]
    width: int
    height: int
    exposure_s: float


@dataclass(frozen=True)
class Exposures:
    images: NDArray[np.uint16]
    timestamps_s: NDArray[np.float64]


@dataclass(frozen=True)
class PublicSequence:
    camera: PublicCamera
    a: Exposures
    b: Exposures


@dataclass(frozen=True)
class ExposurePair:
    target_s: float
    frame_a: int
    frame_b: int
    time_a_s: float
    time_b_s: float


def sequence_id(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"S[0-9]{4}", value):
        raise ValueError("Expected an opaque v4 sequence ID (S followed by four digits)")
    return value


def _json_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate v4 camera JSON key")
    return obj


def _finite(value) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _camera(path: Path) -> PublicCamera:
    row = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_json_object)
    if not isinstance(row, dict) or row.keys() != CAMERA_FIELDS:
        raise ValueError("Invalid v4 public camera keys")
    if row["time_convention"] != TIME_CONVENTION or row["pixel_convention"] != PIXEL_CONVENTION:
        raise ValueError("Unsupported v4 time or camera coordinate convention")
    width, height, exposure = (row[k] for k in ("width", "height", "exposure_s"))
    if any(type(x) is not int or x <= 0 for x in (width, height)) or not _finite(exposure) or exposure <= 0:
        raise ValueError("Invalid v4 camera dimensions or exposure")
    distortion = row["distortion_coefficients"]
    if not isinstance(distortion, list) or len(distortion) != 5 or not all(_finite(x) and x == 0 for x in distortion):
        raise ValueError("Only zero-distortion v4 cameras are supported")
    rows = row["K"]
    if (not isinstance(rows, list) or len(rows) != 3
            or not all(isinstance(r, list) and len(r) == 3 and all(map(_finite, r)) for r in rows)):
        raise ValueError("Invalid v4 camera intrinsics")
    k = np.array(rows, dtype=np.float64)
    if not np.array_equal(k[2], [0, 0, 1]) or k[1, 0] != 0 or k[0, 0] <= 0 or k[1, 1] <= 0:
        raise ValueError("Invalid v4 pinhole intrinsic matrix")
    k.flags.writeable = False
    return PublicCamera(k, width, height, float(exposure))


def _valid_times(values) -> NDArray[np.float64]:
    times = np.asarray(values, dtype=np.float64)
    if (times.ndim != 1 or not times.size or not np.isfinite(times).all()
            or not (times[1:] > times[:-1]).all()):
        raise ValueError("Exposure midpoint timestamps must be finite and strictly increasing")
    return times


def _exposures(path: Path, camera: PublicCamera) -> Exposures:
    file = np.load(path, allow_pickle=False)
    if not isinstance(file, np.lib.npyio.NpzFile):
        raise ValueError("Expected a v4 NPZ archive")
    with file:
        if sorted(file.zip.namelist()) != ["images.npy", "timestamps_s.npy"]:
            raise ValueError("Invalid v4 public NPZ keys")
        images, times = file["images"], file["timestamps_s"]
    if times.dtype != np.float64:
        raise ValueError("v4 timestamps_s must be float64")
    times = _valid_times(times)
    if images.dtype != np.uint16 or images.shape != (times.size, camera.height, camera.width):
        raise ValueError("v4 images must be uint16 [frame,v,u] matching the camera and timestamps")
    images.flags.writeable = times.flags.writeable = False
    return Exposures(images, times)


def read_public_sequence(public_root: Path, opaque_id: str) -> PublicSequence:
    root = Path(public_root)
    scene = root / sequence_id(opaque_id)
    directory = scene / "algorithm_input"
    if any(p.is_symlink() or not p.is_dir() for p in (root, scene, directory)):
        raise ValueError("Expected materialized v4 public directories")
    if {p.name for p in scene.iterdir()} != {"algorithm_input"}:
        raise ValueError("Unexpected files beside v4 algorithm_input")
    if ({p.name for p in directory.iterdir()} != PUBLIC_FILES
            or any(p.is_symlink() or not p.is_file() for p in directory.iterdir())):
        raise ValueError("Only the three materialized v4 public files are allowed")
    camera = _camera(directory / "camera.json")
    return PublicSequence(camera, _exposures(directory / "A.npz", camera), _exposures(directory / "B.npz", camera))


def select_exposure_pairs(times_a, times_b, *, center_s: float, duration_s: float, k: int,
                          target_tolerance_s: float, sync_tolerance_s: float) -> tuple[ExposurePair, ...] | None:
    """First lexicographic complete window; neither side can reuse or reorder frames."""
    ta, tb = _valid_times(times_a), _valid_times(times_b)
    if (type(k) is not int or k not in (2, 3)
            or not all(map(_finite, (center_s, duration_s, target_tolerance_s, sync_tolerance_s)))
            or duration_s <= 0 or min(target_tolerance_s, sync_tolerance_s) < 0):
        raise ValueError("Invalid v4 exposure window configuration")
    left, right = center_s - duration_s / 2, center_s + duration_s / 2
    if not math.isfinite(left) or not math.isfinite(right) or not left < center_s < right:
        raise ValueError("Invalid v4 window endpoints")
    targets = (left, right) if k == 2 else (left, center_s, right)
    options = []
    for target in targets:
        near_a = np.flatnonzero(np.abs(ta - target) <= target_tolerance_s)
        near_b = np.flatnonzero(np.abs(tb - target) <= target_tolerance_s)
        ranked = []
        for i in near_a:
            a = float(ta[i])
            for j in near_b:
                b = float(tb[j])
                if abs(a - b) <= sync_tolerance_s:
                    key = (max(abs(a - target), abs(b - target)), abs(a - b), a, b, int(i), int(j))
                    ranked.append((key, ExposurePair(float(target), int(i), int(j), a, b)))
        options.append(tuple(pair for _, pair in sorted(ranked, key=lambda item: item[0])))

    @cache
    def pick(index: int, prev_a: int, prev_b: int):
        if index == len(targets):
            return ()
        for pair in options[index]:
            if pair.frame_a > prev_a and pair.frame_b > prev_b:
                tail = pick(index + 1, pair.frame_a, pair.frame_b)
                if tail is not None:
                    return (pair, *tail)
        return None

    return pick(0, -1, -1)
