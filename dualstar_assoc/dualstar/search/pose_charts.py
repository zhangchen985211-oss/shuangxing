"""The 24 quaternion/translation-direction charts from scheme section 10.2."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray

from dualstar.geometry.essential import (
    essential_from_pose,
    quaternion_from_rotation,
    rotation_from_quaternion,
    unit_vector,
)


@dataclass(frozen=True)
class PoseCell:
    rotation_chart: int
    translation_axis: int
    translation_sign: int
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    depth: int = 0
    parent_id: str | None = None
    cell_id: str = "root"

    def __post_init__(self):
        lo, hi = np.asarray(self.lower, dtype=np.float64), np.asarray(self.upper, dtype=np.float64)
        if lo.shape != (5,) or hi.shape != (5,) or not np.all(np.isfinite(lo)) or not np.all(np.isfinite(hi)):
            raise ValueError("A pose cell needs five finite lower and upper coordinates")
        if np.any(lo > hi):
            raise ValueError("Pose cell lower endpoints exceed upper endpoints")
        if np.any(lo < -1.) or np.any(hi > 1.):
            raise ValueError("Pose chart endpoints must lie inside [-1,1]")
        if type(self.rotation_chart) is not int or self.rotation_chart not in range(4):
            raise ValueError("rotation_chart must be in {0,1,2,3}")
        if type(self.translation_axis) is not int or self.translation_axis not in range(3):
            raise ValueError("translation_axis must be in {0,1,2}")
        if type(self.translation_sign) is not int or self.translation_sign not in (-1, 1):
            raise ValueError("translation_sign must be -1 or 1")
        if type(self.depth) is not int or self.depth < 0:
            raise ValueError("depth must be a nonnegative integer")
        lo, hi = lo.copy(), hi.copy()
        lo.flags.writeable = hi.flags.writeable = False
        object.__setattr__(self, "lower", lo)
        object.__setattr__(self, "upper", hi)

    @property
    def center(self) -> NDArray[np.float64]:
        return self.lower + (self.upper - self.lower) * 0.5

    @property
    def halfwidth(self) -> NDArray[np.float64]:
        return (self.upper - self.lower) * 0.5

    @property
    def widths(self) -> NDArray[np.float64]:
        return self.upper - self.lower


def _other_axes(fixed: int, size: int) -> list[int]:
    return [index for index in range(size) if index != fixed]


def decode_pose(cell: PoseCell, coordinates) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Decode five chart coordinates into a proper R and a unit t direction."""
    x = np.asarray(coordinates, dtype=np.float64)
    if x.shape != (5,) or not np.all(np.isfinite(x)):
        raise ValueError("coordinates must contain five finite values")
    if np.any(x < cell.lower) or np.any(x > cell.upper):
        raise ValueError("coordinates lie outside the selected cell")
    q = np.empty(4, dtype=np.float64)
    q[cell.rotation_chart] = 1.
    rotation_others = _other_axes(cell.rotation_chart, 4)
    q[rotation_others] = x[:3]
    q = q / np.linalg.norm(q)

    t = np.empty(3, dtype=np.float64)
    t[cell.translation_axis] = float(cell.translation_sign)
    translation_others = _other_axes(cell.translation_axis, 3)
    t[translation_others] = x[3:]
    t /= np.linalg.norm(t)
    return rotation_from_quaternion(q), t


def encode_pose(rotation, translation) -> tuple[int, int, int, NDArray[np.float64]]:
    """Choose a deterministic chart and coordinates containing a pose."""
    q = quaternion_from_rotation(rotation)
    rotation_chart = int(np.argmax(np.abs(q)))
    if q[rotation_chart] < 0:
        q = -q
    rotation_coordinates = q[_other_axes(rotation_chart, 4)] / q[rotation_chart]
    t = unit_vector(translation)
    translation_axis = int(np.argmax(np.abs(t)))
    translation_sign = 1 if t[translation_axis] >= 0 else -1
    translation_coordinates = t[_other_axes(translation_axis, 3)] / abs(t[translation_axis])
    coordinates = np.r_[rotation_coordinates, translation_coordinates].astype(np.float64)
    if np.any(np.abs(coordinates) > 1 + 1e-12):
        raise AssertionError("max-component chart encoding escaped [-1,1]")
    return rotation_chart, translation_axis, translation_sign, np.clip(coordinates, -1., 1.)


def root_cells() -> list[PoseCell]:
    """Return the fixed 4 × 6 closed boxes covering SO(3) × S²."""
    lower, upper = -np.ones(5), np.ones(5)
    roots = []
    for rotation_chart in range(4):
        for translation_axis in range(3):
            for translation_sign in (-1, 1):
                roots.append(PoseCell(rotation_chart, translation_axis, translation_sign,
                                      lower, upper, 0, None, f"r{rotation_chart}_t{translation_axis}_{translation_sign:+d}"))
    return roots


def split_cell(cell: PoseCell) -> tuple[PoseCell, PoseCell] | None:
    """Bisect the longest normalized side; ties use the lowest dimension."""
    dimension = int(np.argmax(cell.widths))
    midpoint = cell.lower[dimension] + cell.widths[dimension] * 0.5
    if midpoint <= cell.lower[dimension] or midpoint >= cell.upper[dimension]:
        return None
    left_upper, right_lower = cell.upper.copy(), cell.lower.copy()
    left_upper[dimension] = midpoint
    right_lower[dimension] = midpoint
    left = PoseCell(cell.rotation_chart, cell.translation_axis, cell.translation_sign,
                    cell.lower, left_upper, cell.depth+1, cell.cell_id, f"{cell.cell_id}d{dimension}0")
    right = PoseCell(cell.rotation_chart, cell.translation_axis, cell.translation_sign,
                     right_lower, cell.upper, cell.depth+1, cell.cell_id, f"{cell.cell_id}d{dimension}1")
    return left, right


def cell_eta(cell: PoseCell) -> float:
    """A conservative double-precision slow-envelope radius from scheme §10.2."""
    h = cell.halfwidth
    return float(min(2., 2.*np.linalg.norm(h[:3]) + np.linalg.norm(h[3:])))


def center_essential(cell: PoseCell) -> NDArray[np.float64]:
    rotation, translation = decode_pose(cell, cell.center)
    return essential_from_pose(rotation, translation)

