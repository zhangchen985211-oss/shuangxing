"""Essential geometry under the fixed column-vector convention X_B = R X_A + t.

Quaternions have order (w, x, y, z).  Both the quaternion and the translation
direction are normalized before constructing E = [t]_x R.  Consequently its
operator norm is one and its Frobenius norm is sqrt(2); baseline length is not
observable.  E and -E have the same objective, but their pose branches must be
checked against the original *oriented* bearing rays for positive depths.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial.transform import Rotation


def unit_vector(value: ArrayLike) -> NDArray[np.float64]:
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape[-1:] != (3,) or not np.all(np.isfinite(vector)):
        raise ValueError("Expected finite vectors with last dimension three")
    norm = np.linalg.norm(vector, axis=-1, keepdims=True)
    if np.any(norm <= np.finfo(float).tiny):
        raise ValueError("Cannot normalize a zero vector")
    return vector / norm


def normalize_quaternion(value: ArrayLike) -> NDArray[np.float64]:
    quaternion = np.asarray(value, dtype=np.float64)
    if quaternion.shape != (4,) or not np.all(np.isfinite(quaternion)):
        raise ValueError("Expected a finite quaternion in (w,x,y,z) order")
    norm = float(np.linalg.norm(quaternion))
    if norm <= np.finfo(float).tiny:
        raise ValueError("Cannot normalize a zero quaternion")
    quaternion = quaternion / norm
    # The largest component also fixes the sign stably at rotations of pi.
    if quaternion[int(np.argmax(np.abs(quaternion)))] < 0:
        quaternion = -quaternion
    return quaternion


def rotation_from_quaternion(value: ArrayLike) -> NDArray[np.float64]:
    w, x, y, z = normalize_quaternion(value)
    return np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ])


def quaternion_from_rotation(rotation: ArrayLike) -> NDArray[np.float64]:
    rotation = np.asarray(rotation, dtype=np.float64)
    if rotation.shape != (3, 3) or not np.all(np.isfinite(rotation)):
        raise ValueError("Expected a finite 3 by 3 rotation")
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-8, rtol=0) or not np.isclose(np.linalg.det(rotation), 1, atol=1e-8):
        raise ValueError("Rotation must belong to SO(3)")
    x, y, z, w = Rotation.from_matrix(rotation).as_quat()
    return normalize_quaternion([w, x, y, z])


def skew(value: ArrayLike) -> NDArray[np.float64]:
    x, y, z = np.asarray(value, dtype=np.float64)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def essential_from_pose(rotation: ArrayLike, translation: ArrayLike) -> NDArray[np.float64]:
    """Construct fixed-scale E, explicitly passing through a unit quaternion."""
    rotation = rotation_from_quaternion(quaternion_from_rotation(rotation))
    return skew(unit_vector(translation)) @ rotation


def essential_from_quaternion(quaternion: ArrayLike, translation: ArrayLike) -> NDArray[np.float64]:
    return skew(unit_vector(translation)) @ rotation_from_quaternion(quaternion)


def tangent_basis(bearing: ArrayLike) -> NDArray[np.float64]:
    """Deterministic [...,3,2] basis; ties choose the first coordinate axis.

    e1 is the projection of the coordinate axis least parallel to the ray and
    e2 = bearing cross e1.  This also works at negative or zero camera z.
    """
    bearing = unit_vector(bearing)
    axis = np.eye(3)[np.argmin(np.abs(bearing), axis=-1)]
    e1 = unit_vector(axis - np.sum(axis * bearing, axis=-1, keepdims=True) * bearing)
    e2 = np.cross(bearing, e1)
    return np.stack([e1, e2], axis=-1)


def project_essential(matrix: ArrayLike) -> NDArray[np.float64]:
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        raise ValueError("Expected a finite 3 by 3 matrix")
    left, singular, right = np.linalg.svd(matrix)
    if singular[0] <= np.finfo(float).tiny:
        raise ValueError("A zero matrix has no essential projection")
    # Project to (s,s,0), then fix the mandated scale to (1,1,0).
    return (left * np.array([1.0, 1.0, 0.0])) @ right


def decompose_essential(matrix: ArrayLike) -> list[tuple[NDArray, NDArray]]:
    """Return all four proper-rotation/translation-sign branches."""
    left, _, right = np.linalg.svd(project_essential(matrix))
    if np.linalg.det(left) < 0:
        left[:, 2] *= -1
    if np.linalg.det(right) < 0:
        right[2, :] *= -1
    w = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    translation = unit_vector(left[:, 2])
    r1 = rotation_from_quaternion(quaternion_from_rotation(left @ w @ right))
    r2 = rotation_from_quaternion(quaternion_from_rotation(left @ w.T @ right))
    return [(r1, translation.copy()), (r1, -translation), (r2, translation.copy()), (r2, -translation)]
