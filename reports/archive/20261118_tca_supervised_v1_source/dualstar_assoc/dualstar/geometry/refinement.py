"""Deterministic pose seeds and local SO(3) x S2 refinement for G0.

The routines intentionally return numerical candidates, never an identity
certificate.  OpenCV's five-point solver is fed only positive-z normalized
coordinates after a deterministic virtual-camera rotation.  Every returned
root is transformed back by E = Q_B.T E_virtual Q_A and checked on the
original, oriented bearing rays.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import time
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import least_squares, minimize
from scipy.spatial.transform import Rotation

from .essential import (
    decompose_essential,
    essential_from_pose,
    project_essential,
    quaternion_from_rotation,
    rotation_from_quaternion,
    skew,
    tangent_basis,
    unit_vector,
)
from .objective import (
    DEFAULT_V_FLOOR,
    ObjectiveValue,
    PairedObservations,
    evaluate_objective,
    residual_components,
    whitened_residuals,
)

try:  # OpenCV is optional to keep geometry importable in minimal environments.
    import cv2
except Exception:  # pragma: no cover - exercised when optional dependency absent
    cv2 = None


@dataclass(frozen=True)
class PoseCandidate:
    rotation: NDArray[np.float64]
    translation: NDArray[np.float64]
    E: NDArray[np.float64]
    objective: ObjectiveValue | None = None
    feasible: bool = False
    depths_a: NDArray[np.float64] | None = None
    depths_b: NDArray[np.float64] | None = None
    source: str = ""
    nfev: int = 0
    success: bool = True
    message: str = ""
    jacobian_singular_values: NDArray[np.float64] | None = None
    diagnostics: dict = field(default_factory=dict)


@dataclass(frozen=True)
class VirtualCamera:
    Q: NDArray[np.float64]
    axis_original: NDArray[np.float64]
    min_z: float


def _sha_seed(input_hash: str, mapping: Sequence[int], global_seed: int, seed_family: str, operation: str) -> int:
    """Stable 32-bit OpenCV/NumPy seed; method IDs are deliberately excluded."""
    payload = f"{input_hash}|{tuple(int(x) for x in mapping)}|{int(global_seed)}|{seed_family}|{operation}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") & 0x7FFFFFFF


def _best_hemisphere(vectors: NDArray[np.float64], *, margin: float = 1e-7) -> VirtualCamera | None:
    vectors = unit_vector(np.asarray(vectors, dtype=np.float64).reshape(-1, 3))
    if len(vectors) == 0:
        return None
    candidates: list[NDArray[np.float64]] = []
    total = np.sum(vectors, axis=0)
    if np.linalg.norm(total) > 1e-14:
        candidates.append(total / np.linalg.norm(total))
    candidates.extend(vectors)
    for i in range(len(vectors)):
        for j in range(i + 1, len(vectors)):
            pair = vectors[i] + vectors[j]
            if np.linalg.norm(pair) > 1e-14:
                candidates.append(pair / np.linalg.norm(pair))
    # The nearest point in conv(rays) supplies a max-margin hemisphere axis:
    # at the convex optimum y, every ray r satisfies r.y >= ||y||^2.
    if not candidates or max(float(np.min(vectors @ candidate)) for candidate in candidates) <= margin:
        simplex = minimize(
            lambda weights: float(np.sum((weights @ vectors) ** 2)),
            np.full(len(vectors), 1.0 / len(vectors)),
            method="SLSQP", bounds=[(0.0, 1.0)] * len(vectors),
            constraints={"type": "eq", "fun": lambda weights: float(np.sum(weights) - 1.0)},
            options={"ftol": 1e-14, "maxiter": 100},
        )
        if simplex.success:
            point = simplex.x @ vectors
            if np.linalg.norm(point) > 1e-14:
                candidates.append(point / np.linalg.norm(point))
    candidates.extend(np.eye(3))
    # Include signs; maximizing the minimum dot product finds a safe open cap
    # for the usual small correspondence sets without invoking random search.
    candidates.extend(-np.eye(3))
    scored = []
    for candidate in candidates:
        candidate = unit_vector(candidate)
        scored.append((float(np.min(vectors @ candidate)), tuple(np.round(candidate, 15)), candidate))
    scored.sort(key=lambda item: (-item[0], item[1]))
    score, _, axis = scored[0]
    if score <= margin:
        return None
    # Q maps original rays into virtual coordinates and its third row is axis^T.
    coordinate = np.eye(3)[int(np.argmin(np.abs(axis)))]
    e1 = unit_vector(coordinate - axis * float(coordinate @ axis))
    e2 = np.cross(axis, e1)
    Q = np.stack([e1, e2, axis], axis=0)
    if np.linalg.det(Q) < 0:
        Q[1] *= -1
    return VirtualCamera(Q, axis, score)


def virtual_camera_for_bearings(bearings: ArrayLike) -> VirtualCamera | None:
    """Public deterministic virtual-camera construction for tests and diagnostics."""
    return _best_hemisphere(np.asarray(bearings, dtype=np.float64))


def _as_cv_essential_roots(value: NDArray) -> list[NDArray[np.float64]]:
    if value is None:
        return []
    value = np.asarray(value, dtype=np.float64)
    if value.size == 0:
        return []
    if value.shape == (3, 3):
        return [value]
    if value.ndim == 2 and value.shape[1] == 3 and value.shape[0] % 3 == 0:
        return [value[i:i + 3] for i in range(0, value.shape[0], 3)]
    if value.ndim == 2 and value.shape[0] == 3 and value.shape[1] % 3 == 0:
        return [value[:, i:i + 3] for i in range(0, value.shape[1], 3)]
    return []


def _five_point_matrix(
    bearing_a: NDArray[np.float64], bearing_b: NDArray[np.float64],
    *, seed: int,
) -> tuple[list[NDArray[np.float64]], dict]:
    """Return all roots exposed by OpenCV and virtual-camera diagnostics."""
    if cv2 is None:
        return [], {"status": "opencv_unavailable"}
    virtual_a = _best_hemisphere(bearing_a)
    virtual_b = _best_hemisphere(bearing_b)
    if virtual_a is None or virtual_b is None:
        return [], {"status": "no_safe_positive_z_halfspace"}
    ua = (virtual_a.Q @ np.asarray(bearing_a).T).T
    ub = (virtual_b.Q @ np.asarray(bearing_b).T).T
    if np.any(ua[:, 2] <= 1e-7) or np.any(ub[:, 2] <= 1e-7):
        return [], {"status": "virtual_z_near_zero"}
    points_a = ua[:, :2] / ua[:, 2:3]
    points_b = ub[:, :2] / ub[:, 2:3]
    # OpenCV has a process-global RNG. Setting it here makes the fixed seed
    # contract explicit; G0 itself is single-threaded.
    cv2.setRNGSeed(int(seed))
    try:
        result, _ = cv2.findEssentialMat(
            points_a.astype(np.float64), points_b.astype(np.float64),
            focal=1.0, pp=(0.0, 0.0), method=cv2.RANSAC,
            prob=0.999999, threshold=1e-9,
        )
    except Exception as exc:  # OpenCV may reject an exactly degenerate set.
        return [], {"status": "opencv_failed", "message": str(exc), "Q_A": virtual_a.Q.tolist(), "Q_B": virtual_b.Q.tolist()}
    roots: list[NDArray[np.float64]] = []
    for root in _as_cv_essential_roots(result):
        try:
            root = project_essential(root)
            roots.append(virtual_b.Q.T @ root @ virtual_a.Q)
        except (ValueError, np.linalg.LinAlgError):
            continue
    return roots, {
        "status": "ok" if roots else "no_root",
        "Q_A": virtual_a.Q.tolist(), "Q_B": virtual_b.Q.tolist(),
        "min_z_A": virtual_a.min_z, "min_z_B": virtual_b.min_z,
        "roots": len(roots),
    }


def design_matrix(observations: PairedObservations) -> NDArray[np.float64]:
    """Rows are kron(u_A,u_B), so A @ E.ravel(order='F') gives residuals."""
    return (observations.bearing_a[:, :, None] * observations.bearing_b[:, None, :]).reshape(-1, 9)


def linear_essential_seed(observations: PairedObservations) -> tuple[NDArray[np.float64], dict]:
    """SVD seed using E.ravel(order='F') and row kron(u_A,u_B)."""
    A = design_matrix(observations)
    # A single epoch has fewer than nine rows; keep the right nullspace.
    _, singular, vh = np.linalg.svd(A, full_matrices=A.shape[0] < 9)
    E_raw = vh[-1].reshape((3, 3), order="F")
    E = project_essential(E_raw)
    return E, {"singular_values": singular.tolist(), "rank": int(np.sum(singular > max(singular[0] * 1e-12, 1e-15)))}


def pose_seeds(
    observations: PairedObservations,
    *, input_hash: str = "", global_seed: int = 20261117,
    seed_family: str = "shared_mapping_fit_v1",
    five_point_subsets: int = 16,
    deadline: float | None = None,
) -> tuple[list[tuple[NDArray, NDArray, str]], dict]:
    """Create deterministic linear and (when possible) five-point pose seeds."""
    if deadline is not None and time.monotonic() >= deadline:
        return [], {"timed_out": True, "linear": False, "five_point_subsets": 0}
    seeds: list[tuple[NDArray, NDArray, str]] = []
    diagnostics: dict = {"timed_out": False, "linear": False, "five_point_subsets": 0, "five_point_roots": 0, "virtual_cameras": []}
    try:
        E, linear_diagnostics = linear_essential_seed(observations)
        diagnostics["linear"] = linear_diagnostics
        for R, t in decompose_essential(E):
            seeds.append((R, t, "linear"))
    except (ValueError, np.linalg.LinAlgError) as exc:
        diagnostics["linear_error"] = str(exc)
    if len(observations.bearing_a) < 5 or five_point_subsets <= 0 or cv2 is None:
        return _deduplicate_seeds(seeds), diagnostics
    total = math.comb(len(observations.bearing_a), 5)
    count = min(int(five_point_subsets), total)
    seed_value = _sha_seed(input_hash, observations.mapping, global_seed, seed_family, "five_point_subset_table")
    rng = np.random.default_rng(seed_value)
    if total <= max(10_000, 4 * count):
        subset_list = list(itertools.combinations(range(len(observations.bearing_a)), 5))
        order = rng.permutation(len(subset_list))[:count]
        subsets = [subset_list[int(i)] for i in order]
    else:
        subsets = []
        seen = set()
        while len(subsets) < count:
            subset = tuple(sorted(int(i) for i in rng.choice(len(observations.bearing_a), size=5, replace=False)))
            if subset not in seen:
                seen.add(subset)
                subsets.append(subset)
    for subset in subsets:
        if deadline is not None and time.monotonic() >= deadline:
            diagnostics["timed_out"] = True
            break
        diagnostics["five_point_subsets"] += 1
        subset_a = observations.bearing_a[list(subset)]
        subset_b = observations.bearing_b[list(subset)]
        roots, root_diagnostics = _five_point_matrix(
            subset_a, subset_b,
            seed=_sha_seed(input_hash, observations.mapping, global_seed, seed_family, f"five_point_opencv_{subset}"),
        )
        diagnostics["virtual_cameras"].append({"subset": list(subset), **root_diagnostics})
        diagnostics["five_point_roots"] += len(roots)
        for root in roots:
            try:
                for R, t in decompose_essential(root):
                    seeds.append((R, t, f"five_point:{subset}"))
            except (ValueError, np.linalg.LinAlgError):
                continue
    diagnostics["seed_family"] = seed_family
    diagnostics["subset_seed"] = seed_value
    return _deduplicate_seeds(seeds), diagnostics


def _deduplicate_seeds(seeds: Iterable[tuple[NDArray, NDArray, str]], *, tolerance: float = 1e-7) -> list[tuple[NDArray, NDArray, str]]:
    result: list[tuple[NDArray, NDArray, str]] = []
    for R, t, source in seeds:
        if any(np.linalg.norm(R - old_R) < tolerance and np.linalg.norm(t - old_t) < tolerance for old_R, old_t, _ in result):
            continue
        result.append((R, unit_vector(t), source))
    return result


def _depths(rotation: NDArray, translation: NDArray, observations: PairedObservations) -> tuple[NDArray, NDArray, dict]:
    # Analytic two-column least squares for [R u_A, -u_B] lambda = -t.
    # sin(angle)^2 via cross products avoids 1-dot^2 cancellation near zero
    # parallax. Such directions are explicitly marked unstable rather than
    # silently assigning a favorable sign to an unconstrained depth.
    ru = observations.bearing_a @ rotation.T
    ub = observations.bearing_b
    cosine = np.clip(np.sum(ru * ub, axis=1), -1.0, 1.0)
    sine = np.linalg.norm(np.cross(ru, ub), axis=1)
    stable = sine > 1e-10
    denominator = np.where(stable, sine*sine, 1.0)
    rat = ru @ translation
    bt = ub @ translation
    depths_a = np.where(stable, (-rat + cosine * bt) / denominator, np.nan)
    depths_b = np.where(stable, (bt - cosine * rat) / denominator, np.nan)
    condition = np.where(stable, (1 + np.abs(cosine)) / np.maximum(sine, 1e-300), np.inf)
    finite = np.isfinite(depths_a) & np.isfinite(depths_b)
    max_condition = float(np.max(condition)) if len(condition) else float("inf")
    diagnostics = {
        "depth_min": float(np.min(np.r_[depths_a[finite], depths_b[finite]])) if np.any(finite) else None,
        "depth_max": float(np.max(np.r_[depths_a[finite], depths_b[finite]])) if np.any(finite) else None,
        "depth_rank_min": 2 if np.all(stable) else 1,
        "depth_condition_max": max_condition if np.isfinite(max_condition) else None,
        "depth_ill_conditioned": bool(not np.isfinite(max_condition) or max_condition > 1e10),
        "parallax_sine_min": float(np.min(sine)) if len(sine) else None,
        "depth_residual_max": None,
    }
    if np.any(finite):
        residual = depths_a[finite, None] * ru[finite] - depths_b[finite, None] * ub[finite] + translation
        diagnostics["depth_residual_max"] = float(np.max(np.linalg.norm(residual, axis=1)))
    return depths_a, depths_b, diagnostics


def check_positive_depth(
    rotation: NDArray, translation: NDArray, observations: PairedObservations,
    *, margin: float = 1e-9,
) -> tuple[bool, NDArray, NDArray, dict]:
    depths_a, depths_b, diagnostics = _depths(rotation, translation, observations)
    finite = np.isfinite(depths_a) & np.isfinite(depths_b)
    feasible = bool(np.all(finite) and np.all(depths_a > margin) and np.all(depths_b > margin))
    diagnostics["positive_depth"] = feasible
    diagnostics["depth_margin"] = float(margin)
    return feasible, depths_a, depths_b, diagnostics


def _parameter_pose(rotation0: NDArray, translation0: NDArray, delta: NDArray, tangent_t: NDArray) -> tuple[NDArray, NDArray]:
    rotation = Rotation.from_rotvec(np.asarray(delta[:3], dtype=float)).as_matrix() @ rotation0
    translation = unit_vector(translation0 + tangent_t @ np.asarray(delta[3:], dtype=float))
    return rotation, translation


def _left_rotation_jacobian(rotvec: NDArray) -> NDArray:
    theta2 = float(rotvec @ rotvec)
    matrix = skew(rotvec)
    if theta2 < 1e-10:
        a = 0.5 - theta2 / 24 + theta2*theta2 / 720
        b = 1 / 6 - theta2 / 120 + theta2*theta2 / 5040
    else:
        theta = math.sqrt(theta2)
        a = (1 - math.cos(theta)) / theta2
        b = (theta - math.sin(theta)) / (theta2 * theta)
    return np.eye(3) + a * matrix + b * (matrix @ matrix)


def local_residual_jacobian(
    observations: PairedObservations, rotation0: NDArray, translation0: NDArray,
    delta: NDArray, *, v_floor: float = DEFAULT_V_FLOOR,
) -> tuple[NDArray, NDArray]:
    """Analytic local Jacobian, independently tested against centered differences."""
    translation0 = unit_vector(translation0)
    basis = tangent_basis(translation0)
    rotation, translation = _parameter_pose(rotation0, translation0, delta, basis)
    E = essential_from_pose(rotation, translation)
    residual, variance, whitened = residual_components(E, observations, v_floor=v_floor)
    left_jac = _left_rotation_jacobian(np.asarray(delta[:3], dtype=float))
    translation_raw = translation0 + basis @ np.asarray(delta[3:], dtype=float)
    dt = (np.eye(3) - np.outer(translation, translation)) @ basis / np.linalg.norm(translation_raw)
    derivatives = [skew(translation) @ skew(left_jac[:, i]) @ rotation for i in range(3)]
    derivatives.extend(skew(dt[:, i]) @ rotation for i in range(2))
    ea = observations.bearing_a @ E.T
    etb = observations.bearing_b @ E
    ga = np.einsum("mji,mj->mi", observations.tangent_a, etb)
    gb = np.einsum("mji,mj->mi", observations.tangent_b, ea)
    safe = np.maximum(variance, v_floor)
    jacobian = np.empty((observations.m, 5), dtype=float)
    for i, derivative in enumerate(derivatives):
        dea = observations.bearing_a @ derivative.T
        detb = observations.bearing_b @ derivative
        dr = np.sum(observations.bearing_b * dea, axis=1)
        dga = np.einsum("mji,mj->mi", observations.tangent_a, detb)
        dgb = np.einsum("mji,mj->mi", observations.tangent_b, dea)
        dv = 2 * (
            observations.sigma_a_rad**2 * np.sum(ga * dga, axis=1)
            + observations.sigma_b_rad**2 * np.sum(gb * dgb, axis=1)
        )
        jacobian[:, i] = dr / np.sqrt(safe) - 0.5 * residual * np.where(variance > v_floor, dv, 0) / safe**1.5
    return whitened, jacobian


def refine_pose(
    observations: PairedObservations,
    rotation: NDArray,
    translation: NDArray,
    *,
    v_floor: float = DEFAULT_V_FLOOR,
    max_nfev: int = 200,
    ftol: float = 1e-10,
    xtol: float = 1e-10,
    gtol: float = 1e-10,
    deadline: float | None = None,
    source: str = "",
) -> PoseCandidate:
    """Least-squares refine five local coordinates and return a diagnostic candidate."""
    rotation0 = np.asarray(rotation, dtype=float)
    translation0 = unit_vector(translation)
    tangent_t = tangent_basis(translation0)
    start = time.monotonic()

    # Keep the best *feasible* evaluated point, not only scipy's last accepted
    # iterate, so a hard budget cannot discard a better in-progress candidate.
    best_delta = np.zeros(5, dtype=float)
    best_feasible_delta: NDArray | None = None
    best_J = float("inf")
    best_feasible_J = float("inf")
    residual_calls = 0

    def residual(delta: NDArray) -> NDArray:
        nonlocal best_delta, best_feasible_delta, best_J, best_feasible_J, residual_calls
        if deadline is not None and time.monotonic() >= deadline:
            # Raising from the residual reliably stops scipy while preserving
            # the best available start pose in the caller's result.
            raise TimeoutError("G0 deadline reached during local refinement")
        current_rotation, current_translation = _parameter_pose(rotation0, translation0, delta, tangent_t)
        z = whitened_residuals(essential_from_pose(current_rotation, current_translation), observations, v_floor=v_floor)
        residual_calls += 1
        cost = float(z @ z)
        if np.isfinite(cost) and cost < best_J:
            best_J = cost
            best_delta = np.array(delta, copy=True)
        if np.isfinite(cost) and cost < best_feasible_J:
            positive, _, _, _ = check_positive_depth(current_rotation, current_translation, observations)
            if positive:
                best_feasible_J = cost
                best_feasible_delta = np.array(delta, copy=True)
        return z

    def jacobian(delta: NDArray) -> NDArray:
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("G0 deadline reached during local Jacobian")
        return local_residual_jacobian(observations, rotation0, translation0, delta, v_floor=v_floor)[1]

    success = True
    message = ""
    nfev = 0
    delta = np.zeros(5, dtype=float)
    result = None
    try:
        result = least_squares(
            residual, delta, jac=jacobian, method="trf", max_nfev=int(max_nfev),
            ftol=ftol, xtol=xtol, gtol=gtol,
        )
        delta = np.asarray(result.x, dtype=float)
        success = bool(result.success) and np.all(np.isfinite(delta))
        message = str(result.message)
        nfev = int(result.nfev)
    except TimeoutError as exc:
        success = False
        message = str(exc)
        nfev = residual_calls
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        success = False
        message = str(exc)
        nfev = residual_calls
    # Prefer the best feasible evaluated point even if an unconstrained local
    # minimum drifted into a branch with nonpositive depths.
    if best_feasible_delta is not None:
        delta = best_feasible_delta
    elif np.isfinite(best_J):
        delta = best_delta
    current_rotation, current_translation = _parameter_pose(rotation0, translation0, delta, tangent_t)
    E = essential_from_pose(current_rotation, current_translation)
    try:
        objective = evaluate_objective(E, observations, v_floor=v_floor)
    except (ValueError, FloatingPointError):
        objective = None
    feasible, depths_a, depths_b, depth_diagnostics = check_positive_depth(current_rotation, current_translation, observations)
    singular_values = None
    if residual_calls:
        try:
            singular_values = np.linalg.svd(local_residual_jacobian(observations, rotation0, translation0, delta, v_floor=v_floor)[1], compute_uv=False)
        except (ValueError, np.linalg.LinAlgError):
            singular_values = None
    diagnostics = dict(depth_diagnostics)
    diagnostics["elapsed_s"] = time.monotonic() - start
    diagnostics["solver_success"] = success
    diagnostics["solver_message"] = message
    if singular_values is not None:
        diagnostics["jacobian_singular_values"] = singular_values.tolist()
        condition = float(singular_values[0] / singular_values[-1]) if singular_values[-1] > 1e-15 else float("inf")
        diagnostics["jacobian_condition"] = condition if np.isfinite(condition) else None
        diagnostics["jacobian_ill_conditioned"] = bool(not np.isfinite(condition) or condition > 1e10)
    diagnostics["residual_calls"] = int(residual_calls)
    diagnostics["stopped_by_deadline"] = "deadline" in message.lower()
    return PoseCandidate(
        current_rotation, current_translation, E, objective, feasible,
        depths_a, depths_b, source, nfev, success, message,
        singular_values, diagnostics,
    )


def fit_mapping(
    observations: PairedObservations,
    *, input_hash: str = "", global_seed: int = 20261117,
    seed_family: str = "shared_mapping_fit_v1",
    five_point_subsets: int = 16, max_nfev: int = 200,
    ftol: float = 1e-10, xtol: float = 1e-10, gtol: float = 1e-10,
    v_floor: float = DEFAULT_V_FLOOR, deadline: float | None = None,
    extra_seeds: Iterable[tuple[NDArray, NDArray, str]] = (),
) -> tuple[PoseCandidate | None, PoseCandidate | None, dict]:
    """Fit all deterministic and caller-supplied seeds; return feasible and best-any candidates."""
    seeds, seed_diagnostics = pose_seeds(
        observations, input_hash=input_hash, global_seed=global_seed,
        seed_family=seed_family, five_point_subsets=five_point_subsets, deadline=deadline,
    )
    supplied_seeds = list(extra_seeds)
    seeds = _deduplicate_seeds([*seeds, *supplied_seeds])
    seed_diagnostics["extra_seeds_supplied"] = len(supplied_seeds)
    best_feasible: PoseCandidate | None = None
    best_any: PoseCandidate | None = None
    fits = 0
    attempts = []
    timed_out = bool(seed_diagnostics.get("timed_out"))
    for rotation, translation, source in seeds:
        if deadline is not None and time.monotonic() >= deadline:
            timed_out = True
            break
        candidate = refine_pose(
            observations, rotation, translation, v_floor=v_floor,
            max_nfev=max_nfev, deadline=deadline, source=source,
            ftol=ftol, xtol=xtol, gtol=gtol,
        )
        fits += 1
        attempts.append({
            "source": source,
            "nfev": candidate.nfev,
            "residual_calls": candidate.diagnostics.get("residual_calls", 0),
            "success": candidate.success,
            "message": candidate.message,
            "feasible": candidate.feasible,
            "J": candidate.objective.J if candidate.objective is not None and np.isfinite(candidate.objective.J) else None,
        })
        if candidate.objective is None:
            continue
        if best_any is None or candidate.objective.J < best_any.objective.J:
            best_any = candidate
        if candidate.feasible and (best_feasible is None or candidate.objective.J < best_feasible.objective.J):
            best_feasible = candidate
        if not candidate.success and "deadline" in candidate.message.lower():
            timed_out = True
            break
    diagnostics = {
        "seed": seed_diagnostics,
        "seeds_total": len(seeds),
        "fits": fits,
        "nfev_total": sum(attempt["nfev"] for attempt in attempts),
        "failed_fits": sum(not attempt["success"] for attempt in attempts),
        "fit_attempts": attempts,
        "timed_out": timed_out,
        "best_any_feasible": best_any.feasible if best_any else False,
        "completed": not timed_out and fits == len(seeds) and bool(seeds),
    }
    return best_feasible, best_any, diagnostics


