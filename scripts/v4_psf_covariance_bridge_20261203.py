"""Conservatively export a calibrated two-centroid covariance to v4 locations.

Coordinates are (u0, v0, u1, v1) in the original detection-slot order.  For
the supplied SPD covariance C, let D = diag(C11, C22) and
R = C11**(-1/2) C12 C22**(-1/2).  Write rho = ||R||_2 and alpha = 1 + rho.
Whitening C by D gives [[I, R], [R.T, I]], with eigenvalues 1 +/- sigma_i(R).
Consequently B = alpha D satisfies B - C >= 0; alpha is the least common
block inflation giving this bound.  Cholesky whitening computes the same
singular values as symmetric-square-root whitening, up to orthogonal factors.
Only an upward nextafter of alpha is allowed when its addition rounds down;
there is no fitted scale, noise floor, or empirical covariance correction.

For point i, use dualstar.f0._bearing's ray b_i and basis E_i.  With
r_i = inverse_k @ [u_i, v_i, 1], the pixel-to-local-tangent Jacobian is

    J_i = E_i.T (I - b_i b_i.T) inverse_k[:, :2] / ||r_i||
        = E_i.T inverse_k[:, :2] / ||r_i||.

The second equality follows from E_i.T b_i = 0 and is exactly F0's
convention, also checked by io.v4_tracklets._measurement.  For
G = diag(J_0, J_1), export both C_t = G C G.T and B_t = G B G.T.
In particular, C_t's off-diagonal block is J_0 C12 J_1.T, not zero.
Congruence preserves B_t - C_t >= 0.  Locations carry B's diagonal blocks
and B_t's corresponding blocks; C and C_t retain the original joint model.

The reported dominance eigenvalues are lambda_min((B-C)/s), where
s = max(||B||_2, ||C||_2), separately in pixel and tangent coordinates.
Validation allows only 8*n*float64-epsilon of relative eigensolver roundoff
(n=4), independent of physical units.  Numerically non-SPD or unrepresentable
results raise ValueError rather than being repaired or silently regularized.

For centered Gaussian errors with covariance C, e.T inv(B) e is no greater
than e.T inv(C) e, so a chi-square(4) ellipsoid using B has at least its
nominal joint coverage.  The tangent claim is for this first-order local
propagation, not an exact nonlinear confidence region on the sphere.
The caller supplies an already calibrated C and actual residual_rms_adu;
residuals are deliberately absent here.  Camera frame bounds require the
caller's PublicCamera.  Inputs are copied and never modified; outputs are
ordinary JSON-compatible numbers and lists.
"""

from __future__ import annotations

import numpy as np

from dualstar.f0 import _bearing


__all__ = ["export_pair"]
_RELATIVE_ROUNDOFF = 8 * 4 * np.finfo(np.float64).eps


def _array(value, shape, name):
    try:
        raw = np.asarray(value)
        if raw.shape != shape or raw.dtype.kind not in "iuf":
            raise ValueError
        result = np.array(raw, dtype=np.float64, copy=True)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"{name} must be a real numeric array of shape {shape}") from exc
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain only finite values")
    return result


def _require_spd(matrix, name):
    if not np.isfinite(matrix).all() or not np.array_equal(matrix, matrix.T):
        raise ValueError(f"{name} must be finite and exactly symmetric")
    scale = float(np.max(np.abs(matrix)))
    if scale == 0:
        raise ValueError(f"{name} must be positive definite")
    normalized = matrix / scale
    if np.linalg.eigvalsh(normalized)[0] <= 0:
        raise ValueError(f"{name} must be numerically positive definite")
    np.linalg.cholesky(normalized)
    return normalized


def _symmetric(matrix):
    return 0.5 * matrix + 0.5 * matrix.T


def _dominance_relative(joint, exported, name):
    # Normalize before subtracting or taking eigenvalues, including at tiny
    # covariance scales where an absolute PSD tolerance would be meaningless.
    entry_scale = max(float(np.max(np.abs(joint))), float(np.max(np.abs(exported))))
    c, b = joint / entry_scale, exported / entry_scale
    spectral_scale = max(np.linalg.eigvalsh(c)[-1], np.linalg.eigvalsh(b)[-1])
    minimum = float(np.linalg.eigvalsh(_symmetric(b - c) / spectral_scale)[0])
    if not np.isfinite(minimum) or minimum < -_RELATIVE_ROUNDOFF:
        raise ValueError(f"{name}: exported covariance does not dominate joint covariance")
    return minimum


def export_pair(points_px, joint_covariance_px2, inverse_k) -> dict:
    """Return two ordered locations and the original/conservative 4D covariances.

    Require finite real arrays of shapes (2, 2), (4, 4), (3, 3), a symmetric
    positive-definite covariance, and a nonsingular camera map giving forward
    rays.  Invalid inputs or unrepresentable calculations raise ValueError.
    Neither residuals nor camera dimensions can be inferred by this function.
    """
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            return _export_pair(points_px, joint_covariance_px2, inverse_k)
    except (np.linalg.LinAlgError, FloatingPointError, OverflowError) as exc:
        raise ValueError("Covariance bridge calculation is singular or not representable") from exc


def _export_pair(points_px, joint_covariance_px2, inverse_k):
    points = _array(points_px, (2, 2), "points_px")
    joint = _array(joint_covariance_px2, (4, 4), "joint_covariance_px2")
    inverse = _array(inverse_k, (3, 3), "inverse_k")
    normalized = _require_spd(joint, "joint_covariance_px2")
    sign, logdet = np.linalg.slogdet(inverse)
    if sign == 0 or not np.isfinite(logdet):
        raise ValueError("inverse_k must be nonsingular")

    l0 = np.linalg.cholesky(normalized[:2, :2])
    l1 = np.linalg.cholesky(normalized[2:, 2:])
    cross = np.linalg.solve(l1, np.linalg.solve(l0, normalized[:2, 2:]).T).T
    rho = float(np.linalg.svd(cross, compute_uv=False)[0])
    if not np.isfinite(rho) or rho > 1 + _RELATIVE_ROUNDOFF:
        raise ValueError("joint_covariance_px2 has numerically invalid canonical correlation")
    alpha = 1.0 + rho
    if alpha - 1.0 < rho:
        alpha = float(np.nextafter(alpha, np.inf))
    exported = np.zeros((4, 4), dtype=np.float64)
    for start in (0, 2):
        exported[start:start + 2, start:start + 2] = alpha * joint[start:start + 2, start:start + 2]
    _require_spd(exported, "exported_block_covariance_px2")

    block_jacobian = np.zeros((4, 4), dtype=np.float64)
    locations = []
    for i, (u, v) in enumerate(points):
        block = slice(2 * i, 2 * i + 2)
        ray = inverse @ [u, v, 1.0]
        length = np.linalg.norm(ray)
        if not np.isfinite(length) or length <= 0 or ray[2] <= 0:
            raise ValueError("inverse_k and points_px must give finite nonzero forward rays")
        bearing, basis, _ = _bearing(float(u), float(v), exported[block, block], inverse)
        if not np.isfinite(bearing).all() or not np.isfinite(basis).all():
            raise ValueError("Invalid F0 bearing or tangent basis")
        block_jacobian[block, block] = basis.T @ inverse[:, :2] / length
        locations.append({"u": float(u), "v": float(v), "bearing": bearing.tolist(),
                          "tangent_basis": basis.tolist(), "covariance_px2": exported[block, block].tolist()})

    joint_tangent = _symmetric(block_jacobian @ joint @ block_jacobian.T)
    exported_tangent = _symmetric(block_jacobian @ exported @ block_jacobian.T)
    _require_spd(joint_tangent, "joint_covariance_tangent_rad2")
    _require_spd(exported_tangent, "exported_block_covariance_tangent_rad2")
    for i, location in enumerate(locations):
        block = slice(2 * i, 2 * i + 2)
        location["covariance_tangent_rad2"] = exported_tangent[block, block].tolist()

    return {"locations": locations, "joint_covariance_px2": joint.tolist(),
            "exported_block_covariance_px2": exported.tolist(),
            "joint_covariance_tangent_rad2": joint_tangent.tolist(),
            "exported_block_covariance_tangent_rad2": exported_tangent.tolist(),
            "rho": rho, "alpha": alpha,
            "dominance_min_eigenvalue_relative_px": _dominance_relative(joint, exported, "pixel dominance"),
            "dominance_min_eigenvalue_relative_tangent": _dominance_relative(
                joint_tangent, exported_tangent, "tangent dominance")}
