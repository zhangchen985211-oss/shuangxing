"""Fresh-input numerical checks for G0 candidates; no optimizer or truth read."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from dualstar.io.v3_reader import read_scene


def verify_candidate(path: Path, result: dict, *, v_floor: float, normalization_tolerance: float) -> dict:
    """Reconstruct E, cost and oriented-ray depths from a saved pose and IDs.

    This is a float64 consistency check of a candidate, not an identity or
    continuous-global certificate. It does not consume cached fit objects.
    """
    batch = read_scene(path, normalization_tolerance=normalization_tolerance)
    if batch.input_hash != result.get("input_hash"):
        raise ValueError("Input hash changed before candidate verification")
    pairs = result.get("predicted_mapping", [])
    mapping = {int(a): int(b) for a, b in pairs}
    a_ids, b_ids = batch.tracklet_ids_a.tolist(), batch.tracklet_ids_b.tolist()
    if len(pairs) != len(a_ids) or set(mapping) != set(a_ids) or set(mapping.values()) != set(b_ids):
        raise ValueError("Candidate is not a complete bijection of explicit IDs")
    columns = [b_ids.index(mapping[a]) for a in a_ids]
    R = np.asarray(result["pose"]["R"], dtype=float)
    t = np.asarray(result["pose"]["t"], dtype=float)
    if R.shape != (3, 3) or t.shape != (3,) or not np.all(np.isfinite(R)) or not np.all(np.isfinite(t)):
        raise ValueError("Saved pose is not finite")
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-8, rtol=0) or abs(float(np.linalg.det(R)) - 1) > 1e-8:
        raise ValueError("Saved rotation does not belong to SO(3)")
    if abs(float(np.linalg.norm(t)) - 1) > 1e-8:
        raise ValueError("Saved translation direction is not unit length")
    x, y, z = t
    E = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]]) @ R
    a = batch.bearing_a.reshape(-1, 3)
    b = batch.bearing_b[:, columns].reshape(-1, 3)
    ea, etb = a @ E.T, b @ E
    residual = np.sum(b * ea, axis=1)
    # Projection onto the tangent plane avoids sharing the fit's basis code.
    ga = etb - np.sum(a * etb, axis=1, keepdims=True) * a
    gb = ea - np.sum(b * ea, axis=1, keepdims=True) * b
    variance = batch.sigma_a_rad.reshape(-1)**2 * np.sum(ga*ga, axis=1)
    variance += batch.sigma_b_rad[:, columns].reshape(-1)**2 * np.sum(gb*gb, axis=1)
    J = float(np.sum(residual**2 / np.maximum(variance, v_floor)))
    recorded = float(result["J"])
    if not np.isfinite(recorded) or not np.isfinite(J) or abs(J - recorded) > 1e-7 * max(1., abs(J), abs(recorded)):
        raise ValueError(f"Saved J failed numerical replay: saved={recorded}, replay={J}")
    depths = []
    conditions = []
    for ua, ub in zip(a, b):
        A = np.column_stack([R @ ua, -ub])
        depth, _, rank, singular = np.linalg.lstsq(A, -t, rcond=None)
        if rank != 2 or not np.all(np.isfinite(depth)) or np.any(depth <= 1e-9):
            raise ValueError("Saved pose failed oriented-ray positive-depth replay")
        depths.extend(depth.tolist())
        conditions.append(float(singular[0] / singular[-1]))
    return {
        "status": "passed", "kind": "fresh_input_float64_candidate_replay",
        "input_hash": batch.input_hash, "J": J,
        "q": J / (len(a) - 5) if len(a) > 5 else None,
        "depth_min": min(depths), "depth_condition_max": max(conditions),
        "identity_certified": False,
    }
