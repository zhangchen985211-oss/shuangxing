"""Private provenance helpers for the v4.1 development-only preflight."""

from hashlib import sha256

import numpy as np
from scipy.optimize import linear_sum_assignment

# Predeclared engineering tolerances for this smoke test, not a release policy.
POLICY = {"epoch_s": 0., "position_m": 10., "velocity_m_s": .01,
          "rule": "base_rng_seed_or_exact_state_or_one_to_one_near_state_at_common_epoch"}


def signature(reference, targets):
    """Order-independent Cartesian (position, velocity) signature at epoch zero."""
    ref, rows = np.array(reference, dtype="<f8"), np.array(targets, dtype="<f8")
    if (ref.shape != (6,) or rows.ndim != 2 or rows.shape[1] != 6 or not 1 <= len(rows) <= 16
            or not np.isfinite(ref).all() or not np.isfinite(rows).all()):
        raise ValueError("Invalid family state geometry")
    ref[ref == 0.] = 0.  # Normalize signed zero; sorting is independent of target labels.
    rows[rows == 0.] = 0.
    rows = np.asarray(sorted(map(tuple, rows)), dtype="<f8")
    data = np.vstack((ref, rows)).astype("<f8", copy=False)
    return {"reference_state": ref.tolist(), "target_states": rows.tolist(),
            "state_sha256": sha256(data.tobytes(order="C")).hexdigest()}


def _near(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return ((np.linalg.norm(a[..., :3] - b[..., :3], axis=-1) <= POLICY["position_m"])
            & (np.linalg.norm(a[..., 3:] - b[..., 3:], axis=-1) <= POLICY["velocity_m_s"]))


def duplicate_reason(left, right):
    if left["base_seed"] == right["base_seed"]:
        return "BASE_SEED_REUSED"
    if left["state_sha256"] == right["state_sha256"]:
        return "EXACT_BASE_STATE"
    a, b = np.asarray(left["target_states"]), np.asarray(right["target_states"])
    if a.shape != b.shape or not _near(left["reference_state"], right["reference_state"]):
        return None
    admissible = _near(a[:, None, :], b[None, :, :])
    i, j = linear_sum_assignment(~admissible)
    return "NEAR_BASE_STATE" if admissible[i, j].all() else None


def audit_families(legacy, development):
    """Reject each dev family against every reconstructed old and earlier dev family."""
    seen = list(legacy)
    comparisons, conflicts = 0, []
    for row in development:
        for ref in seen:
            comparisons += 1
            reason = duplicate_reason(row, ref)
            if reason:
                conflicts.append({"family": row["family_id"], "against": ref["family_id"],
                                  "against_namespace": ref["namespace"], "reason": reason})
        seen.append(row)
    return {"legacy_family_count": len(legacy), "development_family_count": len(development),
            "comparisons": comparisons, "conflicts": conflicts}
