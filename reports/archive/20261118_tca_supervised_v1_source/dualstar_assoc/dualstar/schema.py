"""Algorithm-facing data objects. This module never reads evaluation truth."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


class InputError(ValueError):
    def __init__(self, reason: str, message: str) -> None:
        self.reason = reason
        super().__init__(message)


@dataclass(frozen=True)
class TrackletBatch:
    scene_id: str
    epochs: NDArray[np.int64]
    times_a_s: FloatArray
    times_b_s: FloatArray
    tracklet_ids_a: NDArray[np.int64]
    tracklet_ids_b: NDArray[np.int64]
    bearing_a: FloatArray
    bearing_b: FloatArray
    valid_a: NDArray[np.bool_]
    valid_b: NDArray[np.bool_]
    sigma_a_rad: FloatArray
    sigma_b_rad: FloatArray
    input_hash: str
    protocol_version: str = "dualstar-from-scratch-v1.1"
    normalization_adjustments: int = 0
    max_norm_error: float = 0.0
    covariance_a_tangent: FloatArray | None = None
    covariance_b_tangent: FloatArray | None = None
    quality_flags: dict = field(default_factory=dict)

    @property
    def k(self) -> int:
        return len(self.epochs)

    @property
    def n_a(self) -> int:
        return len(self.tracklet_ids_a)

    @property
    def n_b(self) -> int:
        return len(self.tracklet_ids_b)

    def core_reasons(
        self,
        n_supported: tuple[int, ...] = (5, 6, 7, 8),
        k_supported: tuple[int, ...] = (2, 3),
        time_tolerance_s: float = 1e-8,
    ) -> list[str]:
        reasons: list[str] = []
        if self.k not in k_supported:
            reasons.append("K_UNSUPPORTED")
        if self.n_a != self.n_b:
            reasons.append("TRACK_COUNT_MISMATCH")
        if self.n_a not in n_supported or self.n_b not in n_supported:
            reasons.append("N_UNSUPPORTED")
        if not np.all(self.valid_a) or not np.all(self.valid_b):
            reasons.append("MISSING_OBSERVATION")
        for times in (self.times_a_s, self.times_b_s):
            if times.shape[1] and np.any(np.ptp(times, axis=1) > time_tolerance_s):
                reasons.append("TIME_NOT_ALIGNED")
        if self.n_a and self.n_b:
            if np.any(np.abs(self.times_a_s[:, 0] - self.times_b_s[:, 0]) > time_tolerance_s):
                reasons.append("TIME_NOT_ALIGNED")
        sigmas = np.concatenate([self.sigma_a_rad[self.valid_a], self.sigma_b_rad[self.valid_b]])
        if len(sigmas) and not np.all(sigmas == sigmas[0]):
            reasons.append("SIGMA_POLICY_MISMATCH")
        return list(dict.fromkeys(reasons))

    def require_core(self, **kwargs) -> None:
        reasons = self.core_reasons(**kwargs)
        if reasons:
            raise InputError(reasons[0], ", ".join(reasons))
