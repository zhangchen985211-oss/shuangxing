"""Track anonymous F0 localizations in one camera's optical tangent plane."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class TrackingConfig:
    innovation_gate_d2: float = 9.21
    max_speed_rad_s: float = 0.002
    max_step_rad: float = 0.02
    initial_velocity_sigma_rad_s: float = 0.0005
    acceleration_sigma_rad_s2: float = 0.00003
    miss_cost: float = 5.5
    birth_cost: float = 5.5
    ambiguity_cost_delta: float = 0.25
    max_missed_frames: int = 2
    stable_consecutive_hits: int = 3

    def __post_init__(self):
        scalars = (self.innovation_gate_d2, self.max_speed_rad_s, self.max_step_rad,
                   self.initial_velocity_sigma_rad_s, self.acceleration_sigma_rad_s2,
                   self.miss_cost, self.birth_cost, self.ambiguity_cost_delta)
        if (any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in scalars)
                or not 0 < self.max_step_rad < math.pi
                or self.miss_cost + self.birth_cost <= self.innovation_gate_d2 + self.ambiguity_cost_delta
                or type(self.max_missed_frames) is not int or not 0 <= self.max_missed_frames <= 2
                or type(self.stable_consecutive_hits) is not int or self.stable_consecutive_hits < 3):
            raise ValueError("Invalid F0 tracking configuration")


_I2 = np.eye(2)
_I4 = np.eye(4)


@dataclass(frozen=True)
class _Detection:
    peak: int
    bearing: np.ndarray
    xy: np.ndarray
    cov: np.ndarray
    merged: bool


def _detection(peak_id, peak):
    loc = peak["location"]
    b = np.asarray(loc["bearing"], dtype=np.float64)
    basis = np.asarray(loc["tangent_basis"], dtype=np.float64)
    cov = np.asarray(loc["covariance_tangent_rad2"], dtype=np.float64)
    if (b.shape != (3,) or basis.shape != (3, 2) or cov.shape != (2, 2)
            or any(not np.isfinite(x).all() for x in (b, basis, cov))
            or b[2] <= 0 or abs(np.linalg.norm(b) - 1) > 1e-8
            or not np.allclose(b @ basis, 0, rtol=0, atol=1e-8)
            or not np.allclose(basis.T @ basis, _I2, rtol=0, atol=1e-8)
            or not np.array_equal(cov, cov.T) or np.linalg.eigvalsh(cov)[0] <= 0):
        raise ValueError("Invalid bearing or tangent covariance in F0 localization")
    # This chart is centered on camera +z. Rotate and project each local noise ellipse into it.
    xy = b[:2] / b[2]
    j = (basis[:2] - xy[:, None] * basis[2]) / b[2]
    noise = j @ cov @ j.T
    if not np.isfinite(noise).all() or np.linalg.eigvalsh(noise)[0] <= 0:
        raise ValueError("Invalid projected F0 localization covariance")
    return _Detection(peak_id, b, xy, (noise + noise.T) / 2, peak["flags"]["merged"])


@dataclass
class _Track:
    track_id: int
    state: np.ndarray
    cov: np.ndarray
    last_bearing: np.ndarray
    last_time: float
    observations: list[list[int]] = field(default_factory=list)
    misses: int = 0
    streak: int = 1
    max_streak: int = 1
    end_reason: str = "end_of_window"

    @classmethod
    def start(cls, track_id, d, frame, t, cfg):
        cov = np.zeros((4, 4))
        cov[:2, :2] = d.cov
        cov[2:, 2:] = cfg.initial_velocity_sigma_rad_s**2 * _I2
        return cls(track_id, np.r_[d.xy, 0., 0.], cov, d.bearing, t, [[frame, d.peak]])

    def predict(self, dt, cfg):
        motion = _I4.copy()
        motion[:2, 2:] = dt * _I2
        acceleration = np.vstack((dt**2 / 2 * _I2, dt * _I2)) * cfg.acceleration_sigma_rad_s2
        self.state = motion @ self.state
        self.cov = motion @ self.cov @ motion.T + acceleration @ acceleration.T

    def cost(self, d, t, cfg):
        jump = math.atan2(np.linalg.norm(np.cross(self.last_bearing, d.bearing)), self.last_bearing @ d.bearing)
        if jump > min(cfg.max_step_rad, cfg.max_speed_rad_s * (t - self.last_time)):
            return np.inf
        diff = d.xy - self.state[:2]
        s = self.cov[:2, :2] + d.cov
        cost = float(diff @ np.linalg.solve(s, diff))
        return cost if cost <= cfg.innovation_gate_d2 else np.inf

    def update(self, d, frame, t):
        s = self.cov[:2, :2] + d.cov
        gain = np.linalg.solve(s, self.cov[:, :2].T).T
        self.state += gain @ (d.xy - self.state[:2])
        a = _I4.copy()
        a[:, :2] -= gain
        # Joseph update avoids cancellation of the measured position variance.
        cov = a @ self.cov @ a.T + gain @ d.cov @ gain.T
        self.cov = (cov + cov.T) / 2
        self.observations.append([frame, d.peak])
        self.last_bearing, self.last_time = d.bearing, t
        self.misses = 0
        self.streak += 1
        self.max_streak = max(self.max_streak, self.streak)

    def record(self, cfg):
        return {"track_id": self.track_id, "observations": self.observations,
                "max_consecutive_hits": self.max_streak, "stable": self.max_streak >= cfg.stable_consecutive_hits,
                "end_reason": self.end_reason}


def _assignment(costs, cfg):
    """Padded Hungarian assignment and the union of near-tied real links."""
    n, m = costs.shape
    if not n or not m:
        return {}, set(), set()
    matrix = np.full((n + m, n + m), np.inf)
    matrix[:n, :m] = costs
    matrix[np.arange(n), m + np.arange(n)] = cfg.miss_cost
    matrix[n + np.arange(m), np.arange(m)] = cfg.birth_cost
    matrix[n:, m:] = 0

    def solve():
        rows, cols = linear_sum_assignment(matrix)
        return {(int(i), int(j)) for i, j in zip(rows, cols) if i < n and j < m}, float(matrix[rows, cols].sum())

    links, total = solve()
    ambiguous_tracks, ambiguous_peaks = set(), set()
    # Find which chosen links any near-optimal real assignment can omit.
    for i, j in sorted(links):
        matrix[i, j] = np.inf
        _, value = solve()
        matrix[i, j] = costs[i, j]
        if value - total <= cfg.ambiguity_cost_delta:
            ambiguous_tracks.add(i)
            ambiguous_peaks.add(j)
    # Then find every near-optimal addition, not just whichever tied alternative Hungarian returns.
    may_omit_tracks, may_omit_peaks = ambiguous_tracks.copy(), ambiguous_peaks.copy()
    for i, j in zip(*np.nonzero(np.isfinite(costs))):
        if (i, j) in links or (i not in may_omit_tracks and j not in may_omit_peaks):
            continue
        # An added edge must displace a chosen edge: linking two unused endpoints would improve the optimum.
        mask = np.ones(n + m, dtype=bool)
        col_mask = mask.copy()
        mask[i], col_mask[j] = False, False
        reduced = matrix[np.ix_(mask, col_mask)]
        rows, cols = linear_sum_assignment(reduced)
        value = float(reduced[rows, cols].sum()) + costs[i, j]
        if value - total <= cfg.ambiguity_cost_delta:
            ambiguous_tracks.add(int(i))
            ambiguous_peaks.add(int(j))
    return dict(sorted(links)), ambiguous_tracks, ambiguous_peaks


def track_camera(frames, threshold: float, cfg: TrackingConfig = TrackingConfig()) -> dict:
    """Link contiguous exposures; observations are [frame, peak index] references, never predictions."""
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("Invalid F0 tracking threshold")
    tracks: list[_Track] = []
    active: list[_Track] = []
    events = []
    previous_frame, previous_time = None, None

    for entry in frames:
        frame, t = entry["frame"], entry["timestamp_s"]
        if (type(frame) is not int or frame < 0 or not math.isfinite(t)
                or (previous_frame is not None and (frame != previous_frame + 1 or t <= previous_time))):
            raise ValueError("F0 tracking requires contiguous frames and increasing exposure times")
        if previous_time is not None:
            for track in active:
                track.predict(t - previous_time, cfg)
        previous_frame, previous_time = frame, t

        def event(kind, **details):
            events.append({"kind": kind, "frame": frame, **details})

        detections, merged = [], []
        for j, peak in enumerate(entry["peaks"]):
            if peak["score"] < threshold:
                continue
            if peak["flags"]["merged"]:
                event("suspected_merge", peak=j)
            if peak["status"] == "ok":
                d = _detection(j, peak)
                (merged if d.merged else detections).append(d)

        remaining = []
        for track in active:
            if any(np.isfinite(track.cost(d, t, cfg)) for d in merged):
                track.end_reason = "suspected_merge"
                event("break", track_id=track.track_id, reason=track.end_reason)
            else:
                remaining.append(track)
        active = remaining
        costs = np.array([[track.cost(d, t, cfg) for d in detections] for track in active], dtype=np.float64)
        costs = costs.reshape(len(active), len(detections))
        links, ambiguous_tracks, ambiguous_peaks = _assignment(costs, cfg)
        if ambiguous_tracks:
            event("ambiguous_assignment", track_ids=[active[i].track_id for i in sorted(ambiguous_tracks)],
                  peaks=[detections[j].peak for j in sorted(ambiguous_peaks)])
        survivors = []
        for i, track in enumerate(active):
            if i in ambiguous_tracks:
                track.end_reason = "ambiguous_assignment"
                event("break", track_id=track.track_id, reason=track.end_reason)
                continue
            if i in links:
                if track.misses:
                    event("reconnect", track_id=track.track_id, missed_frames=track.misses)
                track.update(detections[links[i]], frame, t)
            else:
                track.misses += 1
                track.streak = 0
                event("miss", track_id=track.track_id, missed_frames=track.misses)
                if track.misses > cfg.max_missed_frames:
                    track.end_reason = "miss_limit"
                    event("break", track_id=track.track_id, reason=track.end_reason)
                    continue
            survivors.append(track)
        assigned = set(links.values()) | ambiguous_peaks
        for j, d in enumerate(detections):
            if j not in assigned:
                track = _Track.start(len(tracks), d, frame, t, cfg)
                tracks.append(track)
                survivors.append(track)
                event("birth", track_id=track.track_id, peak=d.peak)
        active = survivors

    return {"tracks": [track.record(cfg) for track in tracks], "events": events}


def select_original_tracks(tracking, frames, selected_frames):
    """Export only stable tracks with actual localizations at every selected epoch."""
    if len(selected_frames) not in (2, 3) or any(a >= b for a, b in zip(selected_frames, selected_frames[1:])):
        raise ValueError("Expected two or three increasing selected exposures")
    by_frame = {entry["frame"]: entry for entry in frames}
    eligible, rejected = [], []
    for track in tracking["tracks"]:
        indices = dict(track["observations"])
        missing = [i for i in selected_frames if i not in indices]
        tid = track["track_id"]
        if not track["stable"] or missing:
            rejected.append({"track_id": tid, "stable": track["stable"], "missing_selected_frames": missing})
            continue
        observations = []
        for i in selected_frames:
            entry = by_frame[i]
            observations.append({"frame": i, "timestamp_s": entry["timestamp_s"], "peak": indices[i],
                                 "location": entry["peaks"][indices[i]]["location"]})
        eligible.append({"track_id": tid, "observations": observations})
    return {"eligible": eligible, "rejected": rejected}
