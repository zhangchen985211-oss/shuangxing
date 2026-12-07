"""Isolated per-exposure affine epipolar proxy; no pose, truth, or I/O."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations
import math

import numpy as np

TIMES = tuple(range(44, 77, 2))
SIZES = (6, 7, 8)
SPREAD = 3.
FIT_CEILING = 4.
MAX_SUPPORTED = 32
TIE = 1.e-8


def chart(bearing, tangent, cov):
    if (bearing.shape[-1:] != (3,)
            or tangent.shape != (*bearing.shape, 2)
            or cov.shape != (*bearing.shape[:-1], 2, 2)
            or not all(np.isfinite(x).all() for x in (bearing, tangent, cov))
            or np.any(bearing[..., 2] <= 0.)):
        raise ValueError('Expected finite forward rays, tangent bases and covariances')
    q = bearing[..., :2] / bearing[..., 2, None]
    jac = (tangent[..., :2, :] - q[..., None] * tangent[..., 2:3, :]) / bearing[..., 2, None, None]
    v = jac @ cov @ np.swapaxes(jac, -1, -2)
    return q, (v + np.swapaxes(v, -1, -2)) / 2.


@lru_cache(maxsize=3)
def mappings(n):
    if n not in SIZES:
        raise ValueError('Expected N=6, 7, or 8')
    out = np.array(list(permutations(range(n))), dtype=np.intp)
    out.flags.writeable = False
    return out


def whiten(points, cov):
    p, c = np.asarray(points, dtype=float), np.asarray(cov, dtype=float)
    if (p.ndim != 3 or p.shape != (len(TIMES), p.shape[1], 2) or p.shape[1] not in SIZES
            or c.shape != (*p.shape, 2) or not np.isfinite(p).all() or not np.isfinite(c).all()
            or not np.array_equal(c, c.swapaxes(-1, -2))):
        raise ValueError('Expected finite complete 17-frame chart observations and symmetric covariances')
    # Validate each measurement, not just their potentially well-conditioned mean.
    np.linalg.cholesky(c)
    l = np.linalg.cholesky(c.mean(axis=1))
    return np.linalg.solve(l, (p - p.mean(axis=1, keepdims=True)).transpose(0, 2, 1)).transpose(0, 2, 1)


def _spectra(a, b, maps):
    """Eigenvalues of [A B_pi]^T[A B_pi], ascending, without constructing D."""
    aa, bb = a.T @ a, b.T @ b
    ab = a.T @ b[maps]
    gram = np.empty((len(maps), 4, 4))
    gram[:, :2, :2], gram[:, 2:, 2:] = aa, bb
    gram[:, :2, 2:], gram[:, 2:, :2] = ab, ab.swapaxes(-1, -2)
    eig = np.linalg.eigvalsh(gram)
    # Floating-point cancellation is possible for exact rank-3 cases.
    if not np.isfinite(eig).all() or np.any(eig[:, 0] < -64 * np.finfo(float).eps * eig[:, -1]):
        raise ValueError('Non-finite or non-positive-semidefinite Gram estimate')
    return np.maximum(eig[:, :2], 0.)


@dataclass(frozen=True)
class Costs:
    maps: np.ndarray
    score: np.ndarray
    frames_with_2d_spread: int
    raw_best: float

    def summary(self):
        ix = np.flatnonzero(self.score <= FIT_CEILING)
        if not self.frames_with_2d_spread >= 9:
            state = 'insufficient_2d_spread'
        elif not len(ix):
            state = 'no_affine_support'
        elif len(ix) > MAX_SUPPORTED:
            state = 'too_many_affine_hypotheses'
        else:
            state = 'affine_available'
        # Enumeration is lexical already; equal scores do not make an identity decision.
        rows = [{'mapping': self.maps[i].tolist(), 'score': float(self.score[i])}
                for i in ix[np.argsort(self.score[ix], kind='stable')]] if state == 'affine_available' else []
        return {'state': state, 'maps_supported': int(len(ix)), 'mapping_count': len(self.maps),
                'frames_with_2d_spread': self.frames_with_2d_spread,
                'best_median_score': _finite_or_none(self.score.min()),
                'raw_best_median_score': _finite_or_none(self.raw_best), 'supported': rows}


def _finite_or_none(x):
    return float(x) if math.isfinite(x) else None


def costs(points_a, cov_a, points_b, cov_b):
    a, b = whiten(points_a, cov_a), whiten(points_b, cov_b)
    if a.shape != b.shape:
        raise ValueError('Expected equal number of tracks on both sides')
    n = a.shape[1]
    maps = mappings(n)
    threshold = SPREAD**2 * (n - 1)
    raw = np.empty((len(TIMES), len(maps)))
    score = np.full_like(raw, np.inf)
    usable_frames = 0
    for k, (at, bt) in enumerate(zip(a, b, strict=True)):
        # Also save the unqualified optimum for loss-of-observability diagnostics.
        eig = _spectra(at, bt, maps)
        raw[k] = eig[:, 0] / (n - 4)
        if min(np.linalg.eigvalsh(at.T @ at)[0], np.linalg.eigvalsh(bt.T @ bt)[0]) >= threshold:
            usable_frames += 1
            valid = eig[:, 1] >= threshold
            score[k, valid] = raw[k, valid]
    return Costs(maps, np.median(score, axis=0), usable_frames, float(np.median(raw, axis=0).min()))


def select_ranks(original_order, supported):
    """Keep original prefix 24; replace at most eight original slots, not fits."""
    if len(original_order) < 32 or len(set(original_order)) != len(original_order):
        raise ValueError('Need unique original order of at least 32 mappings')
    ranks = {m: rank for rank, m in enumerate(original_order, 1)}
    options, seen = [], set()
    for row in supported:
        m, value = tuple(row['mapping']), row['score']
        if m not in ranks or m in seen or not 0 <= value <= FIT_CEILING:
            raise ValueError('Bad affine-supported mapping or cost')
        seen.add(m)
        if ranks[m] > 32:
            options.append((value, ranks[m]))
    options.sort()
    if len(options) > 8 and options[8][0] - options[7][0] <= TIE:
        return tuple(range(1, 33)), 'tied_at_replacement_boundary'
    added = tuple(rank for _, rank in options[:8])
    return (*range(1, 25), *added, *range(25, 33 - len(added))), 'replaced' if added else 'no_novel_support'
