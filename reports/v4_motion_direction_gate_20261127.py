"""Experimental single-camera direction profile; no poses, labels, or image inputs."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations
import math

import numpy as np
from scipy.optimize import brentq, minimize_scalar


TIMES = tuple(range(44, 77, 2))
MIN_K = 9
G_MAX = .99
CHI2_PER_DOF_MAX = 2.
G_PROFILE_DELTA = 9.
ENDPOINT_SNR_MIN = 3.
ANGLE_LIMIT_DEG = 10.
TIE_DEG = 1.e-5
GRID = np.unique(np.r_[np.linspace(-G_MAX, G_MAX, 41), 0.,
                       np.geomspace(1.e-6, .9, 40), -np.geomspace(1.e-6, .9, 40)])


@dataclass(frozen=True)
class DirectionFit:
    status: str
    observations: int
    endpoint_snr: float
    best_chi2: float | None = None
    best_chi2_per_dof: float | None = None
    best_g: float | None = None
    unit: tuple[float, float, float] | None = None
    witness_count: int = 0
    witness_max_angle_deg: float | None = None
    witness_g: float | None = None
    witness_chi2_delta: float | None = None
    witness_unit: tuple[float, float, float] | None = None


def _tangent_chart(bearing, basis, covariance):
    if (not np.all(bearing[:, 2] > 0)
            or not np.allclose(np.linalg.norm(bearing, axis=1), 1, atol=1e-8, rtol=0)
            or not np.allclose(np.cross(basis[:, :, 0], basis[:, :, 1]), bearing, atol=1e-8, rtol=0)
            or not np.allclose(basis.transpose(0, 2, 1) @ basis, np.eye(2), atol=1e-8, rtol=0)
            or not np.array_equal(covariance, covariance.transpose(0, 2, 1))):
        raise ValueError('Need forward unit bearings with orthonormal tangent frames and symmetric covariance')
    np.linalg.cholesky(covariance)  # Reject an invalid measurement before projection.
    xy = bearing[:, :2] / bearing[:, 2, None]
    jac = (basis[:, :2] - xy[..., None] * basis[:, 2:3]) / bearing[:, 2, None, None]
    chart_cov = jac @ covariance @ jac.transpose(0, 2, 1)
    return xy, (chart_cov + chart_cov.transpose(0, 2, 1)) / 2


class _Profile:
    def __init__(self, s, xy, chol):
        self.s = s
        self.w = np.linalg.solve(chol, np.broadcast_to(np.eye(2), chol.shape))
        self.target = (self.w @ xy[..., None]).ravel()

    def evaluate(self, g):
        g = np.atleast_1d(g)
        f = (self.s / (1 + g[:, None] * self.s))[..., None, None]
        left = np.broadcast_to(self.w, (*f.shape[:2], 2, 2))
        design = np.concatenate((left, left * f), axis=-1).reshape(len(g), -1, 4)
        q, r = np.linalg.qr(design, mode='reduced')
        beta = np.linalg.solve(r, q.transpose(0, 2, 1) @ self.target[:, None])[..., 0]
        residuals = (design @ beta[..., None])[..., 0] - self.target
        chi2 = np.sum(residuals * residuals, axis=1)
        velocity = np.column_stack((beta[:, 2:] + g[:, None] * beta[:, :2], g))
        if not np.isfinite(chi2).all() or not np.isfinite(velocity).all():
            raise ValueError('Non-finite motion profile')
        return chi2, velocity

    def cost(self, g):
        return float(self.evaluate(g)[0][0])


def _angles_deg(a, b):
    return np.rad2deg(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), np.sum(a * b, axis=-1)))


def fit_direction(times, bearings, tangent_bases, covariance):
    """Use only referenced measurements; the angular witness is not a confidence bound."""
    t, bearing, basis, cov = [np.asarray(x, dtype=float) for x in (times, bearings, tangent_bases, covariance)]
    if t.ndim != 1:
        raise ValueError('Expected one exposure-time vector')
    k = len(t)
    if (not MIN_K <= k <= len(TIMES) or t[0] != TIMES[0] or t[-1] != TIMES[-1]
            or not np.isin(t, TIMES).all() or not np.all(np.diff(t) > 0)
            or bearing.shape != (k, 3) or basis.shape != (k, 3, 2) or cov.shape != (k, 2, 2)
            or not all(np.isfinite(x).all() for x in (bearing, basis, cov))):
        raise ValueError('Expected original finite exposures, increasing on the registered time grid')
    xy, chart_cov = _tangent_chart(bearing, basis, cov)
    chol = np.linalg.cholesky(chart_cov)
    delta = np.linalg.solve(np.linalg.cholesky(chart_cov[0] + chart_cov[-1]), xy[-1] - xy[0])
    snr = float(np.linalg.norm(delta))
    if snr < ENDPOINT_SNR_MIN:
        return DirectionFit('low_endpoint_motion', k, snr)

    prof = _Profile((t - 60.) / 16., xy, chol)
    j, velocities = prof.evaluate(GRID)
    ix = int(np.argmin(j))
    local = minimize_scalar(prof.cost, method='bounded', options={'xatol': 1.e-12, 'maxiter': 80},
                            bounds=(GRID[max(0, ix-1)], GRID[min(len(GRID)-1, ix+1)]))
    if not local.success:
        raise ValueError('Local profile refinement did not complete')
    local_j, local_v = prof.evaluate(local.x)
    best_j, g, v = ((float(local_j[0]), float(local.x), local_v[0]) if local_j[0] < j[ix]
                    else (float(j[ix]), float(GRID[ix]), velocities[ix]))
    dof = 2 * k - 5
    if best_j > CHI2_PER_DOF_MAX * dof:
        return DirectionFit('linear_motion_misfit', k, snr, best_j, best_j / dof, g)

    # Root-bracket any adjacent in/out crossing, including those next to the
    # local optimum. A disconnected component not sampled is not ruled out.
    gs = np.r_[GRID, g]
    js = np.r_[j, best_j]
    vs = np.vstack((velocities, v))
    cut = min(best_j + G_PROFILE_DELTA, CHI2_PER_DOF_MAX * dof)
    order = np.argsort(gs, kind='stable')
    roots = []
    for a, b in zip(order[:-1], order[1:]):
        if (js[a] < cut < js[b]) or (js[b] < cut < js[a]):
            roots.append(brentq(lambda x: prof.cost(x) - cut, gs[a], gs[b], xtol=1.e-14))
    if roots:
        root_j, root_v = prof.evaluate(roots)
        gs, js, vs = np.r_[gs, roots], np.r_[js, root_j], np.vstack((vs, root_v))
    norms = np.linalg.norm(vs, axis=1)
    if float(np.linalg.norm(v)) <= np.finfo(float).eps:
        return DirectionFit('undefined_direction', k, snr, best_j, best_j / dof, g)
    # Tiny tolerance is for numerical error locating the profile threshold.
    mask = (js <= cut + 1.e-9 * max(1., cut)) & (norms > np.finfo(float).eps)
    witness_v = vs[mask] / norms[mask, None]
    unit = v / np.linalg.norm(v)
    angles = _angles_deg(witness_v, unit)
    imax = int(np.argmax(angles))
    spread = float(angles[imax])
    return DirectionFit('ambiguous_direction' if spread > ANGLE_LIMIT_DEG else 'usable',
                        k, snr, best_j, best_j / dof, g, tuple(unit), len(angles), spread,
                        float(gs[mask][imax]), float(js[mask][imax] - best_j), tuple(witness_v[imax]))


@lru_cache(maxsize=4)
def _permutations(n):
    table = np.array(list(permutations(range(n))), dtype=np.intp)
    table.flags.writeable = False
    return table


def all_mapping_costs(left, right):
    """Anonymous angular Gram RMS, in degrees; does not assert identity on ties."""
    n = len(left)
    if n not in (5, 6, 7, 8) or len(right) != n:
        raise ValueError('Only complete scenes with five to eight tracks per side are supported')
    if any(result.status != 'usable' or result.unit is None for result in (*left, *right)):
        raise ValueError('Do not rank a scene with unqualified directions')
    a, b = np.array([x.unit for x in left]), np.array([x.unit for x in right])
    ii, jj = np.triu_indices(n, 1)
    gram_a = _angles_deg(a[ii], a[jj])
    gram_b = _angles_deg(b[:, None, :], b[None, :, :])
    maps = _permutations(n)
    dif = gram_a - gram_b[maps[:, ii], maps[:, jj]]
    return maps, np.sqrt(np.mean(dif * dif, axis=1))
