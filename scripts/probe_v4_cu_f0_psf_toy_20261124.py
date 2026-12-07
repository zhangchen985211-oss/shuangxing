"""Controlled single-image PSF resolvability probe; no project data is loaded."""

import argparse
import fcntl
from itertools import product
import math
import os
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import least_squares

from run_v4_cl_uniform_refit_20261124 import _save_atomic
from v4_candidate_artifacts import digest, load, require


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/20261124_v4_cu_f0_psf_toy_v1"
SCREEN = "shuangxing_v4_cu_f0_psf_toy_20261124"
ENV = "/home/ps/anaconda3/envs/shuangxing/bin/python"
SEPARATIONS, RATIOS, WEAK_E = (.5, .75, 1., 1.5, 2., 2.5, 3.), (.4, .7, 1.), (3500, 9000)
PAIR_TRIALS, SINGLE_TRIALS = 12, 48
SINGLES = ("circular_calibrated", "circular_width_shifted", "elliptical")
SIDE, BIAS, READ_E, SIGMA, FLUX_UNIT = 11, 100., 3., .9, 10000.
MIN_DELTA_W, MIN_FLUX, MIN_RATIO, MIN_SEP, MAX_SEP = 40., .12, .25, .65, 3.5
MAX_CENTER_STD, HIT_RADIUS, SEED_BASE = .25, .35, 2026112418
ITERATIONS = 60
SQRT2PI = math.sqrt(2 * math.pi)


def _grid(order):
    q, w = np.polynomial.legendre.leggauss(order)
    x, y = np.meshgrid(np.arange(SIDE) - SIDE // 2, np.arange(SIDE) - SIDE // 2)
    u = x.reshape(-1, 1, 1) + q[None, :, None] / 2
    v = y.reshape(-1, 1, 1) + q[None, None, :] / 2
    return u, v, (w[:, None] * w[None, :]) / 4


FIT_GRID, GENERATION_GRID = _grid(3), _grid(7)


def _psf(grid, u, v, sx, sy, shear, derivative=False):
    x, y, weight = grid
    dx = x - u
    a, b = dx / sx, (y - v - shear * dx) / sy
    scaled = weight * np.exp(-.5 * (a * a + b * b)) / (SQRT2PI**2 * sx * sy)

    def integral(z):
        return z.sum(axis=(1, 2))

    signal = integral(scaled)
    if not derivative:
        return signal
    jacobian = [integral(scaled * k) for k in (a / sx - shear * b / sy, b / sy,
                (a*a - 1) / sx, (b*b - 1) / sy, dx * b / sy)]
    return signal, jacobian


def _model(p, two, derivative):
    if two:
        values = [_psf(FIT_GRID, p[i], p[i+1], SIGMA, SIGMA, 0., derivative) for i in (0, 3)]
        if not derivative:
            return values[0] * p[2] * FLUX_UNIT + values[1] * p[5] * FLUX_UNIT + p[6]
        (a, da), (b, db) = values
        return np.column_stack((p[2]*FLUX_UNIT*da[0], p[2]*FLUX_UNIT*da[1], a*FLUX_UNIT,
                                p[5]*FLUX_UNIT*db[0], p[5]*FLUX_UNIT*db[1], b*FLUX_UNIT, np.ones(a.size)))
    value = _psf(FIT_GRID, p[0], p[1], p[3], p[4], p[5], derivative)
    if not derivative:
        return value * p[2] * FLUX_UNIT + p[6]
    a, d = value
    return np.column_stack((d[0]*p[2]*FLUX_UNIT, d[1]*p[2]*FLUX_UNIT, a*FLUX_UNIT,
                            d[2]*p[2]*FLUX_UNIT, d[3]*p[2]*FLUX_UNIT, d[4]*p[2]*FLUX_UNIT, np.ones(a.size)))


def _plan():
    return ([{"kind": "pair", "distance_px": d, "weak_to_strong": ratio, "weak_e": e, "trial": t}
             for d, ratio, e, t in product(SEPARATIONS, RATIOS, WEAK_E, range(PAIR_TRIALS))]
            + [{"kind": kind, "trial": t} for kind, t in product(SINGLES, range(SINGLE_TRIALS))])


def _render(row, ordinal):
    rng = np.random.default_rng(np.random.SeedSequence([SEED_BASE, ordinal]))
    center = rng.uniform(-.65, .65, 2)
    angle = rng.uniform(0, 2*math.pi)
    expected = np.full(SIDE**2, 1.)
    if row["kind"] == "pair":
        direction = np.array([math.cos(angle), math.sin(angle)]) * row["distance_px"] / 2
        sigma = rng.uniform(.87, .93)
        points = [(center - direction, row["weak_e"] / row["weak_to_strong"]),
                  (center + direction, row["weak_e"])]
        shape = (sigma, sigma, 0.)
    else:
        points = [(center, rng.uniform(3500., 23000.))]
        if row["kind"] == "elliptical":
            major, minor = rng.uniform(1., 1.14), rng.uniform(.76, .86)
            ca, sa = math.cos(angle), math.sin(angle)
            sx = math.hypot(major*ca, minor*sa)
            shape = (sx, major*minor/sx, (major**2 - minor**2)*ca*sa/sx**2)
        else:
            width = SIGMA if row["kind"] == "circular_calibrated" else rng.uniform(.78, 1.05)
            shape = (width, width, 0.)
    for point, flux in points:
        expected += flux * _psf(GENERATION_GRID, *point, *shape)
    raw = np.clip(np.rint(BIAS + rng.poisson(expected) + rng.normal(0., READ_E, (SIDE**2,))),
                  0., 65535.).astype(np.uint16)
    return raw.reshape(SIDE, SIDE), [p.tolist() for p, _ in points]


def _predict(raw):
    """Only pixel intensities are passed. Original F0 and its outputs are not modified."""
    pixels = raw.astype(float)
    bg = float(np.median(np.hstack((pixels[0], pixels[-1], pixels[1:-1, 0], pixels[1:-1, -1]))))
    z = pixels.ravel()
    weight = 1/np.sqrt(np.maximum(z - bg, 0.) + READ_E**2)
    centroid = np.unravel_index(np.argmax(z), pixels.shape)[::-1]
    u, v = (np.clip(x - SIDE // 2, -2.5, 2.5) for x in centroid)
    flux = np.clip(np.maximum(z - bg, 0.).sum() / FLUX_UNIT, .02, 6.)
    lo1, hi1 = [-4., -4., .005, .55, .55, -.8, bg-18], [4., 4., 8., 1.6, 1.6, .8, bg+18]
    lo2, hi2 = [-4., -4., .005, -4., -4., .005, bg-18], [4., 4., 8., 4., 4., 8., bg+18]

    def fit(start, lo, hi, two):
        return least_squares(lambda p: weight * (_model(p, two, False) - z), start,
                             jac=lambda p: weight[:, None] * _model(p, two, True),
                             bounds=(lo, hi), max_nfev=ITERATIONS, x_scale="jac")

    one = fit([u, v, flux, SIGMA, SIGMA, 0., bg], lo1, hi1, False)
    if not one.success:
        return {"accepted": False, "reason": "single_fit_failure"}
    two = []
    for angle in np.arange(4) * (math.pi/4):
        dx, dy = math.cos(angle), math.sin(angle)
        start = [np.clip(one.x[0]-dx, -3.9, 3.9), np.clip(one.x[1]-dy, -3.9, 3.9), .5*flux,
                 np.clip(one.x[0]+dx, -3.9, 3.9), np.clip(one.x[1]+dy, -3.9, 3.9), .5*flux, bg]
        candidate = fit(start, lo2, hi2, True)
        if candidate.success:
            two.append(candidate)
    if not two:
        return {"accepted": False, "reason": "dual_fit_failure"}
    best = min(two, key=lambda a: a.cost)
    p = best.x
    delta = 2 * (one.cost - best.cost)  # Equal parameter count; descriptive weighted loss, not a significance test.
    separation = math.hypot(p[0]-p[3], p[1]-p[4])
    weak, strong = sorted((p[2], p[5]))
    reason = ("loss_improvement" if delta < MIN_DELTA_W else "component_flux" if weak < MIN_FLUX or weak/strong < MIN_RATIO
              else "separation" if not MIN_SEP <= separation <= MAX_SEP else "fit_boundary" if np.any(best.active_mask)
              else None)
    worst_std = None
    if reason is None:
        _, s, vt = np.linalg.svd(best.jac, full_matrices=False)
        if s[-1] <= s[0]*1e-8:
            reason = "singular"
        else:
            cov = ((vt.T / s**2) @ vt) * max(1., 2*best.cost / (SIDE**2 - p.size))
            worst_std = float(math.sqrt(max(np.linalg.eigvalsh(cov[i:i+2, i:i+2])[-1] for i in (0, 3))))
            if worst_std > MAX_CENTER_STD:
                reason = "center_uncertainty"
    return {"accepted": reason is None, "reason": reason, "weighted_loss_improvement": float(delta),
            "fitted_separation_px": separation, "weaker_to_stronger": float(weak/strong),
            "worst_local_center_std_px": worst_std, "points": [p[:2].tolist(), p[3:5].tolist()]}


def _resolved(prediction, positions):
    if not prediction["accepted"]:
        return False
    a, b = prediction["points"]
    x, y = positions
    return min(max(math.dist(a, x), math.dist(b, y)), max(math.dist(a, y), math.dist(b, x))) <= HIT_RADIUS


def _gate(spacings, singles):
    broad = [r for d, r in spacings.items() if float(d) >= 1.5]
    return (sum(r["false_splits"] for r in singles.values()) == 0
            and all(5*r["resolved"] >= 3*r["n"] for r in broad)
            and 4*sum(r["resolved"] for r in broad) >= 3*sum(r["n"] for r in broad))


def _score(plan, predictions):
    spacings = {str(s): {"n": 0, "split": 0, "resolved": 0} for s in SEPARATIONS}
    singles = {name: {"n": 0, "false_splits": 0} for name in SINGLES}
    fitting_failures = 0
    for i, (recipe, prediction) in enumerate(zip(plan, predictions, strict=True)):
        fitting_failures += prediction["reason"] in ("single_fit_failure", "dual_fit_failure")
        if recipe["kind"] == "pair":
            _, truth = _render(recipe, i)
            row = spacings[str(recipe["distance_px"])]
            row["n"] += 1
            row["split"] += prediction["accepted"]
            row["resolved"] += _resolved(prediction, truth)
        else:
            row = singles[recipe["kind"]]
            row["n"] += 1
            row["false_splits"] += prediction["accepted"]
    return {"pair_results_by_spacing": spacings, "single_controls": singles, "fit_failures": fitting_failures,
            "artificial_gate_passed": _gate(spacings, singles), "freeze_before_scoring": True,
            "independent_dev_or_formal_result": False, "project_data_opened": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "verify"))
    args = parser.parse_args()
    require(os.environ.get("STY", "").partition(".")[2] == SCREEN and sys.executable == ENV,
            "Use the dedicated PSF probe screen and existing shuangxing environment")
    OUT.mkdir(exist_ok=True)
    with (OUT / ".probe.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = _plan()
        reg = {"code_sha256": digest(Path(__file__)), "scope": "artificial_pixel_stamps_not_a_project_batch",
               "plan": plan, "seed_base": SEED_BASE, "fit_budget_per_start": ITERATIONS,
               "split_gate": {"weighted_loss_delta": MIN_DELTA_W, "min_component_e": MIN_FLUX*FLUX_UNIT,
                              "min_flux_ratio": MIN_RATIO, "separation_px": [MIN_SEP, MAX_SEP],
                              "max_local_center_std_px": MAX_CENTER_STD},
               "acceptance": {"no_false_splits": True,
                              "both_centers_within_px": HIT_RADIUS, "min_pair_resolved_at_each_d_ge_1p5": .6,
                              "min_pair_resolved_pooled_d_ge_1p5": .75},
               "detector_inputs": "only quantized artificial pixel stamps", "project_data_opened": False}
        reg_path, predictions_path = OUT / "registration.json", OUT / "predictions_frozen.json"
        report_path = OUT / "analysis.json"
        if args.mode == "run":
            _save_atomic(reg_path, reg)
            if predictions_path.is_file():
                preds = load(predictions_path)
                require(preds["registration_sha256"] == digest(reg_path), "Frozen artificial model input differs")
            else:
                results = []
                for i, row in enumerate(plan):
                    raw, _ = _render(row, i)
                    results.append(_predict(raw))
                    if (i + 1) % 108 == 0:
                        print(f"PROBE_COMPLETED {i+1}/{len(plan)}", flush=True)
                preds = {"registration_sha256": digest(reg_path), "predictions": results}
                _save_atomic(predictions_path, preds)
        else:
            require(load(reg_path) == reg, "Artificial probe registration differs")
            preds = load(predictions_path)
            require(preds["registration_sha256"] == digest(reg_path), "Artificial prediction lock differs")
        result = {"prediction_sha256": digest(predictions_path), **_score(plan, preds["predictions"])}
        if args.mode == "run":
            _save_atomic(report_path, result)
        else:
            require(load(report_path) == result, "Artificial PSF score did not replay")
            # Recompute one case per recipe plus both split/unsplit boundary cases.
            selected = {i for i, row in enumerate(plan) if row["trial"] == 0}
            for label in (False, True):
                first = next((i for i, r in enumerate(preds["predictions"]) if r["accepted"] == label), None)
                if first is not None:
                    selected.add(first)
            require(all(_predict(_render(plan[i], i)[0]) == preds["predictions"][i] for i in sorted(selected)),
                    "Artificial PSF fit replay differs")
            _save_atomic(OUT / "verification.json", {"analysis_sha256": digest(report_path),
                "prediction_sha256": digest(predictions_path), "fitting_cases_replayed": len(selected), "score_replayed": True})
        print(f"F0_PSF_ARTIFICIAL_{args.mode.upper()} sha256={digest(report_path)} {result}", flush=True)


if __name__ == "__main__":
    main()
