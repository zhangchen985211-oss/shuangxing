"""Train-only ranking ablation; all retained poses use the frozen v4 objective."""

from itertools import permutations
import math
import time

import numpy as np

from dualstar.baselines import g0_v4 as v1
from dualstar.geometry.essential import project_essential
from dualstar.geometry.objective_v2 import objective_v2
from dualstar.geometry.refinement import linear_essential_seed, pose_seeds
from dualstar.io.v4_candidate import CandidateBatch, SUPPORTED_N

ARMS = ("linear", "norm_e", "norm_r2")
RANKING = {"norm_e": "normalized_rank2_then_essential_projection_objective_v2",
           "norm_r2": "normalized_rank2_unit_frobenius_sqrt2_covariant_proxy"}


def configuration(arm, subsets=v1.FIVE_POINT_SUBSETS):
    cfg = v1.solver_configuration()
    if arm not in ARMS or subsets not in (1, 4):
        raise ValueError("Unknown v4 ranking or seed ablation arm")
    if arm != "linear":
        cfg.update(method=f"g0-v4-rank-{arm}-v1", ranking=RANKING[arm],
                   normalization="per_camera_mean_center_mean_radius_sqrt2_over_both_epochs")
    if subsets != v1.FIVE_POINT_SUBSETS:
        cfg.update(method=cfg["method"] + "-4subsets", five_point_subsets=subsets)
    return cfg


def _normalize(bearing):
    xy = bearing[:, :2] / bearing[:, 2, None]
    center = xy.mean(axis=0)
    delta = xy - center
    radius = np.linalg.norm(delta, axis=1).mean()
    scale = math.sqrt(2.) / radius if radius > 0 else 1.
    transform = np.eye(3)
    transform[:2, :2] *= scale
    transform[:2, 2] = -scale * center
    return np.column_stack((scale * delta, np.ones(len(xy)))), transform


def _rank2_matrix(a, ta, b, tb):
    # The design uses vec(E) in column-major order for b.T @ E @ a.
    design = (a[:, :, None] * b[:, None, :]).reshape(-1, 9)
    _, _, vh = np.linalg.svd(design, full_matrices=False)
    u, s, v = np.linalg.svd(vh[-1].reshape(3, 3, order="F"))
    s[-1] = 0.
    return tb.T @ ((u * s) @ v) @ ta


def _rankings(batch, arm, stop):
    if arm != "linear":
        a, ta = _normalize(batch.rays_a.bearing)
        b, tb = _normalize(batch.rays_b.bearing)
    for mapping in permutations(range(len(batch.ids_a))):
        v1._check(stop)
        obs = batch.observations(mapping)
        if arm == "linear":
            matrix, _ = linear_essential_seed(obs)
        else:
            matrix = _rank2_matrix(a, ta, b[obs.order_b], tb)
            if arm == "norm_e":
                matrix = project_essential(matrix)
            else:
                norm = np.linalg.norm(matrix)
                if not math.isfinite(norm) or norm <= 0:
                    raise ValueError("Invalid rank-two sorting matrix")
                matrix = matrix * (math.sqrt(2.) / norm)
        value = objective_v2(matrix, obs).J
        if not math.isfinite(value):
            raise ValueError("Non-finite ranking cost")
        yield value, mapping


def _fit_mapping(batch, mapping, cost, stop, subsets, diagnostic):
    """Keep G0's seed order, seed family, depth check and local optimization."""
    obs = batch.observations(mapping)
    seeds, info = pose_seeds(obs, input_hash=batch.input_hash, global_seed=v1.SEED,
                             seed_family=v1.METHOD, five_point_subsets=subsets, deadline=stop)
    if info["timed_out"]:
        raise v1.DeadlineExceeded
    diagnostic["mapping_seeds"].append({"mapping_columns": list(mapping), "rank_J": cost,
                                       "linear_rank": (info["linear"] or {}).get("rank"),
                                       "five_point_subsets": info["five_point_subsets"], "roots": info["five_point_roots"],
                                       "seed_count": len(seeds),
                                       "subset_indices": [r["subset"] for r in info["virtual_cameras"]]})
    pool = []
    for i, (r, t, source) in enumerate(seeds):
        v1._check(stop)
        value, feasible, depth = v1._evaluate(r, t, obs)
        if math.isfinite(value.J):
            pool.append((not feasible, value.J, i, v1._pose_row(r, t, value, depth, source)))
    fits = []
    for nonpositive, _, i, initial in sorted(pool)[:v1.REFINE_SEEDS]:
        v1._check(stop)
        if not nonpositive:
            fits.append(initial)
        diagnostic["refinement_attempts"] += 1
        try:
            fit = v1._refine(*seeds[i][:2], obs, seeds[i][2], stop)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            diagnostic["refinement_errors"] += 1
            continue
        if fit is not None:
            fits.append(fit)
    return min(fits, key=lambda row: row["J"], default=None)


def solve(batch, arm, *, subsets=v1.FIVE_POINT_SUBSETS, deadline=None):
    """Only change ranking or the number of seed subsets, never the final J."""
    cfg = configuration(arm, subsets)
    if not isinstance(batch, CandidateBatch) or len(batch.ids_a) not in SUPPORTED_N or len(batch.ids_a) != len(batch.ids_b):
        raise ValueError("Expected an admitted v4 CandidateBatch")
    if deadline is not None and not math.isfinite(deadline):
        raise ValueError("Expected a finite monotonic deadline")
    start = time.monotonic()
    stop = start + v1.BUDGET_S if deadline is None else min(start + v1.BUDGET_S, deadline)
    n = len(batch.ids_a)
    ranked, fits, beam = [], [], []
    diag = {"timed_out": False, "last_phase": "ranking", "mappings_possible": math.factorial(n),
            "mappings_started": 0, "mappings_completed": 0, "refinement_attempts": 0, "refinement_errors": 0,
            "mapping_seeds": [], "rank_wall_s": None}
    try:
        ranked.extend(_rankings(batch, arm, stop))
        ranked.sort()
        beam = ranked[:v1.BEAM_WIDTH]
        diag.update(last_phase="refinement", rank_wall_s=time.monotonic() - start)
        for cost, mapping in beam:
            v1._check(stop)
            diag["mappings_started"] += 1
            fit = _fit_mapping(batch, mapping, cost, stop, subsets, diag)
            if fit is not None:
                fits.append((fit["J"], mapping, fit))
            diag["mappings_completed"] += 1
        diag["last_phase"] = "complete"
    except v1.DeadlineExceeded:
        diag["timed_out"] = True

    fits.sort(key=lambda row: (row[0], row[1]))
    mapping, best = fits[0][1:] if fits else ((), {})
    diag.update(mappings_ranked=len(ranked), feasible_mappings=len(fits),
                ranked_beam=[{"mapping_columns": list(p), "rank_J": cost} for cost, p in beam],
                candidates=[{"mapping_columns": list(p), **row} for _, p, row in fits])
    return {"scene_id": batch.scene_id, "input_hash": batch.input_hash, "method": cfg["method"],
            "objective_version": cfg["objective_version"], "confirmation_policy": "candidate_only",
            "state": "candidate_only" if fits else "undetermined",
            "reason_codes": (["SOLVER_TIMEOUT"] if diag["timed_out"] else []) + ([] if fits else ["NO_FEASIBLE_CANDIDATE"]),
            "predicted_mapping": [[a, batch.ids_b[j]] for a, j in zip(batch.ids_a, mapping)],
            "J": best.get("J"), "q": best.get("q"), "pose": best.get("pose"),
            "top2_gap": fits[1][0] - fits[0][0] if len(fits) > 1 else None,
            "elapsed_s": time.monotonic() - start, "diagnostics": diag}
