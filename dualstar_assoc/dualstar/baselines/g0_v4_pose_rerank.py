"""Development-only physical-pose probes inside a wider cheap K=2 shortlist.

The original exhaustive ``norm_r2`` ranking remains the control signal. The
variant protects that signal's first 16 mappings, probes the remaining
mappings in its first 128 with a bounded essential-manifold pose refinement,
and sends only the selected 32 mappings through the unchanged G0 fitter.
Probe poses are never passed to the fitter as seeds.
"""

from itertools import permutations
import math
import time

import numpy as np

from dualstar.baselines import g0_v4_rank as base
from dualstar.baselines import g0_v4_rank_cov as control_path
from dualstar.geometry.essential import decompose_essential, essential_from_pose, tangent_basis
from dualstar.geometry.objective_v2 import residual_components
from dualstar.io.v4_candidate import CandidateBatch, SUPPORTED_N

CONTROL = "norm_r2"
VARIANT = "norm_r2_pose128_rsv16_v1"
ARMS = (CONTROL, VARIANT)
POOL_WIDTH = 128
PROTECTED_WIDTH = 16
PROBE_EVALS_PER_MAPPING = 14
PROBE_STEP_NORM_MAX = 0.2
PROBE_FD_STEP = 1e-4
BEAM_WIDTH = base.v1.BEAM_WIDTH


def configuration(arm):
    cfg = control_path.configuration(CONTROL)
    if arm == VARIANT:
        cfg.update(
            method="g0-v4-rank-norm-r2-pose128-rsv16-v1",
            ranking="norm_r2_pool_then_bounded_physical_probe_and_protected_prefix",
            coarse_pool_width=POOL_WIDTH,
            protected_original_prefix=PROTECTED_WIDTH,
            probe_scheme="two_chart_forward_difference_one_gauss_newton_step",
            probe_residual_evaluations_per_mapping=PROBE_EVALS_PER_MAPPING,
            probe_step_norm_max=PROBE_STEP_NORM_MAX,
            probe_finite_difference_step=PROBE_FD_STEP,
            probe_selection="min_initial_or_one_step_objective_then_original_rank_tiebreak",
            rank_cost_semantics="original_norm_r2_exhaustive_costs",
            beam_rank_semantics="original_norm_r2_cost_order_within_variant_shortlist",
        )
    elif arm != CONTROL:
        raise ValueError("Unknown pose re-ranking arm")
    return cfg


def probe(matrix, observations, stop, counters):
    """Return the best feasible local physical-pose objective, or ``None``."""
    best = None
    # The two rotations are enough because changing the sign of translation
    # leaves the essential matrix and the objective unchanged.
    for rotation0, translation0 in decompose_essential(matrix)[::2]:
        translation = translation0
        basis = tangent_basis(translation)

        def residual(delta):
            base.v1._check(stop)
            counters["residual_evaluations"] += 1
            rotation, direction = base.v1._pose(delta, rotation0, translation, basis)
            return residual_components(
                essential_from_pose(rotation, direction), observations
            )[2]

        origin = np.zeros(5)
        initial = residual(origin)
        jacobian = np.empty((initial.size, 5), dtype=float)
        for column in range(5):
            delta = np.zeros(5)
            delta[column] = PROBE_FD_STEP
            jacobian[:, column] = (residual(delta) - initial) / PROBE_FD_STEP
        step, *_ = np.linalg.lstsq(jacobian, -initial, rcond=None)
        step_norm = float(np.linalg.norm(step))
        if step_norm > PROBE_STEP_NORM_MAX:
            step *= PROBE_STEP_NORM_MAX / step_norm
        improved = residual(step)
        for values in (initial, improved):
            score = float(values @ values)
            best = score if best is None else min(best, score)
    return best


def _coarse_pool(base_costs, n):
    total = math.factorial(n)
    if len(base_costs) != total:
        raise ValueError("Incomplete exhaustive norm_r2 ranking")
    ranked = sorted(zip(base_costs, permutations(range(n)), strict=True))
    return ranked[: min(POOL_WIDTH, total)]


def _original_rank_map(base_costs, n):
    ranked = sorted(zip(base_costs, permutations(range(n)), strict=True))
    return {mapping: rank for rank, (_, mapping) in enumerate(ranked, 1)}


def _selected_order_with_values(base_costs, n, probe_values):
    """Allocate the unprotected slots by probe score, with a stable fallback."""
    coarse = _coarse_pool(base_costs, n)
    protected = min(PROTECTED_WIDTH, len(coarse))
    if len(probe_values) != len(coarse) - protected:
        raise ValueError("Incomplete physical probe table")
    original_cost = {mapping: float(cost) for cost, mapping in coarse}
    values = {
        mapping: value
        for (_, mapping), value in zip(coarse[protected:], probe_values, strict=True)
    }
    suffix = sorted(
        (mapping for _, mapping in coarse[protected:]),
        key=lambda mapping: (
            values[mapping] is None,
            np.finfo(float).max if values[mapping] is None else values[mapping],
            original_cost[mapping],
            mapping,
        ),
    )
    return [mapping for _, mapping in coarse[:protected]] + suffix[: max(0, BEAM_WIDTH - protected)]


def _make_probes(batch, coarse, stop, counters):
    a, ta = base._normalize(batch.rays_a.bearing)
    b, tb = base._normalize(batch.rays_b.bearing)
    protected = min(PROTECTED_WIDTH, len(coarse))
    values = []
    for _, mapping in coarse[protected:]:
        base.v1._check(stop)
        observations = batch.observations(mapping)
        matrix = base._rank2_matrix(a, ta, b[observations.order_b], tb)
        values.append(probe(matrix, observations, stop, counters))
        counters["mappings_probed"] += 1
    return values


def validate_trace(n, base_costs, diagnostics):
    """Reconstruct the locked shortlist and verify its label-blind trace."""
    total = math.factorial(n)
    if len(base_costs) != total or any(not math.isfinite(x) or x < 0 for x in base_costs):
        return False
    coarse = _coarse_pool(base_costs, n)
    protected = min(PROTECTED_WIDTH, len(coarse))
    values = diagnostics.get("probe_costs")
    if not isinstance(values, list) or len(values) != len(coarse) - protected:
        return False
    if any(
        value is not None
        and (type(value) not in (float, int) or not math.isfinite(value) or value < 0)
        for value in values
    ):
        return False
    try:
        selected = _selected_order_with_values(base_costs, n, values)
    except (TypeError, ValueError):
        return False
    original_ranks = {p: i for i, (_, p) in enumerate(coarse, 1)}
    called = set(selected)
    expected = [
        {
            "mapping_columns": list(mapping),
            "rank_J": cost,
            "original_rank": original_ranks[mapping],
        }
        for cost, mapping in coarse if mapping in called
    ]
    return (
        len(selected) == min(BEAM_WIDTH, total)
        and len(set(selected)) == len(selected)
        and selected[:protected] == [mapping for _, mapping in coarse[:protected]]
        and diagnostics.get("ranked_beam") == expected
        and diagnostics.get("mappings_probed") == len(values)
        and diagnostics.get("residual_evaluations") == len(values) * PROBE_EVALS_PER_MAPPING
    )


def solve(batch, arm, *, deadline=None):
    """Return prediction and the original exhaustive ``norm_r2`` costs."""
    cfg = configuration(arm)
    if (
        not isinstance(batch, CandidateBatch)
        or (n := len(batch.ids_a)) not in SUPPORTED_N
        or n != len(batch.ids_b)
        or 2 * n != len(batch.rays_a.bearing)
        or 2 * n != len(batch.rays_b.bearing)
    ):
        raise ValueError("Expected an admitted K=2 v4 CandidateBatch")
    if deadline is not None and not math.isfinite(deadline):
        raise ValueError("Expected a finite monotonic deadline")
    if arm == CONTROL:
        return control_path.solve(batch, CONTROL, deadline=deadline)

    start = time.monotonic()
    stop = start + cfg["budget_s"] if deadline is None else min(start + cfg["budget_s"], deadline)
    ranked, fits, beam = [], [], []
    counters = {"mappings_probed": 0, "residual_evaluations": 0}
    diag = {
        "timed_out": False,
        "last_phase": "ranking",
        "mappings_possible": math.factorial(n),
        "mappings_started": 0,
        "mappings_completed": 0,
        "refinement_attempts": 0,
        "refinement_errors": 0,
        "mapping_seeds": [],
        "rank_wall_s": None,
        "probe_costs": None,
        "coarse_ranking_wall_s": None,
        "probe_wall_s": None,
        "refinement_wall_s": None,
        **counters,
    }
    coarse_start = time.monotonic()
    probe_start = None
    refine_start = None
    original_rank = {}
    try:
        ranked.extend(base._rankings(batch, CONTROL, stop))
        base_costs = [float(cost) for cost, _ in ranked]
        coarse = _coarse_pool(base_costs, n)
        diag["coarse_ranking_wall_s"] = time.monotonic() - coarse_start
        probe_start = time.monotonic()
        diag["last_phase"] = "pose_probe"
        values = _make_probes(batch, coarse, stop, counters)
        selected = _selected_order_with_values(base_costs, n, values)
        original_rank = {p: i for i, (_, p) in enumerate(coarse, 1)}
        chosen = set(selected)
        beam = [(cost, mapping) for cost, mapping in coarse if mapping in chosen]
        diag.update(
            probe_costs=values,
            mappings_probed=counters["mappings_probed"],
            residual_evaluations=counters["residual_evaluations"],
            probe_wall_s=time.monotonic() - probe_start,
            rank_wall_s=time.monotonic() - start,
            last_phase="refinement",
        )
        refine_start = time.monotonic()
        for cost, mapping in beam:
            base.v1._check(stop)
            diag["mappings_started"] += 1
            fit = base._fit_mapping(
                batch,
                mapping,
                cost,
                stop,
                cfg["five_point_subsets"],
                diag,
            )
            if fit is not None:
                fits.append((fit["J"], mapping, fit))
            diag["mappings_completed"] += 1
        diag["refinement_wall_s"] = time.monotonic() - refine_start
        diag["last_phase"] = "complete"
    except base.v1.DeadlineExceeded:
        diag["timed_out"] = True
        if diag["last_phase"] == "ranking":
            diag["coarse_ranking_wall_s"] = time.monotonic() - coarse_start
        elif diag["last_phase"] == "pose_probe":
            diag.update(
                probe_wall_s=time.monotonic() - probe_start,
                probe_costs=None,
                rank_wall_s=None,
            )
        elif diag["last_phase"] == "refinement":
            diag["refinement_wall_s"] = time.monotonic() - refine_start

    fits.sort(key=lambda row: (row[0], row[1]))
    mapping, best = fits[0][1:] if fits else ((), {})
    diag.update(
        mappings_ranked=len(ranked),
        feasible_mappings=len(fits),
        ranked_beam=[
            {
                "mapping_columns": list(p),
                "rank_J": score,
                "original_rank": original_rank[p],
            }
            for score, p in beam
        ],
        candidates=[{"mapping_columns": list(p), **row} for _, p, row in fits],
    )
    prediction = {
        "scene_id": batch.scene_id,
        "input_hash": batch.input_hash,
        "method": cfg["method"],
        "objective_version": cfg["objective_version"],
        "confirmation_policy": "candidate_only",
        "state": "candidate_only" if fits else "undetermined",
        "reason_codes": (["SOLVER_TIMEOUT"] if diag["timed_out"] else [])
        + ([] if fits else ["NO_FEASIBLE_CANDIDATE"]),
        "predicted_mapping": [[a, batch.ids_b[j]] for a, j in zip(batch.ids_a, mapping)],
        "J": best.get("J"),
        "q": best.get("q"),
        "pose": best.get("pose"),
        "top2_gap": fits[1][0] - fits[0][0] if len(fits) > 1 else None,
        "elapsed_s": time.monotonic() - start,
        "diagnostics": diag,
    }
    return prediction, [float(cost) for cost, _ in ranked]
