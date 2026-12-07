"""N=5 two-stage completion development arm; consumes only anonymous rays.

Kept outside the locked ``dualstar`` source tree. The original G0 first runs
unchanged. Partial hypotheses supply mappings, never extra refinement seeds.
"""

from __future__ import annotations

import itertools
import time
from dataclasses import replace

import numpy as np

from dualstar.baselines.g0 import _fit_one, _json_safe, _mapping_ids, solve_g0
from dualstar.geometry.essential import decompose_essential, essential_from_pose
from dualstar.geometry.objective import evaluate_objective, observations_for_mapping
from dualstar.geometry.refinement import (
    _five_point_matrix,
    _sha_seed,
    check_positive_depth,
    design_matrix,
)
from dualstar.schema import TrackletBatch


METHOD = "g0-partial-three-track-completion-v1"
N = 5
BASE_WIDTH = 4
EXTRA_SLOTS = 4
PROPOSAL_SECONDS = 12.0
RANK_RATIO_FLOOR = 1e-10
COLS = tuple(range(N))
FIVE_OF_SIX = np.asarray(list(itertools.combinations(range(6), 5)))
PARTIALS = tuple(itertools.product(itertools.combinations(COLS, 3), itertools.permutations(COLS, 3)))


def propose(batch: TrackletBatch, *, base_mappings: set[tuple[int, ...]],
            seed: int, v_floor: float, deadline: float) -> dict:
    """Fit a pose from five endpoint rays of a three-track injection.

    Every injection is visited in fixed order. With pose held fixed, each of
    the two extensions is evaluated on all epochs, including the two unseen
    tracks. Keep the best positive-depth witness of each distinct mapping.
    No full-mapping rank is consulted except to exclude baseline duplicates.
    """
    batch.require_core(n_supported=(N,), k_supported=(2, 3))
    identity = observations_for_mapping(batch, COLS)
    counts = dict(partials_started=0, rank_deficient=0, five_point_calls=0,
                  no_roots=0, roots=0, partial_positive_poses=0,
                  completion_witnesses=0)
    completed_obs = {COLS: identity}
    best: dict[tuple[int, ...], dict] = {}

    def result(timed_out: bool) -> dict:
        ordered = sorted(best, key=lambda m: (best[m]["J"], m))
        novel = [m for m in ordered if m not in base_mappings]
        return {"status": "timeout" if timed_out else "complete", **counts,
                "unique_witnessed": len(best), "unique_novel": len(novel),
                "selected": [] if timed_out else [best[m] for m in novel[:EXTRA_SLOTS]]}

    for ac, bc in PARTIALS:
        if time.monotonic() >= deadline:
            return result(True)
        counts["partials_started"] += 1
        ai = [epoch * N + col for epoch in (0, batch.k - 1) for col in ac]
        bi = [epoch * N + col for epoch in (0, batch.k - 1) for col in bc]
        obs = replace(identity, bearing_a=identity.bearing_a[ai], bearing_b=identity.bearing_b[bi],
                      sigma_a_rad=identity.sigma_a_rad[ai], sigma_b_rad=identity.sigma_b_rad[bi],
                      tangent_a=identity.tangent_a[ai], tangent_b=identity.tangent_b[bi], mapping=bc)
        singular = np.linalg.svd(design_matrix(obs)[FIVE_OF_SIX], compute_uv=False)
        ratios = singular[:, -1] / singular[:, 0]
        choice = int(np.argmax(ratios))
        if ratios[choice] <= RANK_RATIO_FLOOR:
            counts["rank_deficient"] += 1
            continue
        subset = FIVE_OF_SIX[choice]
        counts["five_point_calls"] += 1
        roots, _ = _five_point_matrix(
            obs.bearing_a[subset], obs.bearing_b[subset],
            seed=_sha_seed(batch.input_hash, (*ac, *bc), seed, METHOD, "partial-five-point"),
        )
        counts["roots"] += len(roots)
        counts["no_roots"] += not roots
        extra_a = sorted(set(COLS) - set(ac))
        extra_b = sorted(set(COLS) - set(bc))
        extensions = []
        for remaining in (extra_b, extra_b[::-1]):
            by_a = dict(zip((*ac, *extra_a), (*bc, *remaining), strict=True))
            extensions.append(tuple(by_a[a] for a in COLS))
        for root in roots:
            if time.monotonic() >= deadline:
                return result(True)
            try:
                poses = decompose_essential(root)
            except (ValueError, np.linalg.LinAlgError):
                continue
            for rotation, translation in poses:
                if not check_positive_depth(rotation, translation, obs)[0]:
                    continue
                counts["partial_positive_poses"] += 1
                essential = essential_from_pose(rotation, translation)
                for mapping in extensions:
                    if mapping not in completed_obs:
                        completed_obs[mapping] = observations_for_mapping(batch, mapping)
                    full_obs = completed_obs[mapping]
                    if not check_positive_depth(rotation, translation, full_obs)[0]:
                        continue
                    score = evaluate_objective(essential, full_obs, v_floor=v_floor).J
                    if not np.isfinite(score):
                        continue
                    counts["completion_witnesses"] += 1
                    if mapping not in best or score < best[mapping]["J"]:
                        best[mapping] = {
                            "mapping_columns": list(mapping), "partial_a": list(ac), "partial_b": list(bc),
                            "seed_rows": subset.tolist(), "seed_rank_ratio": float(ratios[choice]),
                            "J": score, "pose": {"R": rotation.tolist(), "t": translation.tolist()},
                        }
    return result(time.monotonic() >= deadline)


def solve_completion(batch: TrackletBatch, *, params: dict, deadline: float) -> dict:
    """Keep G0's fit pool and compare up to four independently proposed maps.

    A timeout or unfinished added fit discards the optional branch's decision,
    not the baseline. The optional branch's attempted work is still recorded.
    """
    if params["mode"] != "beam" or params["beam_width"] != BASE_WIDTH:
        raise ValueError("completion requires the original beam-4 baseline")
    start = time.monotonic()
    batch.require_core(n_supported=(N,), k_supported=(2, 3))
    stop = min(deadline, start + params["budget_s"])
    baseline = solve_g0(batch, deadline=stop, **params)
    bdiag = baseline["diagnostics"]
    base_mappings = {tuple(row["mapping_columns"]) for row in bdiag.get("mapping_fit", [])}
    added = []
    proposal = None
    status = "baseline_incomplete"
    decision_rows = list(bdiag.get("top_candidates", []))
    if bdiag["completion_state"] == "beam_complete" and not bdiag["timed_out"]:
        proposal = propose(batch, base_mappings=base_mappings, seed=params["seed"],
                           v_floor=params["v_floor"], deadline=min(stop, time.monotonic() + PROPOSAL_SECONDS))
        status = proposal["status"]
        if status == "complete":
            fit_params = {key: params[key] for key in ("seed", "five_point_subsets", "max_nfev",
                                                       "seed_family", "ftol", "xtol", "gtol", "v_floor")}
            for witness in proposal["selected"]:
                if time.monotonic() >= stop:
                    status = "timeout"
                    break
                mapping = tuple(witness["mapping_columns"])
                row, diagnostics = _fit_one(batch, mapping, deadline=stop, **fit_params)
                added.append({"row": row, "fit": diagnostics})
                if diagnostics["timed_out"] or time.monotonic() >= stop:
                    status = "timeout"
                    break
                if not diagnostics["completed"]:
                    status = "fit_incomplete"
                    break
        if status == "complete":
            decision_rows += [item["row"] for item in added if item["row"]["feasible"]]
    decision_rows.sort(key=lambda row: (row["J"], tuple(row["mapping_columns"])))
    top = decision_rows[:2]
    result = {k: baseline[k] for k in ("scene_id", "state", "confirmation_policy", "objective_version",
                                       "predicted_mapping", "J", "q", "pose", "top2_gap")}
    if top:
        best = top[0]
        result.update(state="candidate_match", predicted_mapping=_mapping_ids(batch, best["mapping_columns"]),
                      J=best["J"], q=best["q"], pose=best["pose"],
                      top2_gap=max(0., top[1]["J"] - best["J"]) if len(top) > 1 else None)
    return _json_safe({**result, "method": METHOD, "elapsed_s": time.monotonic() - start,
                       "status": status, "baseline": baseline, "proposal": proposal, "added_fits": added,
                       "top_candidates": top, "discrete_exhaustive": False})
