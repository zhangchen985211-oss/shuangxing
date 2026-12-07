"""Public, single-scene competition evidence and frozen selective policy."""

from __future__ import annotations

from itertools import product
import math
import time

import numpy as np
from scipy.spatial.transform import Rotation

from dualstar.geometry.essential import tangent_basis, unit_vector
from dualstar.geometry.objective import observations_for_mapping
from dualstar.geometry.refinement import refine_pose

START_COUNT = 12
J_TIE = 1e-8
POLICIES = ("forced_top1", "top2", "selective_top1")
RULES = tuple({"id": f"r{index:02d}", "gap_min": gap, "win_min": wins, "mode": mode}
              for index, (gap, wins, mode) in enumerate(product(
                  (.01, .05, .10, .25), (.75, .90, 1.), ("strict", "stable"))))


def starts(top: list[dict]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Twelve ordered public initial poses, shared by both mappings."""
    if len(top) != 2:
        return []
    result = []
    axes = np.eye(3) * np.array([.05, -.05, .05])[:, None]
    for row in top:
        rotation = np.asarray(row["pose"]["R"], dtype=float)
        translation = unit_vector(row["pose"]["t"])
        tangent = tangent_basis(translation)
        result.append((rotation, translation))
        result.extend((step @ rotation, translation) for step in Rotation.from_rotvec(axes).as_matrix())
        result.extend(((rotation, unit_vector(translation - .05 * tangent[:, 0])),
                       (rotation, unit_vector(translation + .05 * tangent[:, 1]))))
    if len(result) != START_COUNT:
        raise RuntimeError("registered multi-start cardinality changed")
    return result


def fit_competition(batch, top: list[dict], params: dict, deadline: float) -> dict:
    if len(top) != 2:
        return {"state": "no_second_candidate", "attempts": []}
    obs = [observations_for_mapping(batch, row["mapping_columns"]) for row in top]
    kwargs = {key: params[key] for key in ("v_floor", "max_nfev", "ftol", "xtol", "gtol")}
    attempts: list[dict] = []
    for index, (r, t) in enumerate(starts(top)):
        for rank, paired in enumerate(obs):
            if time.monotonic() >= deadline:
                return {"state": "timeout", "attempts": attempts}
            fit = refine_pose(paired, r, t, **kwargs, deadline=deadline, source=f"shared-{index:02d}")
            j = fit.objective.J if fit.objective is not None else None
            j = j if j is not None and math.isfinite(j) else None
            diag = fit.diagnostics
            if diag["stopped_by_deadline"] or time.monotonic() >= deadline:
                state = "timeout"
            elif (j is not None and diag["residual_calls"] > 0 and
                  (fit.success or (fit.nfev == kwargs["max_nfev"] and
                                   "maximum number of function evaluations" in fit.message.lower()))):
                state = "complete"
            else:
                state = "fit_incomplete"
            attempts.append({"start": index, "rank": rank, "state": state, "J": j,
                             "positive_depth": fit.feasible, "solver_success": fit.success,
                             "message": fit.message, "nfev": fit.nfev, "residual_calls": diag["residual_calls"],
                             "depth_min": diag["depth_min"], "parallax_sine_min": diag["parallax_sine_min"],
                             "jacobian_condition": diag.get("jacobian_condition"),
                             "pose": {"R": fit.rotation.tolist(), "t": fit.translation.tolist()}})
            if state != "complete":
                return {"state": state, "attempts": attempts}
    return {"state": "complete", "attempts": attempts}


def tolerance(j1: float, j2: float) -> float:
    return J_TIE * max(1., abs(j1), abs(j2))


def competition_features(top: list[dict], diagnostic: dict, *, candidates_complete: bool,
                         resources_ok: bool) -> dict:
    expected_state = "complete" if len(top) == 2 else "no_second_candidate"
    complete = (candidates_complete and resources_ok and diagnostic["state"] == expected_state and
                (len(top) < 2 or len(diagnostic["attempts"]) == 2 * START_COUNT))
    cost = [row["J"] for row in top]
    gap = (cost[1] - cost[0]) / max(cost[1], 1e-12) if len(top) == 2 else None
    best = cost.copy()
    by_start: dict[int, dict[int, float | None]] = {}
    feasible = [0, 0]
    wins = ties = challenger_wins = neither = 0
    for row in diagnostic["attempts"]:
        if row["state"] != "complete":
            continue
        rank = row["rank"]
        j = row["J"] if row["positive_depth"] else None
        by_start.setdefault(row["start"], {})[rank] = j
        if j is not None:
            best[rank] = min(j, best[rank])
            feasible[rank] += 1
    for pair in by_start.values():
        if len(pair) != 2:
            continue
        left, right = pair[0], pair[1]
        if left is None and right is None:
            neither += 1
        elif right is None or (left is not None and left < right - tolerance(left, right)):
            wins += 1
        elif left is None or right < left - tolerance(left, right):
            challenger_wins += 1
        else:
            ties += 1
    challenges = len(best) == 2 and best[1] <= best[0] + tolerance(*best)
    flags = []
    if len(top) == 2:
        flags.append("COMPETITOR_FEASIBLE")
    if not complete:
        flags.append("COMPETITION_UNRESOLVED")
    elif len(top) < 2:
        flags.append("NO_COMPETITOR_FOUND")
    if complete and feasible[0] == START_COUNT and wins >= 11 and not challenges:
        flags.append("TOP1_STABLE")
    return {"flags": flags, "complete": complete, "normalized_gap": gap,
            "start_denominator": START_COUNT, "completed_pairs": wins + ties + challenger_wins + neither,
            "top1_wins": wins, "top1_win_fraction": wins / START_COUNT,
            "top2_wins": challenger_wins, "ties": ties, "neither_feasible": neither,
            "feasible_counts": feasible, "best_feasible_J": best, "challenger_ties_or_beats": challenges}


def commits(features: dict, rule: dict | None) -> bool:
    # The strict negative control cannot commit: a completed 12-start
    # comparison requires both locked mappings to be feasible.
    if (rule is None or rule["mode"] != "stable" or not features["complete"] or
            features["normalized_gap"] is None):
        return False
    return (features["normalized_gap"] >= rule["gap_min"] and
            features["top1_win_fraction"] >= rule["win_min"] and
            features["feasible_counts"][0] == START_COUNT and not features["challenger_ties_or_beats"])


def outputs(top: list[dict], features: dict, rule: dict | None) -> dict:
    mappings = [row["mapping_columns"] for row in top]
    best = mappings[0] if mappings else []
    decision = best if commits(features, rule) else []
    return {"candidate_set": mappings, "state": "candidate_match" if mappings else "undetermined",
            "unique_mappings": {"forced_top1": best, "top2": [], "selective_top1": decision},
            "competition_flags": features["flags"], "rule_id": rule["id"] if rule else None}


def quality(chosen: list[int], truth: list[int]) -> dict:
    tp = sum(a == b for a, b in zip(chosen, truth))
    return {"committed": bool(chosen), "wrong": bool(chosen) and chosen != truth,
            "rejected": not chosen, "full_correct": chosen == truth,
            "tp": tp, "fp": len(chosen) - tp, "fn": len(truth) - tp}


def choose_rule(calibration: list[dict]) -> tuple[dict | None, list[dict]]:
    summaries = []
    for rule in RULES:
        chosen = [row for row in calibration if commits(row["features"], rule)]
        wrong = sum(row["forced_wrong"] for row in chosen)
        count_by_k = {str(k): sum(row["K"] == k for row in chosen) for k in (2, 3)}
        summaries.append({"rule": rule, "committed": len(chosen), "wrong": wrong, "by_K": count_by_k,
                          "admitted": wrong == 0 and len(chosen) >= 8 and min(count_by_k.values()) >= 4})
    # Python max retains the first registered rule on a tie.
    best = max((row for row in summaries if row["admitted"]), key=lambda row: row["committed"], default=None)
    return (best["rule"] if best is not None else None), summaries
