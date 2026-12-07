"""Artificial-only gate for a leave-one-track-out ranking hypothesis.

This module deliberately does not touch the v4 solver or any project data.  It
evaluates a fixed ranking rule on the existing artificial CandidateBatch
generator and records both rescues and regressions before any dev experiment
can be considered.
"""

from __future__ import annotations

from itertools import permutations
import json
import math
from pathlib import Path
import time

import numpy as np

from dualstar.baselines import g0_v4_rank as baseline
from dualstar.geometry.objective_v2 import objective_v2


BEAM_WIDTH = baseline.v1.BEAM_WIDTH
PROTECTED_WIDTH = BEAM_WIDTH // 2
DEFAULT_SEEDS = 64
OUT = Path("runs/20261123_v4_loo_rank_artificial_v2")


def _matched_bearing(batch, mapping):
    n = len(mapping)
    order = np.arange(2 * n).reshape(2, n)[:, mapping].ravel()
    return batch.rays_b.bearing[order]


def leave_one_track_out_cost(batch, mapping):
    """Return fixed sum of held-out whitened squared residuals.

    Both epochs of one track are held out together.  The rank-two matrix and
    its two normalization transforms are fitted only on the remaining tracks,
    then evaluated on the held-out pair in the original observation frame.
    """
    n = len(mapping)
    if n < 6:
        raise ValueError("The artificial gate requires at least six tracks")
    observations = batch.observations(mapping)
    matched = _matched_bearing(batch, mapping)
    total = 0.0
    for track in range(n):
        held = np.array([track, track + n], dtype=int)
        keep = np.ones(2 * n, dtype=bool)
        keep[held] = False
        a, ta = baseline._normalize(batch.rays_a.bearing[keep])
        b, tb = baseline._normalize(matched[keep])
        matrix = baseline._rank2_matrix(a, ta, b, tb)
        residual = objective_v2(matrix, observations).whitened[held]
        value = float(residual @ residual)
        if not math.isfinite(value) or value < 0.0:
            return math.inf
        total += value
    return float(total)


def _rank(costs, target):
    ordered = sorted(costs, key=lambda row: (row[0], row[1]))
    return next(index for index, (_, mapping) in enumerate(ordered, 1) if mapping == target)


def hybrid_selection(base_costs, loo_costs):
    """Return the fixed original-prefix plus LOO-prefix shortlist."""
    base_order = [mapping for _, mapping in sorted(base_costs, key=lambda row: (row[0], row[1]))]
    loo_order = [mapping for _, mapping in sorted(loo_costs, key=lambda row: (row[0], row[1]))]
    selected = base_order[:PROTECTED_WIDTH]
    selected.extend(mapping for mapping in loo_order if mapping not in selected)
    selected = selected[:BEAM_WIDTH]
    selected.extend(mapping for mapping in base_order if mapping not in selected)
    selected = selected[:BEAM_WIDTH]
    if len(selected) != BEAM_WIDTH or len(set(selected)) != BEAM_WIDTH:
        raise ValueError("Hybrid shortlist is not a fixed-size unique shortlist")
    return selected


def artificial_case(batch, truth):
    """Evaluate one artificial batch without using truth in the ranking."""
    started = time.monotonic()
    old = list(baseline._rankings(batch, "norm_r2", time.monotonic() + 60.0))
    loo = [(leave_one_track_out_cost(batch, mapping), mapping)
           for mapping in permutations(range(len(batch.ids_a)))]
    hybrid = hybrid_selection(old, loo)
    old_rank = _rank(old, truth)
    loo_rank = _rank(loo, truth)
    return {
        "base_rank": old_rank,
        "loo_rank": loo_rank,
        "hybrid_in_beam": truth in hybrid,
        "hybrid_rank": (hybrid.index(truth) + 1) if truth in hybrid else None,
        "base_in_beam": old_rank <= BEAM_WIDTH,
        "loo_in_beam": loo_rank <= BEAM_WIDTH,
        "base_cost": next(float(value) for value, mapping in old if mapping == truth),
        "loo_cost": next(float(value) for value, mapping in loo if mapping == truth),
        "wall_s": time.monotonic() - started,
        "mapping_count": len(old),
    }


def run(seed_count=DEFAULT_SEEDS):
    if type(seed_count) is not int or not 1 <= seed_count <= 1024:
        raise ValueError("seed_count must be an integer in [1, 1024]")
    # The generator is intentionally imported from the artificial test module,
    # keeping this gate tied to the already reviewed synthetic stress input.
    from test_v4_rank_cov import synthetic

    rows = []
    for seed in range(seed_count):
        batch, truth = synthetic(seed)
        rows.append({"seed": seed, **artificial_case(batch, truth)})
    rescues = [row["seed"] for row in rows if not row["base_in_beam"] and row["hybrid_in_beam"]]
    regressions = [row["seed"] for row in rows if row["base_in_beam"] and not row["hybrid_in_beam"]]
    return {
        "status": "ARTIFICIAL_MECHANISM_PLAUSIBLE_NOT_PROMOTABLE" if rescues and regressions
                  else "STOP_NO_POSITIVE_ARTIFICIAL_RESOLUTION",
        "rule": {
            "beam_width": BEAM_WIDTH,
            "held_out_unit": "both epochs of one track",
            "aggregate": "sum of held-out whitened squared residuals",
            "shortlist": "original top 16, then LOO top 16, then original order for deterministic fill",
            "tie_break": "(cost, lexicographic mapping)",
            "candidate_truth_used_in_ranking": False,
        },
        "gate": {
            "seed_count": seed_count,
            "positive_required": "at least one base top-32 mapping rescued by the fixed hybrid shortlist",
            "negative_required": "at least one base top-32 truth mapping removed by the fixed hybrid shortlist",
            "promotion_allowed": False,
        },
        "rescues": rescues,
        "regressions": regressions,
        "rows": rows,
    }


def main(seed_count=DEFAULT_SEEDS):
    OUT.mkdir(parents=True, exist_ok=True)
    document = run(seed_count)
    document["implementation"] = str(Path(__file__))
    document["status_note"] = "Artificial gate only; no dev, formal, image, or truth input was opened."
    destination = OUT / "artificial_gate.json"
    if destination.exists():
        raise FileExistsError(destination)
    destination.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: document[key] for key in ("status", "rescues", "regressions")}, indent=2))


if __name__ == "__main__":
    main()
