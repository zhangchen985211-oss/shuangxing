from __future__ import annotations

import sys
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dualstar_assoc/tests"))
from v3_rebuild_v1_completion import PARTIALS, propose, solve_completion

from dualstar.geometry.essential import essential_from_pose
from dualstar.geometry.objective import evaluate_objective, observations_for_mapping
from dualstar.geometry.refinement import check_positive_depth
from test_geometry import make_synthetic_batch

cv2.setNumThreads(1)
TRUTH = (2, 4, 1, 0, 3)


@pytest.mark.parametrize("k", [2, 3])
def test_partial_three_track_proposal_recovers_artificial_truth_and_replays(k):
    batch, _, _, truth = make_synthetic_batch(
        k=k, permutation=TRUTH, seed=101,
    )
    result = propose(batch, base_mappings=set(), seed=2026112503,
                     v_floor=1e-24, deadline=time.monotonic() + 10)

    assert len(PARTIALS) == 600
    assert result["status"] == "complete"
    assert result["partials_started"] == 600
    assert result["five_point_calls"] + result["rank_deficient"] == 600
    assert result["unique_witnessed"] > 0
    witness = result["selected"][0]
    assert tuple(witness["mapping_columns"]) == truth
    assert [truth[i] for i in witness["partial_a"]] == witness["partial_b"]
    assert len(set(witness["seed_rows"])) == 5

    observations = observations_for_mapping(batch, truth)
    rotation = np.asarray(witness["pose"]["R"])
    translation = np.asarray(witness["pose"]["t"])
    E = essential_from_pose(rotation, translation)
    assert check_positive_depth(rotation, translation, observations)[0]
    assert evaluate_objective(E, observations, v_floor=1e-24).J == pytest.approx(witness["J"], abs=1e-20)
    assert witness["J"] < 1e-18


def test_degenerate_partial_tracklets_are_not_proposed():
    batch, _, _, _ = make_synthetic_batch(k=2, permutation=TRUTH, seed=102)
    a = np.broadcast_to(np.array([0., 0., 1.]), batch.bearing_a.shape).copy()
    b = np.broadcast_to(np.array([0., 0., 1.]), batch.bearing_b.shape).copy()
    degenerate = replace(batch, bearing_a=a, bearing_b=b)
    result = propose(degenerate, base_mappings=set(), seed=2026112503,
                     v_floor=1e-24, deadline=time.monotonic() + 10)
    assert result["status"] == "complete"
    assert result["rank_deficient"] == 600
    assert result["selected"] == []


def test_proposal_timeout_returns_no_partial_candidates():
    batch, _, _, _ = make_synthetic_batch(k=2, permutation=TRUTH, seed=103)
    result = propose(batch, base_mappings=set(), seed=2026112503,
                     v_floor=1e-24, deadline=time.monotonic() - 1)
    assert result["status"] == "timeout"
    assert result["partials_started"] == 0
    assert result["selected"] == []


def test_integrated_timeout_preserves_baseline_candidate(monkeypatch):
    batch, _, _, _ = make_synthetic_batch(k=2, permutation=TRUTH, seed=104)
    import v3_rebuild_v1_completion as completion

    monkeypatch.setattr(completion, "PROPOSAL_SECONDS", 0.0)
    result = solve_completion(batch, params={
        "mode": "beam", "seed": 2026112503, "budget_s": 10., "beam_width": 4,
        "five_point_subsets": 1, "max_nfev": 40,
        "seed_family": "completion-test", "v_floor": 1e-24,
        "ftol": 1e-10, "xtol": 1e-10, "gtol": 1e-10,
    }, deadline=time.monotonic() + 10)
    assert result["status"] == "timeout"
    assert result["top_candidates"] == result["baseline"]["diagnostics"]["top_candidates"]
    assert result["predicted_mapping"] == result["baseline"]["predicted_mapping"]
    assert result["confirmation_policy"] == "candidate_only"


def test_proposals_use_no_complete_ranking_and_deduplicate_baseline():
    batch, _, _, truth = make_synthetic_batch(k=2, permutation=TRUTH, seed=101)
    a = propose(batch, base_mappings=set(), seed=2026112503,
                v_floor=1e-24, deadline=time.monotonic() + 10)
    b = propose(batch, base_mappings={truth}, seed=2026112503,
                v_floor=1e-24, deadline=time.monotonic() + 10)
    assert a["status"] == b["status"] == "complete"
    assert a["unique_witnessed"] == b["unique_witnessed"]
    assert b["unique_novel"] == a["unique_novel"] - 1
    assert b["selected"][:-1] == a["selected"][1:]
