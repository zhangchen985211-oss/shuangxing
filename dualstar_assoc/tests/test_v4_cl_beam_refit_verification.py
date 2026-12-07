from copy import deepcopy
from itertools import islice, permutations

import pytest

from verify_v4_cl_beam_refit_20261124 import verify_saved_replay


def _fixture():
    mappings = [list(mapping) for mapping in islice(permutations(range(8)), 32)]
    registration = {"cases": {}}
    result = {"scenes": {}, "total_cases": 10, "complete_cases": 10,
              "baseline_exact_among_complete_cases": 4,
              "posthoc_exact_among_complete_cases": 10}
    predictions = {}

    for index in range(10):
        sid = f"S{index:04}"
        correct = mappings[0]
        baseline = mappings[0] if index < 4 else mappings[1]
        registration["cases"][sid] = {
            "input_hash": f"input-{sid}", "correct_mapping_columns": correct,
        }
        ranked_beam = [{"mapping_columns": mapping, "rank_J": rank + 0.25}
                       for rank, mapping in enumerate(mappings)]
        candidates = [{"mapping_columns": baseline, "J": 0.5}]
        candidates.extend({"mapping_columns": mapping, "J": rank + 100.0}
                          for rank, mapping in enumerate(mappings) if mapping != baseline)
        predictions[sid] = {"input_hash": f"input-{sid}", "diagnostics": {
            "ranked_beam": ranked_beam, "candidates": candidates,
        }}

        saved_mappings = []
        for rank, mapping in enumerate(mappings):
            original = next((item for item in candidates if item["mapping_columns"] == mapping), None)
            saved_mappings.append({
                "mapping_columns": mapping,
                "rank_J": rank + 0.25,
                "baseline_J": None if original is None else original["J"],
                "extra_refit_count": 22,
                "extra_refit_errors": 0,
                "best_feasible": {"J": 10.0 if rank == 0 else 20.0 + rank},
            })

        result["scenes"][sid] = {
            "state": "complete", "mapping_count": len(mappings),
            "mappings": saved_mappings,
            "baseline_mapping_columns": baseline,
            "baseline_scene_exact": baseline == correct,
            "winner_mapping_columns": correct, "winner_J": 10.0, "top2_gap": 11.0,
            "maps_to_rank_J": 0.25, "posthoc_scene_exact": True,
        }

    return registration, result, predictions


def test_saved_replay_verification_accepts_consistent_frozen_dicts():
    registration, result, predictions = _fixture()

    summary = verify_saved_replay(registration, result, predictions)

    assert summary["cases"] == 10
    assert summary["mappings"] == 320
    assert summary["baseline_exact"] == 4
    assert summary["posthoc_exact"] == 10
    assert summary["minimum_top2_gap"] == 11.0


def test_saved_replay_verification_rejects_synchronized_baseline_tampering():
    registration, result, predictions = _fixture()
    tampered = deepcopy(result)
    row = tampered["scenes"]["S0000"]
    row["baseline_mapping_columns"] = row["mappings"][1]["mapping_columns"]
    row["baseline_scene_exact"] = False
    tampered["baseline_exact_among_complete_cases"] = 3

    with pytest.raises(ValueError, match="baseline mapping assessment"):
        verify_saved_replay(registration, tampered, predictions)


def test_saved_replay_verification_rejects_tampered_top2_gap():
    registration, result, predictions = _fixture()
    tampered = deepcopy(result)
    tampered["scenes"]["S0000"]["top2_gap"] += 1.0

    with pytest.raises(ValueError, match="top2_gap"):
        verify_saved_replay(registration, tampered, predictions)
