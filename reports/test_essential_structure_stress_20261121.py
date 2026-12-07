from fractions import Fraction as F

from essential_structure_protocol_20261121 import candidate_upper
from essential_structure_stress_protocol_20261121 import INPUTS, ROOT, ROSTER, parent_case
from replay_essential_structure_20261121 import _candidate, _read_scene


def test_stress_case_is_frozen_1_over_16_with_zero_old_exclusions():
    case = parent_case(ROOT)
    assert case["amplitude_exact"] == "1/16"
    assert case["gram_excluded"] == 0
    assert len(case["gram_unexcluded_mappings"]) == 119
    assert case["gram_unexcluded_mappings"] == ROSTER
    assert len(INPUTS[case["input"]]) == 64


def test_candidate_and_variance_match_parent_exact_replay():
    case = parent_case(ROOT)
    replay = _candidate(case, case["mapping_columns"])
    assert replay["positive_depth_proved"]
    assert candidate_upper(replay) == F(case["upper_exact"])
    observed, epochs, vmax = _read_scene(case)
    assert len(observed) == 30 and len(epochs) == 3
    assert vmax == F(case["variance_upper_exact"])
