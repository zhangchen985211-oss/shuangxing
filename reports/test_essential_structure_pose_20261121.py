from fractions import Fraction as F

from essential_structure_pose_protocol_20261121 import ROOT, ROSTER, case_contract
from audit_essential_structure_pose_20261121 import _observations


def test_pose_contract_freezes_the_1_over_16_identity_case():
    case = case_contract(ROOT)
    assert case["amplitude_exact"] == "1/16"
    assert case["mapping_columns"] == list(range(5))
    assert len(case["roster"]) == 119 and case["roster"] == ROSTER
    assert len(case["previous_unresolved_mappings"]) == 48
    assert F(case["initial_upper_exact"]) > 48


def test_fixed_mapping_observations_have_the_expected_shape():
    observations = _observations(case_contract(ROOT))
    assert observations.m == 15
    assert observations.mapping == tuple(range(5))
    assert observations.bearing_a.shape == (15, 3)
    assert observations.bearing_b.shape == (15, 3)
