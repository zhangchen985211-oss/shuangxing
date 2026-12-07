from fractions import Fraction

import pytest

from replay_essential_structure_pose_recheck_20261121 import _archived_candidate
from essential_structure_pose_recheck_protocol_20261121 import ROOT, read
from essential_structure_pose_protocol_20261121_v2 import RUN_REL as PARENT_RUN, SWEEP, case_contract
from replay_essential_structure_pose_20261121_v2 import _verify_bound_recheck


def test_archive_lookup_returns_the_single_candidate():
    payload = read(ROOT/f"{SWEEP}/analysis.json")
    candidate = _archived_candidate(payload)
    assert candidate["mapping_columns"] == [0, 1, 2, 3, 4]


@pytest.mark.parametrize("cases", [[], [{"case_id": "perturb_07", "candidate": {}}]*2])
def test_archive_lookup_rejects_missing_or_duplicate_case(cases):
    with pytest.raises(ValueError, match="exactly one"):
        _archived_candidate({"cases": cases})


def test_parent_pose_refit_artifacts_remain_readable_and_failure_is_recorded():
    analysis = read(ROOT/PARENT_RUN/"analysis.json")
    assert analysis["status"] == "COMPLETE"
    assert analysis["bound_recheck"]["structure_excluded"] == 85
    assert read(ROOT/PARENT_RUN/"verifier_monitor/terminal.json")["returncode"] == 1


def test_exact_recheck_rejects_changed_new_certificate():
    analysis = read(ROOT/PARENT_RUN/"analysis.json")
    row = next(row for row in analysis["bound_recheck"]["mappings"] if row["status"] == "exact_pd")
    row["certificate"]["multiplier_numerators"] = [0]*7
    with pytest.raises(ArithmeticError, match="not exactly positive definite"):
        _verify_bound_recheck(case_contract(ROOT), analysis, Fraction(analysis["selected"]["upper_exact"]))
