from __future__ import annotations
from dataclasses import asdict
import importlib.util
from pathlib import Path

from dualstar.search.joint_session import MethodSearchConfig

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/audit_tca_joint_dev.py"
SPEC = importlib.util.spec_from_file_location("audit_tca_joint_dev", SCRIPT)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def test_fixed_subset_is_all_three_previously_registered_dev_parents():
    assert audit.SCENES == ("061f0a8a68cf59d3", "3f07a7f2ce955a86", "6a5cd909e1b1bc3f")
    assert len(set(audit.SCENES)) == 3


def test_registered_method_configs_are_identical_except_bound_method():
    configs = [asdict(MethodSearchConfig(bound_method=method, max_seconds=50., max_nodes=1024,
                                         seed=20261118)) for method in audit.METHODS]
    methods = [config.pop("bound_method") for config in configs]
    assert methods == ["b0_b1_v1", "joint_b1_v2"]
    assert configs[0] == configs[1]
    assert configs[0]["max_seconds"] == 50.
    assert configs[0]["max_nodes"] == 1024


def test_dev_gate_requires_strict_positive_global_interval_gap():
    assert audit.exact_fraction({"numerator": "1", "denominator": "2"}) > 0
    assert audit.exact_fraction({"numerator": "0", "denominator": "1"}) == 0
    assert audit.exact_fraction({"numerator": "-1", "denominator": "99"}) < 0


def test_gate_requires_both_replayed_arms_and_the_joint_positive_result():
    scene = audit.SCENES[0]
    one = {"case_id": f"{scene}/joint_b1_v2", "status": "passed", "budget_met": True,
           "metrics": {"global_gap_positive": True}}
    base = {"case_id": f"{scene}/b0_b1_v1", "status": "passed", "budget_met": True,
            "metrics": {"global_gap_positive": False}}
    assert audit.eligible_parents([one]) == []
    assert audit.eligible_parents([one, {**base, "budget_met": False}]) == []
    assert audit.eligible_parents([one, base]) == [scene]
    assert audit.eligible_parents([{**one, "metrics": {"global_gap_positive": False}}, base]) == []
