"""Bounded v3 all-epoch development adaptation; v1 contracts remain unchanged."""

from dataclasses import replace
from fractions import Fraction
from math import factorial

from dualstar.f16_public_contract import schedules


METHOD = "f16-inspired-v3-all-epochs-adaptation-v1"
FIT_IDS = tuple(f"fit-{i}" for i in range(4))


def adaptation_contract(case):
    n, m = case.shape
    if (case.mode != "all_epochs" or n != m or n not in (5, 6, 7) or case.policy.pose_budget != 14
            or case.epochs not in ((0, 1), (0, 1, 2))):
        raise ValueError("F16 public adaptation requires the registered square v3 all-epoch cases")
    return {"schema": "f16-v3-public-adaptation-evidence-v1", "method": METHOD,
            "base": case.contract(), "pose_schedule": "retain two anchors and eight roots, then four fitted branches",
            "fit_mapping_budget": factorial(n), "obstruction_budget": factorial(n) if n == 5 else 0,
            "mapping_order": "lexicographic by public input index",
            "fit_policy": "lowest projected essential residual proposes four branches; only all-epoch point witnesses count",
            "obstruction_policy": "exact nine-row inverse, strict contradiction; every unproved mapping remains"}


def adaptation_schedule(case, coverage):
    poses, cells = schedules(case, coverage)
    return [*poses[:10], *FIT_IDS], cells


def exact_rays(case):
    # Exact values of the normalized binary64 rays, not rounded decimal reconstructions.
    def convert(side):
        return tuple(tuple(tuple(map(Fraction, ray)) for ray in epoch) for epoch in side)

    return replace(case, bearing_a=convert(case.bearing_a), bearing_b=convert(case.bearing_b))
