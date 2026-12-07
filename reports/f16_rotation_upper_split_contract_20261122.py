"""Registered artificial input for the N=5 rotation-cell upper split check."""
from pathlib import Path

from dualstar.evaluation.f16_coverage_replay import read_record
from dualstar.f16_search_contract import SearchCase, load_cases
from f16_bound_search_n5_contract_20261122 import ROOT, TrialN5


METHOD = "f16-artificial-rotation-upper-split-n5-v1"
SOURCE_FIXTURE = "configs/f16_artificial_adaptation_v1.json"
SOURCE_CASE = "ambiguous_full"
CASE_NAME = "rotation_upper_split"
ROTATIONS = 10
PROBES = 96
SPHERE_SPLITS = 0
ROTATION_DEPTH = 10


def load_rotation_trial(root=ROOT):
    fixture = read_record(Path(root) / SOURCE_FIXTURE)
    if (set(fixture) != {"schema", "problems", "runs"}
            or fixture["schema"] != "f16-artificial-search-fixture-v1"):
        raise ValueError("Unexpected artificial adaptation fixture")
    source_cases = load_cases(fixture)
    if set(source_cases) != {"rotated_full", "partial_only", "ambiguous_full"}:
        raise ValueError("Unexpected source adaptation roster")
    source = source_cases[SOURCE_CASE]
    case = SearchCase(
        name=CASE_NAME,
        bearing_a=source.bearing_a,
        bearing_b=source.bearing_b,
        epsilon_rad=source.epsilon_rad,
        mode=source.mode,
        split_budget=0,
        pose_budget=0,
        cell_budget=0,
    )
    trial = TrialN5(case, ROTATIONS, PROBES, SPHERE_SPLITS, ROTATION_DEPTH)
    if case.shape != (5, 5) or len(tuple(case.epochs)) != 3 or case.mode != "all_epochs":
        raise ValueError("Rotation upper split control must be a 5x5 three-epoch input")
    return trial


def contract(trial=None):
    trial = load_rotation_trial() if trial is None else trial
    return {
        "method": METHOD,
        "source_fixture": SOURCE_FIXTURE,
        "source_case": SOURCE_CASE,
        "trial": trial.contract(),
        "diagnostic": "different rotation cells must have local cardinality uppers 4 and 5",
        "non_goal": "full-epoch competition remains accepted only when every competing bijection is below 5",
        "budgets": {
            "rotations": ROTATIONS,
            "probes": PROBES,
            "sphere_splits": SPHERE_SPLITS,
            "rotation_depth": ROTATION_DEPTH,
        },
        "expected": {
            "interval": [5, 5],
            "identity": "ambiguous",
            "competition_upper": 5,
            "rotation_upper_levels": [4, 5],
            "counts": {"probe": 54, "rotate": 10, "sphere": 0},
            "product_frontier_count": 88,
            "unprobed_product_leaves": 63,
            "local_verified_exclusions": 271,
            "logical_stop": "rotation_or_depth_budget",
        },
    }
