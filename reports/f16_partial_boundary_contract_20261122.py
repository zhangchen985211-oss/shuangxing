"""Versioned independent 3x5 artificial family for partial-matching boundaries."""
from dataclasses import dataclass
from pathlib import Path

from dualstar.evaluation.f16_coverage_replay import read_record
from dualstar.f16_search_contract import load_cases
from f16_bound_search_n5_contract_20261122 import ROOT, TrialN5


METHOD = "f16-artificial-partial-boundary-v1"
FIXTURE = "configs/f16_partial_boundary_20261122.json"


@dataclass(frozen=True)
class PartialTrial(TrialN5):
    def contract(self):
        return {**super().contract(), "method": METHOD,
                "scope": "new 3x5 artificial family; partial matching interval only"}


def load_partial_trials(root=ROOT):
    fixture = read_record(Path(root) / FIXTURE)
    if set(fixture) != {"schema", "problems", "trials"} or fixture["schema"] != METHOD:
        raise ValueError("Unexpected partial-boundary fixture schema")
    fields = {"name", "problem", "mode", "rotations", "probes", "sphere_splits", "rotation_depth"}
    if not fixture["trials"] or any(set(row) != fields for row in fixture["trials"]):
        raise ValueError("Unexpected partial-boundary trial fields")
    cases = load_cases({
        "schema": "f16-artificial-search-fixture-v1",
        "problems": fixture["problems"],
        "runs": [
            {**{key: row[key] for key in ("name", "problem", "mode")},
             "split_budget": 0, "pose_budget": 0, "cell_budget": 0}
            for row in fixture["trials"]
        ],
    })
    return {
        row["name"]: PartialTrial(
            cases[row["name"]], row["rotations"], row["probes"],
            row["sphere_splits"], row["rotation_depth"],
        )
        for row in fixture["trials"]
    }
