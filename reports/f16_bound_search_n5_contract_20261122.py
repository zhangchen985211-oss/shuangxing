"""Versioned artificial N<=5 trials; the frozen N<=2 contract is unchanged."""
from dataclasses import dataclass
from pathlib import Path

from dualstar.evaluation.f16_coverage_replay import read_record
from dualstar.f16_search_contract import SearchCase, load_cases
from f16_bound_search_contract_20261121 import ROOT, Trial


METHOD = "f16-artificial-nested-bound-search-n5-v1"
FIXTURE = "configs/f16_bound_search_n5_20261122.json"


@dataclass(frozen=True)
class TrialN5(Trial):
    def __post_init__(self):
        if not isinstance(self.case, SearchCase) or max(self.case.shape) > 5:
            raise ValueError("Nested F16 N5 only accepts 1..5 artificial tracks per side")
        if any(type(value) is not int or not 0 <= value <= cap for value, cap in zip(
                (self.rotations, self.probes, self.sphere_splits, self.rotation_depth),
                (32, 200, 16, 12), strict=True)):
            raise ValueError("Invalid nested N5 logical budget")
        if self.axis_control is not False:
            raise ValueError("N5 trials use local spherical certificates only")

    def contract(self):
        return {**super().contract(), "method": METHOD,
                "matching": "row/column-mask integer DP; lexicographic tie; one forbidden-edge graph per chosen edge"}


def load_n5_trials(root=ROOT):
    fixture = read_record(Path(root) / FIXTURE)
    if set(fixture) != {"schema", "trials", "problems"} or fixture["schema"] != METHOD:
        raise ValueError("Unexpected nested N5 fixture schema")
    trial_fields = {"name", "problem", "mode", "rotations", "probes", "sphere_splits", "rotation_depth"}
    if not fixture["trials"] or any(set(row) != trial_fields for row in fixture["trials"]):
        raise ValueError("Unexpected nested N5 trial fields")
    cases = load_cases({"schema": "f16-artificial-search-fixture-v1", "problems": fixture["problems"], "runs": [
        {**{k: row[k] for k in ("name", "problem", "mode")}, "split_budget": 0, "pose_budget": 0, "cell_budget": 0}
        for row in fixture["trials"]]})
    return {row["name"]: TrialN5(cases[row["name"]], row["rotations"], row["probes"],
                                row["sphere_splits"], row["rotation_depth"])
            for row in fixture["trials"]}
