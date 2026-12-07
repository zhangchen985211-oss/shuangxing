"""Versioned input and logical policy for an artificial N<=2 search only."""

from dataclasses import dataclass
from pathlib import Path

from dualstar.evaluation.f16_coverage_replay import read_record
from dualstar.f16_search_contract import SearchCase, load_cases
from dualstar.utils import canonical_hash


ROOT = Path(__file__).resolve().parents[1]
SOURCE_FIXTURE = "configs/f16_artificial_search.json"
FIXTURE = "configs/f16_bound_search_20261121.json"
METHOD = "f16-artificial-nested-bound-search-v1"


@dataclass(frozen=True)
class Trial:
    case: SearchCase
    rotations: int
    probes: int
    sphere_splits: int
    rotation_depth: int
    axis_control: bool = False

    def __post_init__(self):
        if not isinstance(self.case, SearchCase) or max(self.case.shape) > 2:
            raise ValueError("Nested F16 prototype only accepts artificial N<=2")
        for value, cap in zip((self.rotations, self.probes, self.sphere_splits, self.rotation_depth),
                              (32, 400, 16, 12), strict=True):
            if type(value) is not int or not 0 <= value <= cap:
                raise ValueError("Invalid bound-search logical budget")
        if type(self.axis_control) is not bool or self.axis_control and self.case.mode != "all_epochs":
            raise ValueError("Nine-axis proof is an all-epoch artificial control only")

    @property
    def name(self):
        return self.case.name

    def contract(self):
        c = self.case
        return {"method": METHOD, "case": c.name, "shape": list(c.shape), "mode": c.mode,
                "epsilon_rad": c.epsilon_rad,
                "input_sha256": canonical_hash([c.bearing_a, c.bearing_b, c.epsilon_rad, c.mode]),
                "rotations": self.rotations, "probes": self.probes, "sphere_splits": self.sphere_splits,
                "rotation_depth": self.rotation_depth, "axis_control": self.axis_control,
                "rotation_root": "[-1,1]^3 normalized by pi; longest-axis bisection",
                "translation_roots": "eight closed octants, oriented b=R^T t",
                "queue": "max live verified upper at both levels; shallow stable sphere ties, deep stable rotation ties",
                "visit": "initial octants T7..T0; then sphere probes with center witnesses; at most one sphere split per rotation box at depth>=6",
                "confirmation_policy": "artificial_candidate_only"}


def load_bound_cases(root=ROOT):
    frozen = read_record(Path(root) / FIXTURE)
    if set(frozen) != {"schema", "trials", "added_problems"} or frozen["schema"] != METHOD:
        raise ValueError("Unexpected nested F16 fixture")
    old = read_record(Path(root) / SOURCE_FIXTURE)
    problems = {**old["problems"], **frozen["added_problems"]}
    cases = load_cases({"schema": old["schema"], "problems": problems, "runs": [
        {**{k: row[k] for k in ("name", "problem", "mode")}, "split_budget": 0, "pose_budget": 0, "cell_budget": 0}
        for row in frozen["trials"]]})
    return {row["name"]: Trial(cases[row["name"]], row["rotations"], row["probes"],
                               row["sphere_splits"], row["rotation_depth"], row.get("axis_control", False))
            for row in frozen["trials"]}
