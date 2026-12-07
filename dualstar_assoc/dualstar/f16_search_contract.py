"""Input and evidence format for the small artificial F16 search exercise."""

from dataclasses import dataclass
from fractions import Fraction
from math import pi
from pathlib import Path
import re

from dualstar.f16_coverage_contract import SOURCE_PATHS as COVERAGE_SOURCES
from dualstar.utils import canonical_hash, sha256_file


SCHEMA = "f16-artificial-search-v1"
SOURCE_PATHS = (*COVERAGE_SOURCES, "f16_search_contract.py", "baselines/f16.py",
                "baselines/f16_local.py", "baselines/f16_search.py", "schema.py",
                "evaluation/f16_search_replay.py", "verify/f16_search_session.py")


@dataclass(frozen=True)
class SearchCase:
    name: str
    bearing_a: tuple
    bearing_b: tuple
    epsilon_rad: float
    mode: str
    split_budget: int
    pose_budget: int
    cell_budget: int

    def __post_init__(self):
        if (type(self.name) is not str or not re.fullmatch(r"[a-z][a-z0-9_]*", self.name)
                or self.mode not in {"first_epoch", "all_epochs"}
                or not 0 < self.epsilon_rad < pi / 2
                or not 1 <= len(self.bearing_a) == len(self.bearing_b) <= 32):
            raise ValueError("Invalid artificial F16 epochs or angular threshold")
        for side in (self.bearing_a, self.bearing_b):
            count = len(side[0])
            if not 1 <= count <= 5 or any(len(epoch) != count for epoch in side):
                raise ValueError("Artificial F16 needs 1 to 5 tracks per side at every epoch")
            if any(len(ray) != 3 or not any(ray) or
                   any(type(x) is not int or abs(x) > 1024 for x in ray)
                   for epoch in side for ray in epoch):
                raise ValueError("Expected nonzero artificial integer bearing rays")
        for cap, maximum in ((self.split_budget, 24), (self.pose_budget, 80), (self.cell_budget, 56)):
            if type(cap) is not int or not 0 <= cap <= maximum:
                raise ValueError("Invalid artificial F16 logical budget")

    @property
    def shape(self):
        return len(self.bearing_a[0]), len(self.bearing_b[0])

    @property
    def epochs(self):
        return range(1 if self.mode == "first_epoch" else len(self.bearing_a))


def load_cases(fixture):
    if (set(fixture) != {"schema", "problems", "runs"}
            or fixture["schema"] != "f16-artificial-search-fixture-v1"):
        raise ValueError("Unexpected artificial F16 fixture")
    cases = {}
    for entry in fixture["runs"]:
        fields = dict(entry)
        problem = fixture["problems"][fields.pop("problem")]
        case = SearchCase(
            **fields, epsilon_rad=float(problem["epsilon_rad"]),
            bearing_a=tuple(tuple(tuple(ray) for ray in epoch) for epoch in problem["bearing_a"]),
            bearing_b=tuple(tuple(tuple(ray) for ray in epoch) for epoch in problem["bearing_b"]),
        )
        if case.name in cases:
            raise ValueError("Duplicate artificial F16 case name")
        cases[case.name] = case
    return cases


def make_contract(case: SearchCase) -> dict:
    package = Path(__file__).resolve().parent
    return {
        "schema": SCHEMA,
        "method": "f16-artificial-product-pose-search-v1",
        "case": case.name,
        "input_sha256": canonical_hash([case.bearing_a, case.bearing_b, case.epsilon_rad]),
        "sources": {name: sha256_file(package / name) for name in SOURCE_PATHS},
        "mode": case.mode,
        "epsilon_rad": case.epsilon_rad,
        "split_budget": case.split_budget,
        "pose_budget": case.pose_budget,
        "cell_budget": case.cell_budget,
        "coverage_schedule": "refine R07; sphere child 3; rotation child 1 for depths <6 then child 0",
        "pose_schedule": "centers by increasing depth then cell ID",
        "cell_schedule": "active cells by decreasing depth then cell ID",
    }


def vector_record(values):
    return [[x.numerator, x.denominator] for x in map(Fraction, values)]


def read_vector(record, size):
    if (type(record) is not list or len(record) != size or
            any(type(pair) is not list or len(pair) != 2 or
                any(type(x) is not int for x in pair) or pair[1] <= 0 for pair in record)):
        raise ValueError("Invalid F16 rational vector")
    vector = tuple(Fraction(*pair) for pair in record)
    if not any(vector) or vector_record(vector) != record:
        raise ValueError("Expected canonical nonzero F16 rational vector")
    return vector
