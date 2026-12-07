"""Public v3 input and search budgets for the F16 development comparison."""

from dataclasses import dataclass
from fractions import Fraction
from math import pi
from pathlib import Path
import re

from dualstar.io.v3_reader import read_scene
from dualstar.utils import canonical_hash


METHODS = {"first_epoch": "f16-inspired-v3-first-epoch-v1",
           "all_epochs": "f16-inspired-v3-all-epochs-v1"}


@dataclass(frozen=True)
class PublicPolicy:
    lambda_ang: int
    split_budget: int
    pose_budget: int
    cell_budget: int
    wall_seconds: int
    replay_reserve_seconds: int

    def __post_init__(self):
        if (any(type(v) is not int for v in vars(self).values())
                or self.lambda_ang not in (1, 2, 3, 4, 6)
                or not 0 <= self.split_budget <= 24
                or not 0 <= self.pose_budget <= 64
                or not 0 <= self.cell_budget <= 240
                or not 0 < self.replay_reserve_seconds < self.wall_seconds == 60):
            raise ValueError("Invalid F16 public development policy")


@dataclass(frozen=True)
class PublicCase:
    scene_id: str
    input_sha256: str
    bearing_a: tuple
    bearing_b: tuple
    ids_a: tuple[int, ...]
    ids_b: tuple[int, ...]
    source_epochs: tuple[int, ...]
    mode: str
    sigma_rad: float
    normalized_rows: int
    policy: PublicPolicy

    @property
    def epsilon_rad(self):
        return self.policy.lambda_ang * self.sigma_rad

    @property
    def shape(self):
        return len(self.ids_a), len(self.ids_b)

    @property
    def epochs(self):
        return self.source_epochs[:1] if self.mode == "first_epoch" else self.source_epochs

    def opaque_pairs(self, pairs):
        return [[self.ids_a[i], self.ids_b[j]] for i, j in pairs]

    def contract(self):
        return {
            "schema": "f16-v3-public-evidence-v1", "method": METHODS[self.mode],
            "scene_id": self.scene_id, "input_sha256": self.input_sha256,
            "normalized_bearing_sha256": canonical_hash([self.bearing_a, self.bearing_b]),
            "reader_normalization_adjustments": self.normalized_rows,
            "ids_a": list(self.ids_a), "ids_b": list(self.ids_b),
            "source_epochs": list(self.source_epochs), "epochs_used": list(self.epochs),
            "sigma_rad": self.sigma_rad, "epsilon_rad": self.epsilon_rad,
            "policy": vars(self.policy).copy(),
            "coverage_schedule": "refine R07, alternate rotation and sphere splits, retain every sibling",
            "pose_schedule": "first two lexicographic ray anchors, then eight roots and deepest non-root centers",
            "cell_schedule": "decreasing depth then cell ID over the final frontier",
        }

def load_public_case(path: Path, scene_id: str, mode: str, policy: PublicPolicy):
    if re.fullmatch(r"[0-9a-f]{16}", scene_id) is None or mode not in METHODS:
        raise ValueError("Unexpected opaque F16 scene ID or epoch mode")
    batch = read_scene(path, scene_id=scene_id)
    batch.require_core()

    def rays(array):
        return tuple(tuple(tuple(ray) for ray in epoch) for epoch in array.tolist())

    case = PublicCase(scene_id, batch.input_hash, rays(batch.bearing_a), rays(batch.bearing_b),
                      tuple(map(int, batch.tracklet_ids_a)), tuple(map(int, batch.tracklet_ids_b)),
                      tuple(map(int, batch.epochs)), mode, float(batch.sigma_a_rad[0, 0]),
                      batch.normalization_adjustments, policy)
    if not 0 < case.epsilon_rad < pi / 2:
        raise ValueError("Public sigma and lambda imply an unsupported angular threshold")
    return case, batch


def schedules(case: PublicCase, coverage: dict):
    nodes = coverage["nodes"]

    def deepest(key):
        return -key.count("/"), key

    roots = sorted(key for key in nodes if "/" not in key)
    children = sorted((key for key in nodes if "/" in key), key=deepest)
    pose_ids = (["anchor-0", "anchor-1"] + roots + children)[:case.policy.pose_budget]
    cell_ids = sorted(coverage["frontier_ids"], key=deepest)[:case.policy.cell_budget]
    return pose_ids, cell_ids


def anchor_baseline(case: PublicCase, index: int):
    # Identity rotation; X=u, X+b=v is a known first-epoch point pair.
    a, b = (tuple(map(Fraction, rays[0][index])) for rays in (case.bearing_a, case.bearing_b))
    diff = tuple(v - u for u, v in zip(a, b, strict=True))
    return diff if any(diff) else b
