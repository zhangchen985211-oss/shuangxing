"""Pure, admin-side v4.1 sampling interface prototype for artificial fixtures only.

No OS entropy, file I/O, release state, or formal generation entry point. These
objects are private planning data, never solver input. Only ``fixture-*`` tags
are accepted; a future production namespace and workflow need separate review.
"""

from collections.abc import Iterable
from dataclasses import astuple, dataclass, field
from hashlib import sha256
import hmac
import json
import re

import numpy as np

NAMESPACE = "shuangxing/v4.1/g1-artificial/v1"
STRATA = (6, 8)
ROLES = ("select", "check", "test")
PER_ROLE = 10
PER_STRATUM = PER_ROLE * len(ROLES)
BASELINES_KM = (0.3, 3.0)


class SamplingConflict(ValueError):
    """Invalid or conflicting plan. The caller must stop, not draw a substitute."""


@dataclass(frozen=True, order=True, slots=True)
class Slot:
    n: int
    index: int

    def __post_init__(self):
        if type(self.n) is not int or self.n not in STRATA or type(self.index) is not int or not 0 <= self.index < PER_STRATUM:
            raise ValueError("Unknown artificial stratum or slot")


@dataclass(frozen=True, slots=True)
class Assignment:
    slot: Slot
    role: str


@dataclass(frozen=True, slots=True)
class SplitPlan:
    fixture: str
    assignments: tuple[Assignment, ...] = field(repr=False)

    @property
    def commitment(self):
        return sha256(_encode([NAMESPACE, self.fixture, "assignments", [astuple(a) for a in self.assignments]])).hexdigest()


@dataclass(frozen=True, slots=True, repr=False)
class ControlSeeds:
    base: int
    baseline: int
    noise_a: int
    noise_b: int
    local_id_a: int
    local_id_b: int


@dataclass(frozen=True, slots=True, repr=False)
class ControlRecipe:
    assignment: Assignment
    opaque_id: str
    seeds: ControlSeeds

    @property
    def baseline_km(self):
        # One unbiased binary draw given a uniform raw word. No parity/role rule
        # and no quota, rejection, or adjustment based on the other draws.
        return BASELINES_KM[_generator(self.seeds.baseline).bit_generator.random_raw() & 1]


def _encode(row):
    return json.dumps(row, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def _check_context(key, fixture):
    if type(key) is not bytes or len(key) != 32:
        raise ValueError("Expected a 32-byte artificial key")
    if type(fixture) is not str or not re.fullmatch(r"fixture-[a-z0-9][a-z0-9-]{0,39}", fixture):
        raise ValueError("This prototype accepts only fixture-* tags")


def _seed(key, fixture, domain, *coordinates):
    return int.from_bytes(hmac.digest(key, _encode([NAMESPACE, fixture, domain, *coordinates]), "sha256"), "big")


def _generator(seed):
    if type(seed) is not int or not 0 <= seed < 2**256:
        raise ValueError("Invalid PCG64 seed")
    return np.random.Generator(np.random.PCG64(seed))


def _stream_increment(seed):
    return _generator(seed).bit_generator.state["state"]["inc"]


def verify_separate_streams(seeds: Iterable[int], excluded_seeds: Iterable[int]):
    """Check supplied old/dev seeds and new seeds using effective PCG64 streams.

    Sharing even the increment with different initial states is rejected. An
    exclusion catalog may contain historical duplicates; new rows may not.
    This is a collision check, not proof of independence or catalog coverage.
    """
    seen = {_stream_increment(seed) for seed in excluded_seeds}
    for seed in seeds:
        increment = _stream_increment(seed)
        if increment in seen:
            raise SamplingConflict("PCG64 stream conflict; stop without replacements")
        seen.add(increment)


def _split_seed(key, fixture, n):
    return _seed(key, fixture, "split", n)


def plan_split(key: bytes, fixture: str) -> SplitPlan:
    """Phase 1: only two independent split streams; no model, base or ID draws."""
    _check_context(key, fixture)
    seeds = [_split_seed(key, fixture, n) for n in STRATA]
    verify_separate_streams(seeds, ())
    assignments = []
    for n, seed in zip(STRATA, seeds, strict=True):
        order = _generator(seed).permutation(PER_STRATUM)
        by_slot = {int(index): ROLES[pos // PER_ROLE] for pos, index in enumerate(order)}
        assignments.extend(Assignment(Slot(n, index), by_slot[index]) for index in range(PER_STRATUM))
    return SplitPlan(fixture, tuple(assignments))


def prepare_control_recipes(key: bytes, plan: SplitPlan, *, expected_split_sha256: str,
                            excluded_ids: Iterable[str], excluded_seeds: Iterable[int]) -> tuple[ControlRecipe, ...]:
    """Phase 2: bind a verified split before any artificial family streams.

    All-or-nothing. The caller supplies artificial/archived reservations; the
    code never opens a catalog. The result stays in memory in this exercise.
    """
    if plan.commitment != expected_split_sha256 or plan != plan_split(key, plan.fixture):
        raise SamplingConflict("Split commitment differs; no family derivation")
    if isinstance(excluded_ids, str):
        raise ValueError("Expected a catalog of reserved opaque IDs")
    reserved = set(excluded_ids)
    if not all(type(s) is str and re.fullmatch(r"S[0-9]{4}", s) for s in reserved):
        raise ValueError("Invalid reserved opaque ID")
    pool = [f"S{i:04d}" for i in range(10_000)]
    available = [sid for sid in pool if sid not in reserved]
    if len(available) < len(plan.assignments):
        raise SamplingConflict("Insufficient opaque IDs; stop without replacements")
    opaque_seed = _seed(key, plan.fixture, "opaque-ids")
    seeds = []
    for a in plan.assignments:
        context = (key, plan.fixture)
        slot = (a.slot.n, a.slot.index)  # Never include assigned role, visit order or worker number.
        seeds.append(ControlSeeds(
            _seed(*context, "base", *slot),
            _seed(*context, "baseline", *slot),
            _seed(*context, "noise", *slot, "control", "A"),
            _seed(*context, "noise", *slot, "control", "B"),
            _seed(*context, "local-id", *slot, "control", "A"),
            _seed(*context, "local-id", *slot, "control", "B"),
        ))
    split_seeds = [_split_seed(key, plan.fixture, n) for n in STRATA]
    verify_separate_streams((*split_seeds, opaque_seed, *(v for row in seeds for v in astuple(row))), excluded_seeds)
    chosen = _generator(opaque_seed).choice(len(available), size=len(plan.assignments), replace=False, shuffle=True)
    return tuple(ControlRecipe(a, available[index], ss) for a, index, ss in zip(plan.assignments, chosen, seeds, strict=True))


def draw_elements(n: int, base_seed: int, earth_radius_m: float):
    """Match v4 design.family's reference/target draws with explicit N and RNG.

    Only orbital elements; not a propagator, truth generator or renderer.
    """
    if (type(n) is not int or n not in STRATA or not isinstance(earth_radius_m, (int, float))
            or isinstance(earth_radius_m, bool) or not np.isfinite(earth_radius_m) or earth_radius_m <= 0):
        raise ValueError("Invalid control stratum or Earth radius")
    rng = _generator(base_seed)
    reference = np.array([earth_radius_m + rng.uniform(500e3, 900e3), rng.uniform(.0005, .003),
                          np.deg2rad(rng.uniform(25, 80)), rng.uniform(-np.pi, np.pi),
                          rng.uniform(-np.pi, np.pi), rng.uniform(-np.pi, np.pi)])
    lead = rng.uniform(55e3, 110e3)
    targets = np.tile(reference, (n, 1))
    for target in targets:
        target[0] += rng.uniform(-2000, 2000)
        target[1] += rng.uniform(-1e-4, 1e-4)
        target[2] += rng.uniform(-5e-4, 5e-4)
        target[5] += rng.uniform(.72, 1.28) * lead / reference[0]
    return reference, targets


def artificial_geometry(recipe: ControlRecipe, design):
    """Inject the numerical legacy API, not its family selector or writer."""
    reference, targets = draw_elements(recipe.assignment.slot.n, recipe.seeds.base, design.c.RE)
    geometry = {"reference": reference, "targets": targets}
    design.set_observers(geometry, recipe.baseline_km, "transverse")
    return geometry


def camera_rng(recipe: ControlRecipe, side: str):
    """Fresh noise generator for one camera; unrelated to truth-local IDs."""
    if side not in ("A", "B"):
        raise ValueError("Unknown camera")
    return _generator(recipe.seeds.noise_a if side == "A" else recipe.seeds.noise_b)


def local_truth_ids(recipe: ControlRecipe, side: str):
    """Private local ID permutation independent of camera noise."""
    if side not in ("A", "B"):
        raise ValueError("Unknown camera")
    seed, offset = (recipe.seeds.local_id_a, 101) if side == "A" else (recipe.seeds.local_id_b, 201)
    return _generator(seed).permutation(recipe.assignment.slot.n).astype(np.int32) + offset
