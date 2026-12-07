"""Fixed artificial inputs only. No legacy scene payloads or production keys."""

from collections import Counter
from dataclasses import astuple, replace
from hashlib import sha256

import numpy as np
import pytest

from v4_1_g1_sampling import (
    Assignment, BASELINES_KM, SamplingConflict, Slot, artificial_geometry, camera_rng, draw_elements,
    local_truth_ids, plan_split, prepare_control_recipes, verify_separate_streams,
)
import v4_1_g1_sampling as sampling

KEY = bytes(range(32))
TAG = "fixture-g1-contract-v1"
PLAN_SHA = "e3623f473cc7483d65d03489e02f7a461dbd9f61ddadb972c9f9f06e7f28b851"
RECIPE_VIEW_SHA = "fcf5f4381ef3ac6aaeeb1f5dbe3b5ae97018234fd1d6c100b18c0ac46e75206d"
RESERVED = ("S0001", "S0002", "S7877", "S6121")
ARCHIVE_SEEDS = (1, 42, 20261101)


def make_plan():
    return plan_split(KEY, TAG)


def recipes(plan=None, **kwargs):
    plan = plan or make_plan()
    return prepare_control_recipes(KEY, plan, **{
        "expected_split_sha256": plan.commitment, "excluded_ids": RESERVED, "excluded_seeds": ARCHIVE_SEEDS, **kwargs,
    })


def view(rows):
    return [(r.assignment.slot.n, r.assignment.slot.index, r.assignment.role, r.opaque_id, r.baseline_km) for r in rows]


def test_split_is_only_two_stratum_streams_before_any_family_draw(monkeypatch):
    original = sampling._seed
    calls = []

    def seen(key, fixture, domain, *coordinates):
        calls.append((domain, coordinates))
        return original(key, fixture, domain, *coordinates)

    monkeypatch.setattr(sampling, "_seed", seen)
    plan = make_plan()
    assert calls == [("split", (6,)), ("split", (8,))]
    assert plan.commitment == PLAN_SHA
    assert Counter((a.slot.n, a.role) for a in plan.assignments) == {(n, r): 10 for n in (6, 8) for r in sampling.ROLES}
    assert [a.slot for a in plan.assignments] == [Slot(n, i) for n in (6, 8) for i in range(30)]


def test_reproducible_commitment_recipes_and_unbalanced_baseline_draws():
    first, second = recipes(), recipes(excluded_ids=reversed(RESERVED), excluded_seeds=reversed(ARCHIVE_SEEDS))
    assert first == second
    assert sha256(sampling._encode(view(first))).hexdigest() == RECIPE_VIEW_SHA
    assert Counter(x.baseline_km for x in first) == {0.3: 31, 3.0: 29}  # A fixture, not a frequency test.
    assert Counter((x.assignment.slot.n, x.baseline_km) for x in first) == {
        (6, 0.3): 15, (6, 3.): 15, (8, 0.3): 16, (8, 3.): 14,
    }
    assert {(x.assignment.slot.index % 2, x.baseline_km) for x in first} == {(p, b) for p in (0, 1) for b in BASELINES_KM}
    assert not set(RESERVED) & {r.opaque_id for r in first}
    assert len({r.opaque_id for r in first}) == len(first) == 60
    assert [r.assignment for r in first] == list(make_plan().assignments)


@pytest.mark.parametrize("tamper", ["digest", "swapped_roles", "missing_slot", "duplicate", "different_tag"])
def test_fails_closed_on_tampered_split_before_any_family_stream(monkeypatch, tamper):
    p = make_plan()
    digest = p.commitment
    if tamper == "digest":
        digest = "0" * 64
    elif tamper == "swapped_roles":
        a, middle, b, *rest = p.assignments  # check and test; preserve quota and slot order.
        p = replace(p, assignments=(Assignment(a.slot, b.role), middle, Assignment(b.slot, a.role), *rest))
        digest = p.commitment  # Even a self-consistently recomputed lock is not an allowed resplit.
    elif tamper == "missing_slot":
        p = replace(p, assignments=p.assignments[:-1])
        digest = p.commitment
    elif tamper == "duplicate":
        p = replace(p, assignments=p.assignments[:-1] + p.assignments[:1])
        digest = p.commitment
    else:
        p = replace(p, fixture="fixture-changed")
        digest = p.commitment
    original_seed = sampling._seed

    def split_only(key, fixture, domain, *coords):
        assert domain == "split"
        return original_seed(key, fixture, domain, *coords)

    monkeypatch.setattr(sampling, "_seed", split_only)
    with pytest.raises(SamplingConflict, match="Split commitment"):
        recipes(p, expected_split_sha256=digest)


def test_stream_coordinates_do_not_include_role_order_or_opaque_id():
    before = recipes()
    other_ids = recipes(excluded_ids=(*RESERVED, before[0].opaque_id))
    assert [x.assignment for x in before] == [x.assignment for x in other_ids]
    assert [x.seeds for x in before] == [x.seeds for x in other_ids]
    assert [x.baseline_km for x in before] == [x.baseline_km for x in other_ids]
    assert before[0].opaque_id not in {r.opaque_id for r in other_ids}
    reversed_rows = list(reversed(before))
    assert [x.baseline_km for x in reversed_rows][::-1] == [x.baseline_km for x in before]
    # Reconstruct the inputs to HMAC for a single slot; roles are not included.
    sample = before[0]
    assert sample.seeds.base == sampling._seed(KEY, TAG, "base", 6, 0)
    assert sample.seeds.baseline == sampling._seed(KEY, TAG, "baseline", 6, 0)
    assert sample.seeds.noise_a == sampling._seed(KEY, TAG, "noise", 6, 0, "control", "A")
    assert sample.seeds.local_id_b == sampling._seed(KEY, TAG, "local-id", 6, 0, "control", "B")


def test_base_noise_local_identity_and_baseline_are_separate():
    row = recipes()[0]
    a = camera_rng(row, "A")
    # Consuming additional noise does not move the other camera or ID streams.
    a.random(397)
    for side, start in (("A", 101), ("B", 201)):
        ids = local_truth_ids(row, side)
        assert ids.dtype == np.int32 and sorted(ids.tolist()) == list(range(start, start+6))
        assert np.array_equal(local_truth_ids(row, side), ids)
        assert np.array_equal(camera_rng(row, side).random(7), camera_rng(row, side).random(7))
    assert not np.array_equal(camera_rng(row, "A").random(16), camera_rng(row, "B").random(16))
    verify_separate_streams(astuple(row.seeds), ARCHIVE_SEEDS)


def test_archived_stream_overlap_stops_before_any_geometry():
    r = recipes()[0]
    with pytest.raises(SamplingConflict, match="stop without replacements"):
        recipes(excluded_seeds=(*ARCHIVE_SEEDS, r.seeds.noise_b))
    with pytest.raises(SamplingConflict, match="stop without replacements"):
        recipes(excluded_seeds=(sampling._split_seed(KEY, TAG, 8),))


def test_detects_effective_stream_collision_even_when_numeric_seeds_differ(monkeypatch):
    original = sampling._stream_increment
    assert 88 != 99
    monkeypatch.setattr(sampling, "_stream_increment", lambda seed: original(88 if seed == 99 else seed))
    with pytest.raises(SamplingConflict, match="PCG64 stream conflict"):
        verify_separate_streams((99,), (88,))
    with pytest.raises(SamplingConflict, match="PCG64 stream conflict"):
        verify_separate_streams((88, 99), ())


def test_exhausted_or_malformed_id_catalog_rejected():
    with pytest.raises(SamplingConflict, match="Insufficient opaque IDs"):
        recipes(excluded_ids=(f"S{i:04d}" for i in range(9941)))
    for bad in ("S9999", ["S10000"], ["../../input"], [4]):
        with pytest.raises(ValueError, match="reserved opaque ID"):
            recipes(excluded_ids=bad)


@pytest.mark.parametrize(("key", "tag"), [(b"short", TAG), (bytearray(32), TAG), (KEY, "production"), (KEY, "fixture-../bad")])
def test_fixture_only_inputs(key, tag):
    with pytest.raises(ValueError):
        plan_split(key, tag)


@pytest.mark.parametrize("n", [6, 8])
def test_explicit_n_and_baseline_follow_injected_numerical_api(n):
    calls = []

    class Design:
        class c:
            RE = 6_378_137.

        @staticmethod
        def set_observers(data, baseline, direction):
            calls.append((baseline, direction))
            data["baseline_km"] = baseline

    # Same N, same base elements, two different baseline draws in two calls.
    rows = recipes()
    [row] = [r for r in rows if r.assignment.slot == Slot(n, 0)]
    other = next(x for x in rows if x.baseline_km != row.baseline_km)
    variant = replace(row, seeds=replace(row.seeds, baseline=other.seeds.baseline))
    a, b = artificial_geometry(row, Design), artificial_geometry(variant, Design)
    assert calls == [(row.baseline_km, "transverse"), (other.baseline_km, "transverse")]
    assert a["targets"].shape == b["targets"].shape == (n, 6)
    assert np.array_equal(a["reference"], b["reference"]) and np.array_equal(a["targets"], b["targets"])
    assert [a["baseline_km"], b["baseline_km"]] == [row.baseline_km, other.baseline_km]


def test_no_unsupported_strata_or_camera():
    for bad in (True, 7, 6., "8"):
        with pytest.raises(ValueError):
            Slot(bad, 0)
        with pytest.raises(ValueError):
            draw_elements(bad, 1, 6_378_137.)
    row = recipes()[0]
    with pytest.raises(ValueError, match="Unknown camera"):
        camera_rng(row, "C")
    with pytest.raises(ValueError, match="Unknown camera"):
        local_truth_ids(row, "C")
