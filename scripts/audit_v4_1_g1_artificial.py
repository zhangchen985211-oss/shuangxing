"""Run only the fixed G1 interface exercise in an isolated source-only mount."""

from collections import Counter
from dataclasses import astuple
from hashlib import sha256
from pathlib import Path
import resource
import sys

import numpy as np
from threadpoolctl import threadpool_info

import v4_1_g1_sampling as sampling
from v4_candidate_artifacts import load, require, write
from v4_f0_worker import namespace_ids

FIXTURE = "fixture-g1-contract-v1"
FIXTURE_KEY = bytes(range(32))  # Public, never a master seed for a real batch.
SPLIT_SHA256 = "e3623f473cc7483d65d03489e02f7a461dbd9f61ddadb972c9f9f06e7f28b851"
RECIPE_SHA256 = "fcf5f4381ef3ac6aaeeb1f5dbe3b5ae97018234fd1d6c100b18c0ac46e75206d"


def require_rejected(call):
    try:
        call()
    except sampling.SamplingConflict:
        return True
    raise ValueError("Artificial conflict did not stop the interface")


def main():
    require(sys.argv[1:] == [] and load(Path("/config.json")) == {"kind": FIXTURE, "generation_authorized": False,
                                                              "release_authorized": False, "scoring_authorized": False},
            "Only the fixed G1 artificial exercise is supported")
    require(not any(Path(p).exists() for p in ("/home/DATA", "/legacy/data", "/input", "/eval", "/evaluation_only", "/app/data")),
            "Artificial worker must not see datasets or truth")
    require(list(resource.getrlimit(resource.RLIMIT_AS)) == [2**31] * 2, "Address-space limit differs")
    threads = [p["num_threads"] for p in threadpool_info()]
    require(threads and set(threads) == {1}, "Expected single-thread libraries")
    import design

    legacy_master = design.MASTER_SEED
    split = sampling.plan_split(FIXTURE_KEY, FIXTURE)
    require(split.commitment == SPLIT_SHA256, "Artificial split golden digest differs")
    reserved = ("S0001", "S0002", "S7877", "S6121")
    old_seeds = (1, 42, 20261101)
    args = {"expected_split_sha256": SPLIT_SHA256, "excluded_ids": reserved, "excluded_seeds": old_seeds}
    recipes = sampling.prepare_control_recipes(FIXTURE_KEY, split, **args)
    view = [(r.assignment.slot.n, r.assignment.slot.index, r.assignment.role, r.opaque_id, r.baseline_km) for r in recipes]
    view_sha = sha256(sampling._encode(view)).hexdigest()
    require(view_sha == RECIPE_SHA256 and len(recipes) == 60 and len({r.opaque_id for r in recipes}) == 60
            and not {r.opaque_id for r in recipes}.intersection(reserved), "Artificial recipe replay differs")
    seed_count = len({v for r in recipes for v in astuple(r.seeds)})
    require(seed_count == 360, "Slot-level seed separation differs")
    archived_overlap = require_rejected(lambda: sampling.prepare_control_recipes(FIXTURE_KEY, split, **{
        **args, "excluded_seeds": (*old_seeds, recipes[0].seeds.noise_b),
    }))
    split_tamper = require_rejected(lambda: sampling.prepare_control_recipes(FIXTURE_KEY, split, **{
        **args, "expected_split_sha256": "0" * 64,
    }))
    # Compare only four fixed numerical reference calls, not old family IDs or payloads.
    # Keep identical effective legacy seeds in the comparison; test distribution wiring
    # separately from namespace changes in the new seed flow.
    element_parity = []
    for fid in (5000, 5001, 5005, 5006):
        old = design.family(fid)
        n = len(old["targets"])
        ref, targets = sampling.draw_elements(n, design.seed(fid), design.c.RE)
        require(np.array_equal(ref, old["reference"]) and np.array_equal(targets, old["targets"]), "Reference element draws differ")
        element_parity.append(n)
    cases = []
    for n in sampling.STRATA:
        for km in sampling.BASELINES_KM:
            # Canonical first slot for each of four artificial plumbing branches.
            # This is not a filter/replacement operation on a production sample.
            recipe = next(r for r in recipes if r.assignment.slot.n == n and r.baseline_km == km)
            geometry = sampling.artificial_geometry(recipe, design)
            a, b = [design.c.kepler(geometry["cameras"][side], 0.)[0] for side in ("A", "B")]
            measured = float(np.linalg.norm(a - b))
            error = abs(measured - km * 1000.)
            require(geometry["targets"].shape == (n, 6) and geometry["direction"] == "transverse" and error <= 1e-5,
                    "Explicit N/baseline not plumbed into numerical geometry")
            a_ids, b_ids = (sampling.local_truth_ids(recipe, side) for side in ("A", "B"))
            require(sorted(a_ids.tolist()) == list(range(101, 101+n)) and sorted(b_ids.tolist()) == list(range(201, 201+n)),
                    "Local ID permutation differs")
            cases.append({"n": n, "baseline_km": km, "measured_baseline_m": measured, "absolute_error_m": error})
    require(design.MASTER_SEED == legacy_master and "generate" not in sys.modules, "Legacy master seed or writer touched")
    counts = Counter((r.assignment.slot.n, r.assignment.role) for r in recipes)
    write(Path("/output/receipt.json"), {"status": "ARTIFICIAL_SAMPLING_INTERFACE_PASSED_NO_AUTHORIZATION",
        "generation_authorized": False, "release_authorized": False, "scoring_authorized": False,
        "formal_seeds_or_roster_created": False, "images_rendered": 0, "old_payloads_accessed": False, "fixture_slots": len(recipes),
        "split_sha256": split.commitment, "artificial_view_sha256": view_sha,
        "counts_per_role": {r: {str(n): counts[n, r] for n in sampling.STRATA} for r in sampling.ROLES},
        "fixture_baseline_counts": {str(km): sum(r.baseline_km == km for r in recipes) for km in sampling.BASELINES_KM},
        "unique_slot_level_seeds": seed_count, "reference_draw_parity": element_parity, "geometry_cases": cases,
        "archived_stream_overlap_rejected": archived_overlap, "tampered_split_rejected": split_tamper,
        "namespace_ids": namespace_ids(), "thread_counts": threads, "address_space_bytes": 2**31})


if __name__ == "__main__":
    main()
