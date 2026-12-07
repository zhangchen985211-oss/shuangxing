"""Independent synthetic fixtures and isolated, no-render gate exercise."""

from copy import deepcopy
from hashlib import sha256
import os
from pathlib import Path
import resource
import sys

from threadpoolctl import threadpool_info

import v4_1_g1_exclusion as gate
from v4_candidate_artifacts import load, require, write


JOB = {"kind": "fixture-g1-exclusion-audit-v1", **gate.AUTHORIZATION_FLAGS}
AS_BYTES = 2**31
NAMESPACES = ("mnt", "pid", "net", "ipc", "uts", "user")
REQUIREMENTS_SHA256 = "9417b7cca4609bb5be13b1ce0e7f4698c08bacef96171f5af87c104c43285150"
PROPOSALS_SHA256 = "720f571a0c255caf2ec2bd0aecff037e3224e726d9bf5883e149170f62df9569"
EXPECTED_POSITIVE = {"sources": 3, "archived_families": 4, "proposed_families": 3,
                     "history_family_pairs": 12, "within_batch_family_pairs": 3, "single_track_pairs": 1555}


def namespace_ids():
    return {name: os.readlink(f"/proc/self/ns/{name}") for name in NAMESPACES}


def _states(index, n):
    # Simple, well-separated Cartesian markers, not propagated orbits.
    return [[7_000_000 + 10_000 * index + 100 * j, 0, 0, 0, 7_600, 0] for j in range(n + 3)]


def _family(index, n, role=None):
    reference, a, b, *targets = _states(index, n)
    domains = gate.ARCHIVE_DOMAINS if role is None else gate.PROPOSAL_DOMAINS
    row = {"family_key": f"fixture-row-{index}", "base_ancestor": f"fixture-root-{index}", "opaque_id": f"S{9400 + index:04d}", "n": n,
           "reference": reference, "observers": {"A": a, "B": b}, "targets": targets,
           "streams": {key: 10_000 * index + i for i, key in enumerate(sorted(domains), 1)}}
    if role is not None:
        row["role"] = role
    return row


def _source(tag, source_class, families):
    source_id = f"fixture-{tag}"
    return {"source_id": source_id, "source_class": source_class, "version": "fixture-v1", "coordinates": dict(gate.COORDINATES),
            "bit_generator": "PCG64", "origin_sha256": sha256(f"{tag}:origin".encode()).hexdigest(),
            "review_sha256": sha256(f"{tag}:review-marker-not-a-signature".encode()).hexdigest(),
            "reserved_seeds": [900_000 + families[0]["streams"]["base"]], "families": families}


def fixture():
    sources = [_source("old-control", "legacy_control", [_family(1, 6), _family(2, 12)]),
               _source("dev-earlier", "consumed_dev", [_family(3, 8)]), _source("dev-later", "consumed_dev", [_family(4, 6)])]
    # Deliberately specified separately from the supplied row list: count alone
    # cannot conceal a renamed/replaced missing family. The expected inventory
    # and batch hashes are pinned separately above.
    required_keys = [["fixture-row-1", "fixture-row-2"], ["fixture-row-3"], ["fixture-row-4"]]
    required = [{**{k: source[k] for k in gate.SOURCE_IDENTITY}, "family_keys": keys, "catalog_sha256": gate.canonical_sha256(source)}
                for source, keys in zip(sources, required_keys, strict=True)]
    policy = {"kind": gate.POLICY_KIND, "coordinates": dict(gate.COORDINATES), "required_sources": required}
    proposals = {"kind": gate.PROPOSAL_KIND, "coordinates": dict(gate.COORDINATES), "bit_generator": "PCG64",
                 "batch_streams": {"split_n6": 31, "split_n8": 37, "opaque_ids": 41},
                 "families": [_family(11, 6, "select"), _family(12, 8, "check"), _family(13, 6, "test")]}
    return policy, sources, proposals


def _replace_track(row, state, *, position_delta=0, velocity_delta=0):
    row["targets"][-1] = list(state)
    row["targets"][-1][0] += position_delta
    row["targets"][-1][3] += velocity_delta


def cases():
    """Each case is independent, never a recovery/substitution of another case."""
    policy, sources, proposals = fixture()
    yield "clean", (policy, sources, proposals), None, False
    edits = (
        ("missing_source", "catalog", "MISSING_SOURCE", lambda p, s, b: s.pop(), False),
        ("missing_family", "catalog", "FAMILY_COVERAGE_MISMATCH", lambda p, s, b: s[0]["families"].pop(), False),
        ("same_count_wrong_family", "catalog", "FAMILY_COVERAGE_MISMATCH",
         lambda p, s, b: s[0]["families"][0].update(family_key="fixture-substituted"), False),
        ("duplicate_family", "catalog", "DUPLICATE_FAMILY_ROW",
         lambda p, s, b: s[0]["families"].append(deepcopy(s[0]["families"][0])), False),
        ("version_mismatch", "catalog", "SOURCE_VERSION_MISMATCH", lambda p, s, b: s[1].update(version="fixture-v2"), False),
        ("provenance_mismatch", "catalog", "SOURCE_PROVENANCE_MISMATCH", lambda p, s, b: s[1].update(review_sha256="1" * 64), False),
        ("catalog_corruption", "catalog", "CATALOG_DIGEST_MISMATCH", lambda p, s, b: s[0]["families"][0]["reference"].reverse(), False),
        ("coordinate_mismatch", "catalog", "COORDINATES_UNVERIFIED", lambda p, s, b: s[0]["coordinates"].update(position_unit="km"), False),
        ("shrink_required_inventory", "requirements", "REQUIREMENTS_DIGEST_MISMATCH",
         lambda p, s, b: (p["required_sources"].pop(), s.pop()), False),
        ("drop_locked_proposal", "proposals", "PROPOSALS_DIGEST_MISMATCH", lambda p, s, b: b["families"].pop(), False),
        ("reused_ancestor_renamed_family", "lineage", "FAMILY_OR_ANCESTOR_REUSED",
         lambda p, s, b: b["families"][0].update(base_ancestor=s[1]["families"][0]["base_ancestor"]), True),
        ("opaque_id_overlap", "lineage", "OPAQUE_ID_REUSED",
         lambda p, s, b: b["families"][1].update(opaque_id=s[2]["families"][0]["opaque_id"]), True),
        ("mechanism_stream_overlap", "streams", "EFFECTIVE_STREAM_CONFLICT",
         lambda p, s, b: b["families"][1]["streams"].update(read_b=s[0]["families"][1]["streams"]["noise_a"]), True),
        ("batch_stream_overlap", "streams", "EFFECTIVE_STREAM_CONFLICT",
         lambda p, s, b: b["batch_streams"].update(opaque_ids=s[1]["reserved_seeds"][0]), True),
        ("cross_n_target_observer_reuse", "orbits", "ARCHIVE_ORBIT_CONFLICT",
         lambda p, s, b: _replace_track(b["families"][0], s[0]["families"][1]["observers"]["B"]), True),
        ("cross_n_target_near_at_both_limits", "orbits", "ARCHIVE_ORBIT_CONFLICT",
         lambda p, s, b: _replace_track(b["families"][0], s[1]["families"][0]["targets"][0], position_delta=10, velocity_delta=.01), True),
        ("cross_role_new_family_conflict", "orbits", "WITHIN_BATCH_ORBIT_CONFLICT",
         lambda p, s, b: _replace_track(b["families"][2], b["families"][1]["reference"]), True),
        ("position_close_velocity_outside", None, None,
         lambda p, s, b: _replace_track(b["families"][0], s[1]["families"][0]["targets"][0], position_delta=10, velocity_delta=.0101), True),
        ("velocity_close_position_outside", None, None,
         lambda p, s, b: _replace_track(b["families"][0], s[1]["families"][0]["targets"][0], position_delta=11, velocity_delta=.01), True),
    )
    for name, stage, reason, mutate, predeclared_variant in edits:
        inputs = deepcopy((policy, sources, proposals))
        mutate(*inputs)
        yield name, inputs, (stage, reason) if reason else None, predeclared_variant


def run_cases():
    policy, _, batch = fixture()
    require(gate.canonical_sha256(policy) == REQUIREMENTS_SHA256 and gate.canonical_sha256(batch) == PROPOSALS_SHA256,
            "Fixed artificial inventory or proposal digest differs")
    results, calls = {}, []

    def fixture_render_stub(case):
        calls.append(case)  # No renderer dependency, no pixel arrays or outputs.

    for name, (requirements, side_catalog, proposed), expected_stop, predeclared_variant in cases():
        # Variant inputs are separate fixed negative/control experiments. Only
        # the explicit after-lock deletion case keeps the original batch digest.
        batch_sha = gate.canonical_sha256(proposed) if predeclared_variant else PROPOSALS_SHA256
        result = gate.check_before_render(requirements, side_catalog, proposed,
                                          expected_requirements_sha256=REQUIREMENTS_SHA256, expected_proposals_sha256=batch_sha)
        require(all(result[k] is False for k in gate.AUTHORIZATION_FLAGS), "A fixture decision changed authorization")
        if result["invoke_fixture_stub"]:
            fixture_render_stub(name)
        if expected_stop:
            require(result == {"status": "STOP_BEFORE_RENDER", "stage": expected_stop[0], "reason": expected_stop[1],
                               "invoke_fixture_stub": False, **gate.AUTHORIZATION_FLAGS}, f"Fixture rejection/codec mismatch: {name}")
        else:
            require(result == {"status": "FIXTURE_EXCLUSION_CHECK_PASSED", "invoke_fixture_stub": True, **EXPECTED_POSITIVE,
                               **gate.AUTHORIZATION_FLAGS}, f"Fixture coverage mismatch: {name}")
        results[name] = result
    require(calls == ["clean", "position_close_velocity_outside", "velocity_close_position_outside"], "Stopped case reached the fixture stub")
    return {"results": results, "fixture_stub_calls": len(calls), "stopped_cases": len(results) - len(calls),
            "fixture_requirements_sha256": REQUIREMENTS_SHA256, "fixture_proposals_sha256": PROPOSALS_SHA256}


def main():
    require(sys.argv[1:] == [] and load(Path("/config.json")) == JOB, "Only the fixed exclusion fixtures are supported")
    require(not any(Path(p).exists() for p in ("/home/DATA", "/legacy", "/input", "/eval", "/app/data", "/app/v4_1_g1_rendering.py")),
            "Unexpected catalog, data or renderer mount")
    require(all(os.statvfs(p).f_flag & os.ST_RDONLY for p in ("/", "/app", "/runtime", "/config.json")), "Unexpected writable execution input")
    require(resource.getrlimit(resource.RLIMIT_AS) == (AS_BYTES, AS_BYTES), "Worker address-space ceiling differs")
    threads = [p["num_threads"] for p in threadpool_info()]
    require(threads and set(threads) == {1}, "Expected single-thread libraries")
    summary = run_cases()
    require("generate" not in sys.modules and "v4_1_g1_rendering" not in sys.modules, "Unexpected renderer import")
    write(Path("/output/receipt.json"), {"status": "ARTIFICIAL_EXCLUSION_GATE_PASSED_NO_AUTHORIZATION", **gate.AUTHORIZATION_FLAGS, **summary,
          "actual_render_calls": 0, "real_catalog_accessed": False, "old_payloads_accessed": False, "formal_roster_or_seeds_created": False,
          "namespace_ids": namespace_ids(), "thread_counts": threads, "address_space_bytes": AS_BYTES})


if __name__ == "__main__":
    main()
