"""Fixed, source-only G1 integration cases, including real fixture payload writes."""

from contextlib import ExitStack
from copy import deepcopy
import errno
import os
from pathlib import Path
import resource
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_info

from audit_v4_1_g1_exclusion import AS_BYTES, REQUIREMENTS_SHA256, fixture, namespace_ids
from audit_v4_1_g1_render_wiring import FIXTURE, KEY, SPLIT_SHA256, _forbidden
import v4_1_g1_entry as entry
import v4_1_g1_entry_qa as qa
import v4_1_g1_exclusion as gate
import v4_1_g1_rendering as render
import v4_1_g1_sampling as sampling
from v4_candidate_artifacts import digest, load, require, write


STATUS = "ARTIFICIAL_ENTRY_INTEGRATION_PASSED_NO_AUTHORIZATION"
# Four numerical branches and all three fixture role labels. These are not
# selected by QA, visibility, runtime, or association results.
SLOTS = ((6, 2, .3, "test"), (6, 0, 3., "check"), (8, 2, .3, "select"), (8, 0, 3., "check"))
EXPOSURES = 2 * len(render.CONTROL_TIMES)
LINEAGE_SHA256 = "bbf1ca995d2ad95e8c367231511a0de48f7f5433d3b222245bf74cf6f272e057"
ORBIT_POLICY_SHA256 = "73fa068d50ba55080afd1b2ceab8d293c50af12f102f292ed90d01dd69b5ed39"
STREAM_POLICY_SHA256 = "9621d253e4dd322a0b5082418dcdbf6be02732083d38abc3e4a2bf54d9b9f8be"
BINDING_LINEAGE_SHA256 = "1ad93571469e4003134c5cf045a0ddb3effdaafc430d89e62012878d93dcdb31"
JOB = {"kind": "fixture-g1-entry-integration-v1", **gate.AUTHORIZATION_FLAGS}
# (terminal status, stage, reason, render calls, QA attempts, finished slots)
EXPECT = {
    "clean_full_grid": (entry.PASSED, "finalize", None, 8, 4, 4),
    "missing_source": (entry.STOPPED, "catalog", "MISSING_SOURCE", 0, 0, 0),
    "missing_history_family": (entry.STOPPED, "catalog", "FAMILY_COVERAGE_MISMATCH", 0, 0, 0),
    "missing_locked_last_slot": (entry.STOPPED, "lock", "LINEAGE_LOCK_MISMATCH", 0, 0, 0),
    "last_slot_cross_n_orbit_conflict": (entry.STOPPED, "orbits", "ARCHIVE_ORBIT_CONFLICT", 0, 0, 0),
    "last_slot_effective_stream_conflict": (entry.STOPPED, "streams", "EFFECTIVE_STREAM_CONFLICT", 0, 0, 0),
    "last_slot_renderer_binding_mismatch": (entry.STOPPED, "preflight", "RENDER_INPUT_BINDING_MISMATCH", 0, 0, 0),
    "render_failure": (entry.FAILED, "render", "RENDER_FAILURE", 2, 0, 0),
    "private_partial_write_failure": (entry.FAILED, "private_write", "PRIVATE_WRITE_FAILURE", 2, 0, 0),
    "anonymous_partial_write_failure": (entry.FAILED, "anonymous_write", "ANONYMOUS_WRITE_FAILURE", 2, 0, 0),
    "anonymous_key_leak_after_first_slot": (entry.FAILED, "qa", "QA_FAILURE", 4, 2, 1),
    "invalid_private_reprojection": (entry.FAILED, "qa", "QA_FAILURE", 2, 1, 0),
}


def _pin_policy_variant(policy, sources, index):
    policy["required_sources"][index]["catalog_sha256"] = gate.canonical_sha256(sources[index])
    return policy


def inputs(design):
    policy, sources, _ = fixture()  # frozen artificial gate fixtures only
    rows = [r for s in sources for r in s["families"]]
    plan = sampling.plan_split(KEY, FIXTURE)
    lineage = entry.prepare_lineage(design, key=KEY, plan=plan, slots=tuple(sampling.Slot(n, i) for n, i, _, _ in SLOTS),
                                    expected_split_sha256=SPLIT_SHA256, excluded_ids=[r["opaque_id"] for r in rows],
                                    excluded_seeds=[v for s in sources for v in s["reserved_seeds"]] +
                                    [v for r in rows for v in r["streams"].values()])
    require(tuple((j[0].assignment.slot.n, j[0].assignment.slot.index, j[0].baseline_km, j[0].assignment.role)
                  for j in (entry._job(design, FIXTURE, row) for row in lineage["recipes"])) == SLOTS, "Fixed slots differ")
    orbit_policy, orbit_sources = deepcopy((policy, sources))
    orbit_sources[0]["families"][0]["targets"][-1] = deepcopy(lineage["proposals"]["families"][-1]["observers"]["B"])
    _pin_policy_variant(orbit_policy, orbit_sources, 0)
    stream_policy, stream_sources = deepcopy((policy, sources))
    stream_sources[0]["reserved_seeds"].append(lineage["proposals"]["families"][-1]["streams"]["read_b"])
    _pin_policy_variant(stream_policy, stream_sources, 0)
    missed = deepcopy(lineage)
    missed["proposals"]["families"].pop()
    mismatched = deepcopy(lineage)
    mismatched["recipes"][-1]["seeds"]["noise_b"] = 2451  # checked state/stream table left untouched
    missing_row = deepcopy(sources)
    missing_row[0]["families"].pop()
    normal = (lineage, policy, sources, LINEAGE_SHA256, REQUIREMENTS_SHA256)
    cases = dict.fromkeys(EXPECT, normal) | {
        "missing_source": (lineage, policy, sources[:-1], LINEAGE_SHA256, REQUIREMENTS_SHA256),
        "missing_history_family": (lineage, policy, missing_row, LINEAGE_SHA256, REQUIREMENTS_SHA256),
        "missing_locked_last_slot": (missed, policy, sources, LINEAGE_SHA256, REQUIREMENTS_SHA256),
        "last_slot_cross_n_orbit_conflict": (lineage, orbit_policy, orbit_sources, LINEAGE_SHA256, ORBIT_POLICY_SHA256),
        "last_slot_effective_stream_conflict": (lineage, stream_policy, stream_sources, LINEAGE_SHA256, STREAM_POLICY_SHA256),
        "last_slot_renderer_binding_mismatch": (mismatched, policy, sources, BINDING_LINEAGE_SHA256, REQUIREMENTS_SHA256),
    }
    observed = {"lineage_sha256": gate.canonical_sha256(lineage), "requirements_sha256": gate.canonical_sha256(policy),
                "orbit_policy_sha256": gate.canonical_sha256(orbit_policy), "stream_policy_sha256": gate.canonical_sha256(stream_policy),
                "binding_lineage_sha256": gate.canonical_sha256(mismatched)}
    return cases, observed


def expected_hashes():
    return {"lineage_sha256": LINEAGE_SHA256, "requirements_sha256": REQUIREMENTS_SHA256, "orbit_policy_sha256": ORBIT_POLICY_SHA256,
            "stream_policy_sha256": STREAM_POLICY_SHA256, "binding_lineage_sha256": BINDING_LINEAGE_SHA256}


def _events(attempt):
    paths = sorted((attempt / "journal").iterdir())
    require([p.name for p in paths] == [f"{i:04d}.json" for i in range(len(paths))], "Noncontiguous attempt journal")
    return [load(p) for p in paths]


def _run_case(attempt, design, name, data):
    lineage, policy, sources, lineage_sha, policy_sha = data
    actual_render, npz, check = render.render_control_camera, entry._npz, qa.check_fixture_scene
    calls, qa_calls = [], []
    qa_reason = None
    partial = b"fixture-partial-npz"
    injected = False

    def observe_render(d, scene, side, times, *, streams):
        events = _events(attempt)
        require([row["event"] for row in events[:3]] == ["ATTEMPT_STARTED", "BATCH_LOCKED", "ALL_SLOTS_PRECHECKED"]
                and events[1]["sha256"] == digest(attempt / "private_batch_lock.json")
                and events[2]["slots"] == len(SLOTS) and events[2]["comparisons"] > 0, "Renderer was called before whole-batch precheck")
        calls.append(side)
        if name == "render_failure" and side == "B":
            raise ValueError("fixed artificial render fault")
        return actual_render(d, scene, side, times, streams=streams)

    def observe_npz(path, **arrays):
        nonlocal injected
        if (name, path.name) in (("private_partial_write_failure", "B_truth.npz"), ("anonymous_partial_write_failure", "B.npz")):
            with path.open("xb") as out:
                out.write(partial)
                out.flush()
                os.fsync(out.fileno())
            injected = True
            raise OSError(errno.ENOSPC, "fixed artificial payload write fault")
        if name == "anonymous_key_leak_after_first_slot" and path.name == "B.npz" and len(calls) == 4:
            arrays["target_id"] = np.arange(1, 7, dtype=np.int32)
            injected = True
        if name == "invalid_private_reprojection" and path.name == "A_truth.npz":
            arrays["depth_m"] = arrays["depth_m"].copy()
            arrays["depth_m"][0, 0] += 1.
            injected = True
        return npz(path, **arrays)

    def observe_qa(*a, **kw):
        nonlocal qa_reason
        events = _events(attempt)
        require(events[-1]["event"] == "ANONYMOUS_STAGED" and events[-2]["event"] == "PRIVATE_WRITTEN" and
                events[-1]["slot"] == events[-2]["slot"], "QA ran before writes")
        qa_calls.append(events[-1]["slot"])
        try:
            return check(*a, **kw)
        except ValueError as fault:
            qa_reason = str(fault)
            raise

    def go():
        return entry.run_fixture_attempt(attempt, design, lineage, policy, sources, expected_lineage_sha256=lineage_sha,
                                         expected_requirements_sha256=policy_sha)

    with patch.object(render, "render_control_camera", observe_render), patch.object(entry, "_npz", observe_npz), \
            patch.object(qa, "check_fixture_scene", observe_qa), patch.multiple(sampling, plan_split=_forbidden, prepare_control_recipes=_forbidden):
        receipt = go()
        events = _events(attempt)
        try:
            go()
        except FileExistsError:
            require(_events(attempt) == events, "Repeat modified an existing attempt")
        else:
            raise ValueError("Attempt could be restarted or overwritten")
    status, stage, reason, n_render, n_qa, n_done = EXPECT[name]
    require((receipt["status"], receipt["stage"], receipt["reason"], len(calls), len(qa_calls), receipt["qa_completed_slots"]) == EXPECT[name],
            f"Unexpected terminal path in {name}: {receipt['stage']}/{receipt['reason']}")
    require(calls == ["A", "B"] * (n_render // 2) and qa_calls == list(range(n_qa)) and receipt["qa_frames"] == n_done * EXPOSURES
            and receipt["no_replacement"] is True and all(receipt[k] is False for k in gate.AUTHORIZATION_FLAGS), "Unexpected attempt order/flags")
    expected_events = ["ATTEMPT_STARTED", "BATCH_LOCKED"]
    if n_render:
        expected_events += ["ALL_SLOTS_PRECHECKED"]
    expected_events += ["SLOT_STARTED", "PRIVATE_WRITTEN", "ANONYMOUS_STAGED", "SLOT_QA_PASSED"] * n_done
    if status == entry.FAILED:
        expected_events.append("SLOT_STARTED")
        if stage in ("anonymous_write", "qa"):
            expected_events.append("PRIVATE_WRITTEN")
        if stage == "qa":
            expected_events.append("ANONYMOUS_STAGED")
    expected_events.append("ATTEMPT_TERMINAL")
    require([e["event"] for e in events] == expected_events and events[-1] == {"event": "ATTEMPT_TERMINAL", **receipt}, "Wrong journal path")
    require([e["slot"] for e in events if e["event"] == "SLOT_STARTED"] == list(range(n_done + (status == entry.FAILED)))
            and receipt["current_slot"] == (n_done if status == entry.FAILED else None), "An original slot was skipped, repeated or replaced")
    manifest = attempt / "private_qa_manifest.json"
    require(manifest.exists() == (status == entry.PASSED), "Failed attempt has a completion artifact")
    payload = attempt / "quarantine"
    require(payload.exists() == bool(n_render), "A preflight stop wrote data")
    if status == entry.PASSED:
        recorded = load(manifest)
        require(digest(manifest) == receipt["qa_manifest_sha256"] and len(recorded["files"]) == 5 * n_done
                and recorded["frames"] == n_done * EXPOSURES, "Final QA receipt differs")
    elif stage in ("private_write", "anonymous_write"):
        suffix = "B_truth.npz" if stage == "private_write" else "B.npz"
        fragments = list(payload.rglob(suffix))
        require(injected and len(fragments) == 1 and fragments[0].read_bytes() == partial, "Partial payload did not stay in quarantine")
        if stage == "private_write":
            require(not list((payload / "anonymous_stage").iterdir()), "A failing private write started anonymous staging")
    elif stage == "qa":
        message = "Invalid v4 public NPZ keys" if name == "anonymous_key_leak_after_first_slot" else "Depth, visibility or electron budget differs"
        require(injected and qa_reason == message, "QA did not detect the intended read-back fault")
    return {"terminal": receipt, "render_calls": n_render, "qa_calls": n_qa, "journal_events": expected_events,
            "whole_batch_single_track_comparisons": events[2]["comparisons"] if n_render else None,
            "same_attempt_restart_blocked": True, "batch_completion_manifest_present": manifest.exists()}


def main():
    require(sys.argv[1:] == [] and load(Path("/config.json")) == JOB, "Only the fixed artificial entry job is accepted")
    require(not any(Path(p).exists() for p in ("/home/DATA", "/legacy/data", "/legacy/src/generate.py", "/input", "/eval", "/app/data")),
            "Artificial worker can see a dataset or legacy writer")
    require(all(os.statvfs(p).f_flag & os.ST_RDONLY for p in ("/", "/app", "/legacy/src", "/runtime", "/config.json")), "Writable source mount")
    require(resource.getrlimit(resource.RLIMIT_AS) == (AS_BYTES, AS_BYTES), "Worker address-space ceiling differs")
    os.umask(0o077)
    import design

    threads = [p["num_threads"] for p in threadpool_info()]
    require(threads and set(threads) == {1}, "Expected single-thread numerical libraries")
    with ExitStack() as stack:
        stack.enter_context(patch.multiple(design, seed=_forbidden, family=_forbidden, make=_forbidden))
        stack.enter_context(patch.multiple(design.c, generate=_forbidden, sample_sensor=_forbidden))
        stack.enter_context(patch.multiple(np.random, default_rng=_forbidden, seed=_forbidden))
        cases, hashes = inputs(design)
        require(hashes == expected_hashes(), "Fixed integration fixtures differ")
        results = {}
        for i, (name, data) in enumerate(cases.items()):
            # Destroy artificial payloads after each case; persist only the
            # redacted journal summary and commitments, never the private lock.
            with TemporaryDirectory(dir="/tmp", prefix="v41-entry-") as tmp:
                results[name] = _run_case(Path(tmp) / f"fixture-attempt-{i}", design, name, data)
            print(f"{name}: {results[name]['terminal']['status']}", flush=True)
    require("generate" not in sys.modules, "Unexpected old writer import")
    write(Path("/output/receipt.json"), {"status": STATUS, **gate.AUTHORIZATION_FLAGS, "fixture_hashes": hashes, "results": results,
          "full_grid_fixture_families": len(SLOTS), "full_grid_frames": len(SLOTS) * EXPOSURES, "preflight_stops": 6,
          "failure_receipts": 5, "real_catalog_accessed": False, "old_payloads_accessed": False,
          "formal_roster_or_seeds_created": False, "association_run": False, "fixture_payload_persisted": False,
          "namespace_ids": namespace_ids(), "thread_counts": threads, "address_space_bytes": AS_BYTES})


if __name__ == "__main__":
    main()
