"""Connect the artificial G1 contracts in quarantine. No formal-generation CLI."""

from dataclasses import asdict
import json
import os
from pathlib import Path

import numpy as np

from dualstar.io.v4_reader import PIXEL_CONVENTION, TIME_CONVENTION
import v4_1_g1_entry_qa as qa
import v4_1_g1_exclusion as gate
import v4_1_g1_rendering as render
import v4_1_g1_sampling as sampling
from v4_candidate_artifacts import check_hashes, digest, load, require


LINEAGE_KIND = "fixture-g1-entry-lineage-v1"
PASSED = "FIXTURE_ENTRY_QA_PASSED_NO_AUTHORIZATION"
STOPPED = "STOP_BEFORE_RENDER"
FAILED = "FIXTURE_ENTRY_FAILED_NO_AUTHORIZATION"
SIDES = ("A", "B")


def _job(design, fixture, row):
    slot = sampling.Slot(row["n"], row["index"])
    recipe = sampling.ControlRecipe(sampling.Assignment(slot, row["role"]), row["opaque_id"], sampling.ControlSeeds(**row["seeds"]))
    scene = render.control_scene(recipe, design)
    streams = {side: render.camera_streams(recipe, side) for side in SIDES}

    def state(elements):
        return np.concatenate(design.c.kepler(elements, 0.)).tolist()

    suffix = f"{slot.n}-{slot.index}"
    proposal = {"family_key": f"{fixture}-slot-{suffix}", "base_ancestor": f"{fixture}-base-{suffix}", "n": slot.n,
                "opaque_id": recipe.opaque_id, "role": recipe.assignment.role, "reference": state(scene["reference"]),
                "observers": {side: state(scene["cameras"][side]) for side in SIDES},
                "targets": [state(el) for el in scene["targets"]], "streams": asdict(recipe.seeds) |
                {f"{k}_{side.lower()}": getattr(streams[side], k) for side in SIDES for k in ("shot", "read")}}
    return recipe, scene, streams, proposal


def prepare_lineage(design, *, key, plan, slots, expected_split_sha256, excluded_ids, excluded_seeds):
    """Use a fixed set of prior fixture slots in a prescribed order, never replacements."""
    require(type(slots) is tuple and slots and len(set(slots)) == len(slots), "Invalid fixed exercise slots")
    recipes = sampling.prepare_control_recipes(key, plan, expected_split_sha256=expected_split_sha256,
                                              excluded_ids=excluded_ids, excluded_seeds=excluded_seeds)
    by_slot = {r.assignment.slot: r for r in recipes}
    rows = [{"n": s.n, "index": s.index, "role": by_slot[s].assignment.role, "opaque_id": by_slot[s].opaque_id,
             "seeds": asdict(by_slot[s].seeds)} for s in slots]
    batch_streams = {f"split_n{n}": sampling._split_seed(key, plan.fixture, n) for n in sampling.STRATA}
    batch_streams["opaque_ids"] = sampling._seed(key, plan.fixture, "opaque-ids")
    return {"kind": LINEAGE_KIND, "fixture": plan.fixture, "split_sha256": plan.commitment, "times_s": list(render.CONTROL_TIMES),
            "recipes": rows, "proposals": {"kind": gate.PROPOSAL_KIND, "coordinates": dict(gate.COORDINATES),
                                           "bit_generator": "PCG64", "batch_streams": batch_streams,
                                           "families": [_job(design, plan.fixture, row)[-1] for row in rows]}}


def _json(path, data):
    # Exclusive, append-only records: a partial write is never an authorization.
    with path.open("x", encoding="utf-8") as out:
        json.dump(data, out, sort_keys=True, allow_nan=False)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())


def _npz(path, **arrays):
    with path.open("xb") as out:
        np.savez_compressed(out, **arrays)
        out.flush()
        os.fsync(out.fileno())
    return digest(path)


class _Journal:
    def __init__(self, path):
        path.mkdir(mode=0o700)
        self.path, self.count = path, 0

    def append(self, event, **fields):
        _json(self.path / f"{self.count:04d}.json", {"event": event, **fields})
        self.count += 1


def _camera_doc(design):
    camera = design.c.default_camera()
    require(camera["width"] == camera["height"] == 512, "Control raster differs")
    return {"K": design.c.intrinsic(camera).tolist(), "width": camera["width"], "height": camera["height"],
            "distortion_coefficients": [0.] * 5, "exposure_s": camera["exposure_s"], "time_convention": TIME_CONVENTION,
            "pixel_convention": PIXEL_CONVENTION}


def _write_private(folder, outputs):
    folder.mkdir(mode=0o700)
    return {f"{side}_truth.npz": _npz(folder / f"{side}_truth.npz", **{k: labels[k] for k in sorted(qa.TRUTH_FIELDS)})
            for side, (_, labels, _) in outputs.items()}


def _write_anonymous(folder, outputs, times, camera_doc):
    folder.parent.mkdir(mode=0o700)
    folder.mkdir(mode=0o700)
    _json(folder / "camera.json", camera_doc)
    return {"camera.json": digest(folder / "camera.json")} | {
        f"{side}.npz": _npz(folder / f"{side}.npz", images=pixels, timestamps_s=times) for side, (pixels, _, _) in outputs.items()}


def _check_staging(root, roster, files):
    require(root.is_dir() and not root.is_symlink() and {p.name for p in root.iterdir()} == {"private_truth", "anonymous_stage"},
            "Unexpected payload roots")
    for name in ("private_truth", "anonymous_stage"):
        folder = root / name
        require(folder.is_dir() and not folder.is_symlink() and {p.name for p in folder.iterdir()} == set(roster), "Fixture roster changed")
    entries = tuple(root.rglob("*"))
    actual = {p.relative_to(root).as_posix() for p in entries if not p.is_dir() or p.is_symlink()}
    dirs = {p.relative_to(root).as_posix() for p in entries if p.is_dir() and not p.is_symlink()}
    expected_dirs = {"private_truth", "anonymous_stage"} | {p for sid in roster for p in (
        f"private_truth/{sid}", f"anonymous_stage/{sid}", f"anonymous_stage/{sid}/algorithm_input")}
    require(dirs == expected_dirs, "Unexpected staged directories")
    require(actual == files.keys() and not any(p.stat().st_nlink != 1 for p in (root / f for f in files)), "Unexpected staged payload")
    check_hashes(root, files)


def run_fixture_attempt(attempt, design, lineage, requirements, sources, *, expected_lineage_sha256, expected_requirements_sha256):
    """Lock, run the whole-batch gate, then check each written fixture from disk.

    The parent is a fixture-only quarantine. No resume, overwrite, retry, or
    out-of-quarantine export. An interrupted attempt has no completion receipt.
    """
    attempt = Path(attempt)
    require(attempt.is_absolute() and attempt.parent.resolve() == attempt.parent and gate._fixture_id(attempt.name), "Invalid fixture attempt path")
    attempt.mkdir(mode=0o700)  # Restarting the same attempt cannot reach any draws.
    journal = _Journal(attempt / "journal")
    journal.append("ATTEMPT_STARTED")
    phase, current, frames, completed = "lock", None, 0, 0
    lock_path = attempt / "private_batch_lock.json"
    lock = {"kind": "fixture-g1-entry-lock-v1", "lineage": lineage, "expected_lineage_sha256": expected_lineage_sha256,
            "expected_requirements_sha256": expected_requirements_sha256, **gate.AUTHORIZATION_FLAGS}
    lock_sha = None
    exclusion = None
    terminal = None
    try:
        _json(lock_path, lock)
        locked = load(lock_path)
        lock_sha = digest(lock_path)
        journal.append("BATCH_LOCKED", sha256=lock_sha)
        if (locked != lock or locked["lineage"]["kind"] != LINEAGE_KIND or not gate._fixture_id(locked["lineage"]["fixture"])
                or gate.canonical_sha256(locked["lineage"]) != expected_lineage_sha256):
            terminal = {"status": STOPPED, "stage": "lock", "reason": "LINEAGE_LOCK_MISMATCH"}
        else:
            phase = "preflight"
            locked_lineage = locked["lineage"]
            batch = locked_lineage["proposals"]
            # The proposal digest is bound by the independently pinned full lineage above.
            exclusion = gate.check_before_render(requirements, sources, batch, expected_requirements_sha256=expected_requirements_sha256,
                                                 expected_proposals_sha256=gate.canonical_sha256(batch))
            require(all(exclusion[k] is False for k in gate.AUTHORIZATION_FLAGS), "Unexpected fixture authorization")
            if exclusion["status"] == STOPPED and exclusion["invoke_fixture_stub"] is False:
                terminal = {k: exclusion[k] for k in ("status", "stage", "reason")}
            else:
                require(exclusion["status"] == "FIXTURE_EXCLUSION_CHECK_PASSED" and exclusion["invoke_fixture_stub"] is True,
                        "Unexpected exclusion result")
                # Bind the exact renderer inputs to the checked tracks/streams,
                # for EVERY slot, before enabling the first image write.
                jobs = [_job(design, locked_lineage["fixture"], row) for row in locked_lineage["recipes"]]
                if ([job[3] for job in jobs] != batch["families"] or locked_lineage["times_s"] != list(render.CONTROL_TIMES)
                        or digest(lock_path) != lock_sha):
                    terminal = {"status": STOPPED, "stage": "preflight", "reason": "RENDER_INPUT_BINDING_MISMATCH"}
        if terminal is None:
            journal.append("ALL_SLOTS_PRECHECKED", slots=len(jobs), comparisons=exclusion["single_track_pairs"])
            phase = "stage_setup"
            payload = attempt / "quarantine"
            payload.mkdir(mode=0o700)
            (payload / "private_truth").mkdir(mode=0o700)
            (payload / "anonymous_stage").mkdir(mode=0o700)
            times = np.asarray(locked_lineage["times_s"], dtype=np.float64)
            camera_doc = _camera_doc(design)
            offsets, weights = design.c.gaussian_nodes(design.c.default_camera(), 5)
            files, roster = {}, []
            for ordinal, (recipe, scene, streams, proposal) in enumerate(jobs):
                phase, current = "render", ordinal
                journal.append("SLOT_STARTED", slot=ordinal)
                outputs = {s: render.render_control_camera(design, scene, s, times, streams=streams[s]) for s in SIDES}
                sid = recipe.opaque_id
                truth = payload / "private_truth" / sid
                stage = payload / "anonymous_stage"
                phase = "private_write"
                private = _write_private(truth, outputs)
                journal.append("PRIVATE_WRITTEN", slot=ordinal)
                phase = "anonymous_write"
                anon = _write_anonymous(stage / sid / "algorithm_input", outputs, times, camera_doc)
                journal.append("ANONYMOUS_STAGED", slot=ordinal)
                phase = "qa"
                checked_frames = qa.check_fixture_scene(stage, truth, sid, {"private": private, "anonymous": anon},
                                                        times=times, camera_doc=camera_doc, proposal=proposal, offsets=offsets, weights=weights,
                                                        local_ids={s: sampling.local_truth_ids(recipe, s) for s in SIDES},
                                                        frame_hashes={s: outputs[s][2]["frame_sha256_le_uint16"] for s in SIDES})
                journal.append("SLOT_QA_PASSED", slot=ordinal, frames=checked_frames)
                frames += checked_frames
                completed += 1
                roster.append(sid)
                files.update({f"private_truth/{sid}/{p}": h for p, h in private.items()})
                files.update({f"anonymous_stage/{sid}/algorithm_input/{p}": h for p, h in anon.items()})
                del outputs
            phase, current = "finalize", None
            require(digest(lock_path) == lock_sha, "Private batch lock changed")
            _check_staging(payload, roster, files)
            batch_qa = attempt / "private_qa_manifest.json"
            _json(batch_qa, {"batch_lock_sha256": lock_sha, "fixture_only": True, "files": files, "frames": frames,
                             **gate.AUTHORIZATION_FLAGS})
            terminal = {"status": PASSED, "stage": "finalize", "reason": None, "qa_manifest_sha256": digest(batch_qa)}
    except Exception:
        # Stable receipt codes only. No seed, scene key, path or traceback in
        # the portable receipt. A failure to write the journal itself propagates.
        terminal = {"status": STOPPED if phase in ("lock", "preflight") else FAILED,
                    "stage": phase, "reason": f"{phase.upper()}_FAILURE"}
    receipt = {**terminal, "batch_lock_sha256": lock_sha, "current_slot": current, "qa_completed_slots": completed,
               "qa_frames": frames, "no_replacement": True, **gate.AUTHORIZATION_FLAGS}
    journal.append("ATTEMPT_TERMINAL", **receipt)
    return receipt
