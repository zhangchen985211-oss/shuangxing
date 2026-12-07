"""Resume the frozen artificial search from independently replayed prefixes."""

from dataclasses import dataclass, replace
import fcntl
import os
from pathlib import Path
from time import monotonic_ns

from dualstar.evaluation.f16_coverage_replay import read_record
from dualstar.evaluation.f16_search_replay import checked_exclusions, replay_artifact, replay_search
from dualstar.f16_search_contract import SearchCase, make_contract
from dualstar.utils import canonical_hash, sha256_file


SCHEMA = "f16-search-checkpoint-v1"


@dataclass(frozen=True)
class Checkpoint:
    ordinal: int
    path: Path
    receipt_sha256: str
    artifact: dict


def _prefix_case(case, evidence):
    splits = len(evidence["coverage"]["split_order"])
    poses = len(evidence["poses"])
    cells = len(evidence["cells"])
    pose_cap = min(case.pose_budget, len(evidence["coverage"]["nodes"]))
    cell_cap = min(case.cell_budget, len(evidence["coverage"]["frontier_ids"]))
    if not (splits <= case.split_budget and poses <= pose_cap and cells <= cell_cap
            and (not (poses or cells) or splits == case.split_budget)
            and (not cells or poses == pose_cap)):
        raise ValueError("F16 checkpoint exceeds its registered budget or skips a stage")
    # Restore the original request for the final artifact, including caps
    # larger than the number of available poses or cells.
    return replace(case, split_budget=splits,
                   pose_budget=case.pose_budget if poses == pose_cap else poses,
                   cell_budget=case.cell_budget if cells == cell_cap else cells)


def _artifact_counts(artifact):
    evidence = artifact["evidence"]
    return (len(evidence["coverage"]["split_order"]), len(evidence["poses"]), len(evidence["cells"]))


def _filenames(journal, ordinal):
    return journal / f"{ordinal:04d}.json", journal / f"{ordinal:04d}.ready.json"


def replay_journal(journal: Path, case: SearchCase, session: dict, *, at=None) -> Checkpoint | None:
    """Validate the committed chain and independently replay the requested prefix."""
    if canonical_hash(session["case_contract"]) != canonical_hash(make_contract(case)):
        raise ValueError("F16 resume input, source or registered budget changed")
    binding = canonical_hash(session)
    previous, last_ns, latest, selected = None, session["start_ns"], None, None
    for ordinal, file in enumerate(sorted(journal.glob("*.ready.json"))):
        snapshot, ready = _filenames(journal, ordinal)
        if file != ready:
            raise ValueError("F16 checkpoint journal has a missing or unexpected receipt")
        receipt = read_record(ready)
        verified = receipt.get("verified_ns")
        if not snapshot.is_file() or snapshot.is_symlink() or ready.is_symlink():
            raise ValueError("F16 checkpoint receipt has no regular snapshot")
        expected = {"schema": SCHEMA, "ordinal": ordinal, "session_sha256": binding,
                    "previous_receipt_sha256": previous, "verified_ns": verified,
                    "artifact_sha256": sha256_file(snapshot)}
        if (type(verified) is not int or not last_ns <= verified < session["deadline_ns"]
                or canonical_hash(receipt) != canonical_hash(expected)):
            raise ValueError("F16 checkpoint receipt, clock or artifact hash changed")
        previous, last_ns = sha256_file(ready), verified
        latest = (ordinal, snapshot, previous)
        if at == ordinal:
            selected = latest
    selected = latest if at is None else selected
    if selected is None:
        if at is not None:
            raise ValueError("Requested F16 checkpoint was not committed")
        return None
    ordinal, snapshot, digest = selected
    artifact = read_record(snapshot)
    if sum(_artifact_counts(artifact)) != ordinal:
        raise ValueError("F16 checkpoint operation count differs from its committed ordinal")
    replay_artifact(_prefix_case(case, artifact["evidence"]), artifact)
    return Checkpoint(ordinal, snapshot, digest, artifact)


def _publish(journal, directory_fd, case, session, evidence, previous, hook):
    from dualstar.baselines.f16_coverage import _atomic_write

    prefix = _prefix_case(case, evidence)
    evidence = {**evidence, "contract": make_contract(prefix)}
    artifact = {"evidence": evidence, "summary": replay_search(prefix, evidence)}
    ordinal = sum(_artifact_counts(artifact))
    snapshot, ready = _filenames(journal, ordinal)
    if ready.exists() or ordinal != (previous.ordinal + 1 if previous else 0):
        raise ValueError("F16 checkpoint would overwrite a committed operation")
    _atomic_write(snapshot, artifact, directory_fd)
    digest = sha256_file(snapshot)
    if hook is not None:
        hook("before_receipt", ordinal)
    verified_ns = monotonic_ns()
    if verified_ns >= session["deadline_ns"]:
        raise TimeoutError("F16 checkpoint did not finish verification and fsync before deadline")
    _atomic_write(ready, {"schema": SCHEMA, "ordinal": ordinal, "session_sha256": canonical_hash(session),
                          "previous_receipt_sha256": previous.receipt_sha256 if previous else None,
                          "verified_ns": verified_ns, "artifact_sha256": digest}, directory_fd)
    checkpoint = Checkpoint(ordinal, snapshot, sha256_file(ready), artifact)
    if hook is not None:
        hook("after_receipt", ordinal)
    return checkpoint


def _next_evidence(case, batch, state):
    from dualstar.baselines.f16_search import partition, propose_cell, propose_pose

    evidence = state.artifact["evidence"]
    split, pose, cell = _artifact_counts(state.artifact)
    if split < case.split_budget:
        return {**evidence, "coverage": partition(replace(case, split_budget=split + 1))}
    nodes, midpoints, frontier = (evidence["coverage"][key] for key in ("nodes", "midpoints", "frontier_ids"))
    if pose < min(case.pose_budget, len(nodes)):
        key = sorted(nodes, key=lambda item: (item.count("/"), item))[pose]
        proof = propose_pose(case, batch, key, nodes[key], midpoints)
        return {**evidence, "poses": [*evidence["poses"], proof]}
    if cell < min(case.cell_budget, len(frontier)):
        key = sorted(frontier, key=lambda item: (-item.count("/"), item))[cell]
        proof = propose_cell(case, batch, key, nodes[key], midpoints)
        proof["exclusions"] = checked_exclusions(case, nodes[key], midpoints, proof, reject_unproved=False)
        return {**evidence, "cells": [*evidence["cells"], proof]}
    return None


def search_with_checkpoints(journal: Path, case: SearchCase, session: dict, *, hook=None, head=None) -> dict:
    """Use the same logical schedule and absolute deadline for every attempt."""
    from dualstar.baselines.f16_search import batch_from_case, partition

    if monotonic_ns() >= session["deadline_ns"]:
        raise TimeoutError("F16 session deadline already elapsed")
    journal.mkdir(exist_ok=True)
    directory_fd = os.open(journal, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(directory_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = replay_journal(journal, case, session)
        if head is not None and (state is None or state.receipt_sha256 != head):
            raise ValueError("F16 journal was rolled back or changed since the preceding attempt")
        recovered = None if state is None else state.ordinal
        if state is None:
            evidence = {"coverage": partition(replace(case, split_budget=0)), "poses": [], "cells": []}
            state = _publish(journal, directory_fd, case, session, evidence, None, hook)
        batch = batch_from_case(case)
        reserve_ns = min(500_000_000, (session["deadline_ns"] - session["start_ns"]) // 5)
        while monotonic_ns() + reserve_ns < session["deadline_ns"]:
            evidence = _next_evidence(case, batch, state)
            if evidence is None:
                break
            state = _publish(journal, directory_fd, case, session, evidence, state, hook)
        return {"resumed_from": recovered, "ordinal": state.ordinal, "counts": list(_artifact_counts(state.artifact)),
                "complete": state.artifact["evidence"]["contract"] == session["case_contract"],
                "receipt_sha256": state.receipt_sha256, "search_sha256": sha256_file(state.path)}
    finally:
        os.close(directory_fd)
