"""Propose center witnesses and cell separators for the replay-owned queues."""
import fcntl
import os
from pathlib import Path
from time import monotonic_ns

from dualstar.baselines.f16_coverage import _atomic_write
from dualstar.baselines.f16_search import batch_from_case, propose_cell, propose_pose
from dualstar.evaluation.f16_coverage_replay import read_record
from dualstar.evaluation.f16_search_replay import checked_exclusions
from dualstar.utils import canonical_hash, sha256_file

from f16_bound_search_replay_20261121 import replay_evidence


SESSION_VERSION = "f16-nested-checkpoint-v1"


def _read_checkpoint(path, session, head):
    if path.is_symlink() or not path.is_file() or sha256_file(path) != head:
        raise ValueError("F16 checkpoint rolled back or altered since its receipt")
    value = read_record(path)
    if set(value) != {"session", "evidence"} or canonical_hash(value["session"]) != canonical_hash(session):
        raise ValueError("F16 checkpoint session, contract or deadline changed")
    return value["evidence"]


def run_bound_search(output: Path, trial, *, deadline_ns, work_until_ns=None, head=None, slice_events=None, hook=None):
    """Commit complete events atomically. Resume requires the preceding digest.

    Only the isolated caller may publish a result after a separate disk replay.
    A wall cutoff yields a conservative prefix when enough time remains for
    validation and writes; a hard kill leaves at most unactivated work.
    """
    if type(deadline_ns) is not int or monotonic_ns() >= deadline_ns:
        raise TimeoutError("Nested F16 deadline elapsed")
    work_until_ns = deadline_ns if work_until_ns is None else work_until_ns
    if type(work_until_ns) is not int or work_until_ns > deadline_ns:
        raise ValueError("Invalid nested F16 work deadline")
    if slice_events is not None and (type(slice_events) is not int or slice_events < 0):
        raise ValueError("Invalid invocation slice")
    session = {"version": SESSION_VERSION, "deadline_ns": deadline_ns, "work_until_ns": work_until_ns,
               "contract": trial.contract()}
    output = Path(output)
    if head is None:
        output.mkdir(exist_ok=False)
    fd = os.open(output, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        checkpoint = output / "checkpoint.json"
        evidence = (_read_checkpoint(checkpoint, session, head) if head is not None
                    else {"contract": trial.contract(), "events": []})
        state = replay_evidence(trial, evidence)
        events = evidence["events"]
        previous = len(events)
        if head is None:
            _atomic_write(checkpoint, {"session": session, "evidence": evidence}, fd)
        case = trial.case
        batch = batch_from_case(case)
        while monotonic_ns() < work_until_ns and (slice_events is None or len(events)-previous < slice_events):
            action, _ = state.next()
            if action is None:
                break
            op, r, t = action
            record = {"action": action, "selection": state.selection(action)}
            if op == "probe":
                node = state.node(r, t)
                key = f"{r}:{t}"
                bound = propose_cell(case, batch, key, node, state.midpoints)
                bound["exclusions"] = checked_exclusions(case, node, state.midpoints, bound, reject_unproved=False)
                record.update(bound=bound, pose=propose_pose(case, batch, key, node, state.midpoints))
            state.step(record)
            if monotonic_ns() >= work_until_ns:  # Do not commit a late calculation.
                state = replay_evidence(trial, evidence)
                break
            events.append(record)
            if hook:
                hook("before_commit", len(events))
            _atomic_write(checkpoint, {"session": session, "evidence": evidence}, fd)
            if hook:
                hook("after_commit", len(events))
        summary = state.summary()
        if monotonic_ns() >= deadline_ns:
            raise TimeoutError("Nested F16 deadline elapsed before writing a draft")
        if slice_events is None:
            _atomic_write(output / "search.json", {"evidence": evidence, "summary": summary}, fd)
        return {"resumed_from": previous if head is not None else None, "events": len(events),
                "head": sha256_file(checkpoint), "summary": summary,
                "stop": summary["logical_stop"] or ("work_cutoff" if slice_events is None else "invocation_slice")}
    finally:
        os.close(fd)
