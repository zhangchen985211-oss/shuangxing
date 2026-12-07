"""N5 event producer; leaves version-one checkpoints and sources untouched."""
import fcntl
import os
from pathlib import Path
from time import monotonic_ns

from dualstar.baselines.f16_coverage import _atomic_write
from dualstar.baselines.f16_search import batch_from_case, propose_cell, propose_pose
from dualstar.evaluation.f16_search_replay import checked_exclusions
from dualstar.utils import sha256_file
from f16_bound_search_20261121 import _read_checkpoint
from f16_bound_search_n5_replay_20261122 import replay_n5_evidence


SESSION_VERSION = "f16-nested-checkpoint-n5-v1"


def run_n5_search(output, trial, *, deadline_ns, work_until_ns, head=None, slice_events=None, hook=None):
    if type(deadline_ns) is not int or monotonic_ns() >= deadline_ns:
        raise TimeoutError("N5 case deadline elapsed")
    if type(work_until_ns) is not int or work_until_ns >= deadline_ns:
        raise ValueError("N5 search needs a separate verification reserve")
    if slice_events is not None and (type(slice_events) is not int or slice_events < 0):
        raise ValueError("Invalid N5 invocation slice")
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
        state = replay_n5_evidence(trial, evidence)
        events = evidence["events"]
        initial = len(events)
        if head is None:
            _atomic_write(checkpoint, {"session": session, "evidence": evidence}, fd)
        case = trial.case
        batch = batch_from_case(case)
        while monotonic_ns() < work_until_ns and (slice_events is None or len(events) - initial < slice_events):
            action, _ = state.next()
            if action is None:
                break
            op, rotation, translation = action
            record = {"action": action, "selection": state.selection(action)}
            if op == "probe":
                node = state.node(rotation, translation)
                key = f"{rotation}:{translation}"
                bound = propose_cell(case, batch, key, node, state.midpoints)
                bound["exclusions"] = checked_exclusions(case, node, state.midpoints, bound, reject_unproved=False)
                record.update(bound=bound, pose=propose_pose(case, batch, key, node, state.midpoints))
            state.step(record)
            if monotonic_ns() >= work_until_ns:
                state = replay_n5_evidence(trial, evidence)
                break
            events.append(record)
            if hook:
                hook("before_commit", len(events))
            _atomic_write(checkpoint, {"session": session, "evidence": evidence}, fd)
            if hook:
                hook("after_commit", len(events))
        summary = state.summary()
        if monotonic_ns() >= deadline_ns:
            raise TimeoutError("N5 case deadline elapsed before writing the draft")
        if slice_events is None:
            _atomic_write(output / "search.json", {"evidence": evidence, "summary": summary}, fd)
        return {"head": sha256_file(checkpoint), "events": len(events),
                "resumed_from": initial if head is not None else None, "summary": summary,
                "stop": summary["logical_stop"] or ("work_cutoff" if slice_events is None else "invocation_slice")}
    finally:
        os.close(fd)
