"""Generate a first-epoch nested-search prefix with conservative separators."""

from time import monotonic_ns

from dualstar.baselines.f16_search import propose_cell, propose_pose
from dualstar.evaluation.f16_native_epoch_replay import NativeEpochReplay
from dualstar.evaluation.f16_search_replay import checked_exclusions
from dualstar.f16_native_contract import NativeEpochCase, bearing_tuple
from dualstar.schema import TrackletBatch


def run_native_search(case: NativeEpochCase, batch: TrackletBatch, *, work_until_ns: int) -> dict:
    """Build a complete, independently replayable prefix. No formal confirmation.

    The operation loop uses a soft cutoff; the resource worker enforces the
    hard deadline. Numerical proposals are never used as search-state bounds.
    """
    if not isinstance(case, NativeEpochCase) or not isinstance(batch, TrackletBatch):
        raise TypeError("Native search requires a first-epoch case and batch")
    if (batch.scene_id != case.scene_id or batch.input_hash != case.input_sha256
            or tuple(batch.epochs) != case.epochs or tuple(batch.tracklet_ids_a) != case.ids_a
            or tuple(batch.tracklet_ids_b) != case.ids_b or not batch.valid_a.all() or not batch.valid_b.all()
            or not (batch.sigma_a_rad == case.sigma_rad).all() or not (batch.sigma_b_rad == case.sigma_rad).all()
            or bearing_tuple(batch.bearing_a) != case.bearing_a or bearing_tuple(batch.bearing_b) != case.bearing_b):
        raise ValueError("Native search batch differs from the first-epoch projection")
    if type(work_until_ns) is not int:
        raise TypeError("Native search cutoff must be a monotonic integer timestamp")
    state, events = NativeEpochReplay(case), []
    while monotonic_ns() < work_until_ns:
        action, _ = state.next_action()
        if action is None:
            break
        op, rid, tid = action
        event = {"action": action}
        if op == "probe":
            key, node = f"{rid}:{tid}", state.node(rid, tid)
            pose = propose_pose(case, batch, key, node, state.midpoints)
            bound = propose_cell(case, batch, key, node, state.midpoints)
            bound["exclusions"] = checked_exclusions(case, node, state.midpoints, bound, reject_unproved=False)
            event.update(pose=pose, bound=bound)
        if monotonic_ns() >= work_until_ns:
            break  # An uncommitted operation contributes neither a bound nor a split.
        state.step(event)
        events.append(event)
    return {"evidence": {"contract": state.contract, "events": events}, "summary": state.summary()}
