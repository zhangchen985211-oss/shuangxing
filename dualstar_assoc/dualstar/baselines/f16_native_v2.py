"""Native F16 v2 pose seeds and conservative cell-bound proposals."""

from time import monotonic_ns

from dualstar.baselines.f16_local import fixed_pose_bounds
from dualstar.baselines.f16_search import propose_cell, propose_pose
from dualstar.evaluation.f16_native_epoch_replay_v2 import NativeEpochReplayV2
from dualstar.evaluation.f16_search_replay import checked_exclusions
from dualstar.f16_public_contract import anchor_baseline
from dualstar.f16_search_contract import vector_record
from dualstar.f16_native_contract import NativeEpochCase, bearing_tuple
from dualstar.schema import TrackletBatch


def _propose_anchor(case, batch, index):
    quaternion = (1, 0, 0, 0)
    baseline = anchor_baseline(case, index)
    bounds = fixed_pose_bounds(batch, quaternion, baseline, epsilon_rad=case.epsilon_rad,
                              first_epoch=True)
    points = {key: edge.witness.point_a for key, edge in bounds.evidence.items()
              if edge.witness is not None}
    points[(case.epochs[0], index, index)] = case.bearing_a[0][index]
    return {
        "cell_id": f"anchor-{index}",
        "quaternion_wxyz": vector_record(quaternion),
        "baseline_a": vector_record(baseline),
        "witnesses": [
            {"key": list(key), "point_a": vector_record(point)}
            for key, point in sorted(points.items())
        ],
    }


def run_native_search_v2(case: NativeEpochCase, batch: TrackletBatch, *, work_until_ns: int) -> dict:
    """Build a resource-limited prefix whose seeds and cells are independently replayed."""
    if not isinstance(case, NativeEpochCase) or not isinstance(batch, TrackletBatch):
        raise TypeError("Native F16 v2 requires a first-epoch case and batch")
    if (batch.scene_id != case.scene_id or batch.input_hash != case.input_sha256
            or tuple(batch.epochs) != case.epochs or tuple(batch.tracklet_ids_a) != case.ids_a
            or tuple(batch.tracklet_ids_b) != case.ids_b or not batch.valid_a.all()
            or not batch.valid_b.all() or not (batch.sigma_a_rad == case.sigma_rad).all()
            or not (batch.sigma_b_rad == case.sigma_rad).all()
            or bearing_tuple(batch.bearing_a) != case.bearing_a
            or bearing_tuple(batch.bearing_b) != case.bearing_b):
        raise ValueError("Native F16 v2 batch differs from the first-epoch projection")
    if type(work_until_ns) is not int:
        raise TypeError("Native F16 v2 cutoff must be a monotonic integer timestamp")

    state, events = NativeEpochReplayV2(case), []
    while monotonic_ns() < work_until_ns:
        action, _ = state.next_action()
        if action is None:
            break
        op, rid, tid = action
        event = {"action": action}
        if op == "seed":
            event["pose"] = _propose_anchor(case, batch, int(rid[-1]))
        elif op == "probe":
            key, node = f"{rid}:{tid}", state.node(rid, tid)
            pose = propose_pose(case, batch, key, node, state.midpoints)
            bound = propose_cell(case, batch, key, node, state.midpoints)
            bound["exclusions"] = checked_exclusions(case, node, state.midpoints, bound,
                                                       reject_unproved=False)
            event.update(pose=pose, bound=bound)
        if monotonic_ns() >= work_until_ns:
            break
        state.step(event)
        events.append(event)
    return {"evidence": {"contract": state.contract, "events": events},
            "summary": state.summary()}
