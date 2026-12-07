"""Session and atomic publication helpers for native F16 v2."""

import os
from pathlib import Path
from time import monotonic_ns

from dualstar.baselines.f16_coverage import _atomic_write
from dualstar.baselines.f16_native_v2 import run_native_search_v2
from dualstar.evaluation.f16_native_epoch_replay_v2 import replay_native_epoch_artifact_v2
from dualstar.f16_native_contract import NativeEpochCase, bearing_tuple
from dualstar.utils import sha256_file


def run_native_epoch_session_v2(output: Path, case: NativeEpochCase, batch,
                                deadline_ns: int, search_until: int, checkpoint) -> dict:
    if not isinstance(case, NativeEpochCase):
        raise TypeError("Expected a first-epoch native case")
    if (batch.scene_id != case.scene_id or batch.input_hash != case.input_sha256
            or tuple(batch.epochs) != case.epochs
            or tuple(batch.tracklet_ids_a) != case.ids_a or tuple(batch.tracklet_ids_b) != case.ids_b
            or bearing_tuple(batch.bearing_a) != case.bearing_a
            or bearing_tuple(batch.bearing_b) != case.bearing_b):
        raise ValueError("Search batch differs from the first-epoch projection")
    if (type(deadline_ns) is not int or type(search_until) is not int
            or search_until >= deadline_ns or monotonic_ns() >= deadline_ns):
        raise ValueError("Invalid first-epoch native v2 deadline")

    output = Path(output)
    output.mkdir(exist_ok=False)
    descriptor = os.open(output, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        artifact = run_native_search_v2(case, batch, work_until_ns=search_until)
        path = output / "final.json"
        _atomic_write(path, artifact, descriptor)
        published_ns = monotonic_ns()
        if published_ns >= deadline_ns:
            raise TimeoutError("Native F16 v2 artifact publication exceeded its deadline")
        replay_native_epoch_artifact_v2(case, artifact)
        checkpoint(stage="final", sha256=sha256_file(path), published_ns=published_ns)
        stop_reason = artifact["summary"]["logical_stop"]
        return {"logical_budget_complete": stop_reason is not None,
                "stop_reason": stop_reason,
                "seed_count": artifact["summary"]["counts"]["seed"],
                "probe_count": artifact["summary"]["counts"]["probe"],
                "split_count": (artifact["summary"]["counts"]["rotate"]
                                + artifact["summary"]["counts"]["sphere"])}
    finally:
        os.close(descriptor)
