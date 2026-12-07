"""Development bridge to the frozen F16 public search, not a native solver.

This entry point checks the projected input before running the existing
static-schedule search. Complete nested search and native wedge admission
remain separate work.
"""

from pathlib import Path
from time import monotonic_ns
import os

from dualstar.baselines.f16_coverage import _atomic_write
from dualstar.baselines.f16_native import run_native_search
from dualstar.f16_native_contract import NativeEpochCase, bearing_tuple
from dualstar.utils import sha256_file
from dualstar.verify.f16_public_session import run_public_session


def run_native_epoch_session(output: Path, case: NativeEpochCase, batch,
                             deadline_ns: int, search_until: int, checkpoint) -> dict:
    if not isinstance(case, NativeEpochCase):
        raise TypeError("Expected a first-epoch integration case")
    if (batch.scene_id != case.scene_id or batch.input_hash != case.input_sha256
            or tuple(batch.epochs) != case.epochs
            or tuple(batch.tracklet_ids_a) != case.ids_a or tuple(batch.tracklet_ids_b) != case.ids_b
            or bearing_tuple(batch.bearing_a) != case.bearing_a
            or bearing_tuple(batch.bearing_b) != case.bearing_b):
        raise ValueError("Search batch differs from the first-epoch projection")
    if (type(deadline_ns) is not int or type(search_until) is not int
            or search_until >= deadline_ns or monotonic_ns() >= deadline_ns):
        raise ValueError("Invalid first-epoch integration deadline")
    return run_public_session(output, case, batch, deadline_ns, search_until, checkpoint)


def run_native_epoch_native_session(output: Path, case: NativeEpochCase, batch,
                                    deadline_ns: int, search_until: int, checkpoint) -> dict:
    """Run the native nested-search prototype and publish a single artifact."""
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
        raise ValueError("Invalid first-epoch native deadline")
    output = Path(output)
    output.mkdir(exist_ok=False)
    descriptor = os.open(output, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        artifact = run_native_search(case, batch, work_until_ns=search_until)
        path = output / "final.json"
        _atomic_write(path, artifact, descriptor)
        published_ns = monotonic_ns()
        if published_ns >= deadline_ns:
            raise TimeoutError("Native F16 artifact publication exceeded its deadline")
        checkpoint(stage="final", sha256=sha256_file(path), published_ns=published_ns)
        return {"logical_budget_complete": artifact["summary"]["logical_stop"] is not None,
                "stop_reason": artifact["summary"]["logical_stop"],
                "probe_count": artifact["summary"]["counts"]["probe"],
                "split_count": artifact["summary"]["counts"]["rotate"] + artifact["summary"]["counts"]["sphere"]}
    finally:
        os.close(descriptor)
