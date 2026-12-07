"""One isolated worker for the native first-epoch F16 development run."""

import argparse
import json
import os
from pathlib import Path
import signal
from time import monotonic_ns

from dualstar.evaluation.f16_coverage_replay import read_record
from dualstar.f16_native_contract import NativeEpochPolicy, load_native_epoch_case
from dualstar.f16_native_search_v2 import run_native_epoch_session_v2
from dualstar.utils import canonical_hash, sha256_file, write_json
from dualstar.evaluation.f16_native_epoch_replay_v2 import (
    native_v2_contract, replay_native_epoch_artifact_v2,
)


NANO = 10**9
INPUT = Path("/input/scene.jsonl")


def emit(event, **fields):
    print(json.dumps({"event": event, **fields}, allow_nan=False), flush=True)


def load_bound_case(session):
    policy = NativeEpochPolicy(**session["contract"]["policy"])
    case, batch = load_native_epoch_case(INPUT, session["scene_id"], policy)
    if canonical_hash(case.native_contract()) != canonical_hash(session["contract"]):
        raise ValueError("Native worker reader output differs from the registered contract")
    return case, batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("search", "verify"))
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--deadline-ns", type=int, required=True)
    args = parser.parse_args()
    session = read_record(args.session)
    if session["deadline_ns"] != args.deadline_ns or monotonic_ns() >= args.deadline_ns:
        raise TimeoutError("Native F16 worker deadline is invalid or elapsed")
    remaining = (args.deadline_ns - monotonic_ns()) / NANO
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.setitimer(signal.ITIMER_REAL, remaining)
    case, batch = load_bound_case(session)
    if canonical_hash(native_v2_contract(case)) != session.get("native_v2_contract_sha256"):
        raise ValueError("Native v2 search contract differs from the registered session")
    output = Path("/output")

    if args.phase == "search":
        search_until = session["search_deadline_ns"]
        if search_until >= args.deadline_ns or monotonic_ns() >= search_until:
            raise TimeoutError("Native F16 search reserve is invalid")
        result = run_native_epoch_session_v2(
            output / "search", case, batch, args.deadline_ns, search_until,
            lambda **row: emit("checkpoint", **row),
        )
        artifact_path = output / "search" / "final.json"
        write_json(output / "search_result.json", {
            "result": result, "artifact_sha256": sha256_file(artifact_path),
            "finished_ns": monotonic_ns(),
        })
        emit("result", **result, artifact_sha256=sha256_file(artifact_path), finished_ns=monotonic_ns())
        return

    artifact_path = output / "search" / "final.json"
    artifact = read_record(artifact_path)
    summary = replay_native_epoch_artifact_v2(case, artifact)
    replay_done_ns = monotonic_ns()
    if replay_done_ns >= args.deadline_ns:
        raise TimeoutError("Native F16 independent replay missed the shared deadline")
    terminal = {
        "status": "verified_native_prefix", "scene_id": case.scene_id,
        "contract_sha256": canonical_hash(native_v2_contract(case)),
        "search_sha256": sha256_file(artifact_path), "summary_sha256": canonical_hash(summary),
        "summary": summary, "replay_done_ns": replay_done_ns,
        "deadline_ns": args.deadline_ns, "truth_read": False,
        "calibration_or_test_algorithm_runs": 0, "formal_reference_admitted": False,
    }
    write_json(output / "terminal.json", terminal)
    emit("verified", summary_sha256=terminal["summary_sha256"], replay_done_ns=replay_done_ns)


if __name__ == "__main__":
    main()
