"""Run one F16 public search or independent replay under kernel resource limits."""

import argparse
import os
from pathlib import Path
import signal
from time import monotonic_ns

from f16_resource_worker import _emit, _limits


ROOT = Path(__file__).resolve().parents[1]
PUBLIC_ROOT = ROOT / "data" / "v3_public" / "solver_input"
NANO = 10**9
MEMORY_MAX = 2 * 1024**3
STAGES = ("initial", "anchors", "poses", "final")


def checked_artifacts(output, case, checkpoints):
    from dualstar.evaluation.f16_coverage_replay import read_record
    from dualstar.evaluation.f16_public_replay import replay_artifact
    from dualstar.utils import sha256_file

    previous = None
    summaries = {}
    for entry in checkpoints:
        stage = entry["stage"]
        if stage not in STAGES or stage in summaries:
            raise ValueError("Unexpected F16 public checkpoint stage")
        path = output / "search" / f"{stage}.json"
        if sha256_file(path) != entry["sha256"]:
            raise ValueError("F16 public checkpoint file digest changed")
        artifact = read_record(path)
        evidence = artifact["evidence"]
        if previous is not None and any(evidence[key][:len(previous[key])] != previous[key]
                                        for key in ("poses", "cells")):
            raise ValueError("F16 public checkpoint rewrites an earlier search prefix")
        summary = replay_artifact(case, artifact)
        if ((stage == "initial" and (summary["pose_count"] or summary["cell_count"]))
                or (stage == "anchors" and (summary["pose_count"] != min(2, case.policy.pose_budget)
                                            or summary["cell_count"]))
                or (stage == "poses" and summary["cell_count"])):
            raise ValueError("F16 public checkpoint does not match its stage")
        summaries[stage] = {key: summary[key] for key in (
            "state", "identity", "interval", "mapping", "pose_id", "competition", "coverage",
            "pose_count", "cell_count", "unchecked_cells", "local_epoch_exclusions", "logical_budget_complete",
        )}
        previous = evidence
    if not summaries or tuple(summaries) != tuple(stage for stage in STAGES if stage in summaries) or "initial" not in summaries:
        raise ValueError("F16 public checkpoint chain is missing its initial stage or out of order")
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("search", "verify"))
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--deadline-ns", type=int, required=True)
    args = parser.parse_args()
    remaining = args.deadline_ns - monotonic_ns()
    if remaining <= 0:
        raise TimeoutError("F16 public phase started after its deadline")
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.setitimer(signal.ITIMER_REAL, remaining / NANO)
    _emit("limits", **_limits(MEMORY_MAX))

    from dualstar.evaluation.f16_coverage_replay import read_record
    from dualstar.f16_public_contract import PublicPolicy, load_public_case
    from dualstar.utils import sha256_file, canonical_hash

    session = read_record(args.session)
    policy = PublicPolicy(**session["contract"]["policy"])
    expected_deadline = session["search_deadline_ns"] if args.phase == "search" else session["deadline_ns"]
    if (expected_deadline != args.deadline_ns
            or session["boot_id"] != Path("/proc/sys/kernel/random/boot_id").read_text().strip()):
        raise ValueError("F16 public worker deadline or host clock changed")
    output = args.session.parent
    scene_id = session["contract"]["scene_id"]
    mode = session["mode"]
    started = monotonic_ns()
    case, batch = load_public_case(PUBLIC_ROOT / f"{scene_id}.jsonl", scene_id, mode, policy)
    if canonical_hash(case.contract()) != canonical_hash(session["contract"]):
        raise ValueError("F16 public reader output differs from registration")
    read_ns = monotonic_ns() - started

    if args.phase == "search":
        from dualstar.verify.f16_public_session import run_public_session

        result = run_public_session(output / "search", case, batch, args.deadline_ns,
                                    session["deadline_ns"] - policy.replay_reserve_seconds * NANO,
                                    lambda **row: _emit("checkpoint", **row))
    else:
        # Write the independently checked result before the shared cutoff.
        from dualstar.evaluation.process_supervisor import _publish_terminal

        index_path = output / "checkpoints.json"
        started = monotonic_ns()
        summaries = checked_artifacts(output, case, read_record(index_path)["checkpoints"])
        replay_ns = monotonic_ns() - started
        descriptor = os.open(output, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            _publish_terminal(descriptor, {
                "session_sha256": sha256_file(args.session), "index_sha256": sha256_file(index_path),
                "summaries": summaries,
            })
        finally:
            os.close(descriptor)
        result = {"artifact_sha256": sha256_file(output / "terminal.json"), "replay_ns": replay_ns}
    _emit("result", **result, read_and_bind_ns=read_ns, **_limits(MEMORY_MAX), finished_ns=monotonic_ns())


if __name__ == "__main__":
    main()
