"""Isolated worker and independent verifier for the 3x5 partial-boundary family."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic_ns

from dualstar.evaluation.f16_coverage_replay import read_record
from dualstar.utils import canonical_hash, sha256_file, write_json
from f16_bound_search_n5_replay_20261122 import replay_n5
from f16_partial_boundary_contract_20261122 import load_partial_trials


NANO = 10**9
RESERVE_SECONDS = 10
WALL_SECONDS = 60


def require(condition, message):
    if not condition:
        raise ValueError(message)


def replay_committed_draft(trial, output, deadline_ns):
    draft = output / "draft/search.json"
    checkpoint = output / "draft/checkpoint.json"
    value = read_record(draft)
    committed = read_record(checkpoint)
    require(
        committed["session"] == {
            "version": "f16-nested-checkpoint-n5-v1", "deadline_ns": deadline_ns,
            "work_until_ns": deadline_ns - RESERVE_SECONDS * NANO, "contract": trial.contract(),
        }
        and canonical_hash(committed["evidence"]) == canonical_hash(value["evidence"]),
        "Partial-boundary draft is not the committed prefix for this deadline",
    )
    require(
        not any(name.startswith(("numpy", "scipy", "dualstar.baselines", "f16_bound_search_n5_producer"))
                for name in sys.modules),
        "Partial verifier unexpectedly imported a numerical proposer",
    )
    return replay_n5(trial, value), value["evidence"]["events"]


def verify_draft(name, output, started_ns, deadline_ns):
    trial = load_partial_trials()[name]
    summary, _ = replay_committed_draft(trial, output, deadline_ns)
    require(summary["confirmed_match"] is False, "Unapproved partial confirmation")
    replay_done_ns = monotonic_ns()
    require(started_ns <= replay_done_ns < deadline_ns, "Partial verifier exceeded the shared deadline")
    receipt = output / "case_receipt.json"
    require(not receipt.exists(), "Partial receipt path already exists")
    write_json(receipt, {
        "case": name,
        "status": "verified_artificial_partial_prefix",
        "contract_sha256": canonical_hash(trial.contract()),
        "search_sha256": sha256_file(output / "draft/search.json"),
        "checkpoint_sha256": sha256_file(output / "draft/checkpoint.json"),
        "started_ns": started_ns,
        "replay_done_ns": replay_done_ns,
        "deadline_ns": deadline_ns,
        "summary_sha256": canonical_hash(summary),
        "interval": summary["interval"],
        "identity": summary["identity"],
        "confirmed_match": False,
    })
    for path, flags in ((receipt, os.O_RDONLY), (output, os.O_RDONLY | os.O_DIRECTORY)):
        fd = os.open(path, flags)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    require(monotonic_ns() < deadline_ns, "Partial receipt missed the shared deadline")


def execute(name, output, started_ns, deadline_ns):
    from f16_bound_search_n5_producer_20261122 import run_n5_search

    trial = load_partial_trials()[name]
    result = run_n5_search(
        output / "draft", trial,
        deadline_ns=deadline_ns,
        work_until_ns=deadline_ns - RESERVE_SECONDS * NANO,
    )
    command = [sys.executable, "-B", __file__, "verify", name, str(output),
               str(started_ns), str(deadline_ns)]
    remaining = (deadline_ns - monotonic_ns()) / NANO
    require(remaining > 0, "No time remains for the standalone partial verifier")
    subprocess.run(command, check=True, timeout=remaining)
    require(monotonic_ns() < deadline_ns, "Partial case exceeded the shared deadline")
    print(f"{name}: {result['events']} events; {result['stop']}; independent replay passed", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("execute", "verify"))
    parser.add_argument("case")
    parser.add_argument("output", type=Path)
    parser.add_argument("started_ns", type=int)
    parser.add_argument("deadline_ns", type=int)
    args = parser.parse_args()
    if (args.deadline_ns - args.started_ns != WALL_SECONDS * NANO
            or not args.started_ns <= monotonic_ns() < args.deadline_ns):
        raise TimeoutError("Invalid or elapsed partial-boundary case budget")
    (execute if args.phase == "execute" else verify_draft)(
        args.case, args.output, args.started_ns, args.deadline_ns,
    )


if __name__ == "__main__":
    main()
