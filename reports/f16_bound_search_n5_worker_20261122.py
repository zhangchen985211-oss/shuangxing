"""Worker and separate exact verifier for one isolated N5 artificial case."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic_ns

from dualstar.evaluation.f16_coverage_replay import read_record
from dualstar.utils import canonical_hash, sha256_file, write_json
from f16_bound_search_n5_contract_20261122 import load_n5_trials
from f16_bound_search_n5_replay_20261122 import replay_n5


NANO = 10**9
RESERVE_SECONDS = 10
WALL_SECONDS = 60


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_draft(name, output, started_ns, deadline_ns):
    trial = load_n5_trials()[name]
    draft = output / "draft/search.json"
    checkpoint = output / "draft/checkpoint.json"
    value = read_record(draft)
    committed = read_record(checkpoint)
    require(committed["session"]["deadline_ns"] == deadline_ns
            and committed["session"]["work_until_ns"] == deadline_ns - RESERVE_SECONDS * NANO
            and committed["session"]["contract"] == trial.contract()
            and canonical_hash(committed["evidence"]) == canonical_hash(value["evidence"]),
            "N5 draft is not the committed prefix for this deadline")
    summary = replay_n5(trial, value)
    require(not summary["confirmed_match"], "Unapproved N5 confirmation")
    require(not any(k in sys.modules for k in ("numpy", "scipy", "f16_bound_search_n5_producer_20261122")),
            "N5 verifier unexpectedly imported a numerical proposer")
    replay_done_ns = monotonic_ns()
    require(started_ns <= replay_done_ns < deadline_ns, "N5 verifier exceeded the shared deadline")
    receipt = output / "case_receipt.json"
    require(not receipt.exists(), "N5 receipt path already exists")
    write_json(receipt, {
        "case": name, "status": "verified_artificial_prefix",
        "contract_sha256": canonical_hash(trial.contract()),
        "search_sha256": sha256_file(draft), "checkpoint_sha256": sha256_file(checkpoint),
        "started_ns": started_ns, "replay_done_ns": replay_done_ns, "deadline_ns": deadline_ns,
        "summary_sha256": canonical_hash(summary), "interval": summary["interval"],
        "identity": summary["identity"], "confirmed_match": False,
    })
    # Include durability checks in this same process and deadline.
    for path, flags in ((receipt, os.O_RDONLY), (output, os.O_RDONLY | os.O_DIRECTORY)):
        fd = os.open(path, flags)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    require(monotonic_ns() < deadline_ns, "N5 receipt missed the shared deadline")


def execute(name, output, started_ns, deadline_ns):
    from f16_bound_search_n5_producer_20261122 import run_n5_search

    trial = load_n5_trials()[name]
    result = run_n5_search(output / "draft", trial, deadline_ns=deadline_ns,
                           work_until_ns=deadline_ns - RESERVE_SECONDS * NANO)
    command = [sys.executable, "-B", __file__, "verify", name, str(output), str(started_ns), str(deadline_ns)]
    remaining = (deadline_ns - monotonic_ns()) / NANO
    if remaining <= 0:
        raise TimeoutError("No time remains for the standalone N5 verifier")
    subprocess.run(command, check=True, timeout=remaining)
    require(monotonic_ns() < deadline_ns, "N5 case exceeded the shared deadline")
    print(f"{name}: {result['events']} events; {result['stop']}; independent replay passed", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("execute", "verify"))
    parser.add_argument("case")
    parser.add_argument("output", type=Path)
    parser.add_argument("started_ns", type=int)
    parser.add_argument("deadline_ns", type=int)
    args = parser.parse_args()
    if args.deadline_ns - args.started_ns != WALL_SECONDS * NANO or not args.started_ns <= monotonic_ns() < args.deadline_ns:
        raise TimeoutError("Invalid or elapsed N5 case budget")
    fn = execute if args.phase == "execute" else verify_draft
    fn(args.case, args.output, args.started_ns, args.deadline_ns)


if __name__ == "__main__":
    main()
