"""Isolated producer and independent replay for the rotation upper split check."""
import argparse
import os
import subprocess
import sys
from pathlib import Path
from time import monotonic_ns

from dualstar.evaluation.f16_coverage_replay import read_record
from dualstar.utils import canonical_hash, sha256_file, write_json
from f16_bound_search_n5_replay_20261122 import replay_n5
from f16_rotation_upper_split_contract_20261122 import contract, load_rotation_trial


NANO = 10**9
RESERVE_SECONDS = 10
WALL_SECONDS = 60


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_summary(summary):
    expected = contract()["expected"]
    require(summary["interval"] == expected["interval"], "Unexpected N5 rotation split interval")
    require(summary["identity"] == expected["identity"], "Unexpected N5 rotation split identity")
    require(summary["competition"]["upper"] == expected["competition_upper"],
            "Rotation split must not be reported as competition closure")
    require(sorted({row["upper"] for row in summary["frontier"].values()}) == expected["rotation_upper_levels"],
            "Rotation cells did not produce the registered 4/5 upper split")
    require(summary["counts"] == expected["counts"], "Rotation split event counts changed")
    require(summary["product_frontier_count"] == expected["product_frontier_count"]
            and summary["unprobed_product_leaves"] == expected["unprobed_product_leaves"]
            and summary["local_verified_exclusions"] == expected["local_verified_exclusions"],
            "Rotation split frontier accounting changed")
    require(summary["logical_stop"] == expected["logical_stop"], "Rotation split stop reason changed")
    return summary


def verify_draft(output, started_ns, deadline_ns):
    trial = load_rotation_trial()
    draft = output / "draft/search.json"
    checkpoint = output / "draft/checkpoint.json"
    value = read_record(draft)
    committed = read_record(checkpoint)
    require(committed["session"]["deadline_ns"] == deadline_ns
            and committed["session"]["work_until_ns"] == deadline_ns - RESERVE_SECONDS * NANO
            and canonical_hash(committed["evidence"]["contract"]) == canonical_hash(trial.contract())
            and canonical_hash(committed["evidence"]) == canonical_hash(value["evidence"]),
            "Rotation split draft is not the committed prefix for this deadline")
    summary = check_summary(replay_n5(trial, value))
    require(not summary["confirmed_match"], "Unapproved rotation split confirmation")
    require(not any(k in sys.modules for k in ("numpy", "scipy", "f16_bound_search_n5_producer_20261122")),
            "Rotation split verifier unexpectedly imported a numerical proposer")
    replay_done_ns = monotonic_ns()
    require(started_ns <= replay_done_ns < deadline_ns, "Rotation split verifier exceeded its deadline")
    receipt = output / "case_receipt.json"
    require(not receipt.exists(), "Rotation split receipt path already exists")
    write_json(receipt, {
        "case": "rotation_upper_split",
        "status": "verified_artificial_prefix",
        "contract_sha256": canonical_hash(contract(trial)),
        "search_sha256": sha256_file(draft),
        "checkpoint_sha256": sha256_file(checkpoint),
        "started_ns": started_ns,
        "replay_done_ns": replay_done_ns,
        "deadline_ns": deadline_ns,
        "summary_sha256": canonical_hash(summary),
        "interval": summary["interval"],
        "identity": summary["identity"],
        "competition_upper": summary["competition"]["upper"],
        "rotation_upper_levels": sorted({row["upper"] for row in summary["frontier"].values()}),
        "confirmed_match": False,
    })
    for path, flags in ((receipt, os.O_RDONLY), (output, os.O_RDONLY | os.O_DIRECTORY)):
        fd = os.open(path, flags)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    require(monotonic_ns() < deadline_ns, "Rotation split receipt missed the deadline")


def execute(output, started_ns, deadline_ns):
    from f16_bound_search_n5_producer_20261122 import run_n5_search

    trial = load_rotation_trial()
    result = run_n5_search(output / "draft", trial, deadline_ns=deadline_ns,
                           work_until_ns=deadline_ns - RESERVE_SECONDS * NANO)
    command = [sys.executable, "-B", __file__, "verify", str(output), str(started_ns), str(deadline_ns)]
    remaining = (deadline_ns - monotonic_ns()) / NANO
    require(remaining > 0, "No time remains for the standalone rotation split verifier")
    subprocess.run(command, check=True, timeout=remaining)
    require(monotonic_ns() < deadline_ns, "Rotation split case exceeded the shared deadline")
    summary = check_summary(result["summary"])
    print(f"rotation_upper_split: {summary['interval']} {summary['identity']}; "
          f"uppers={sorted({row['upper'] for row in summary['frontier'].values()})}; "
          f"{result['events']} events; independent replay passed", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("execute", "verify"))
    parser.add_argument("output", type=Path)
    parser.add_argument("started_ns", type=int)
    parser.add_argument("deadline_ns", type=int)
    args = parser.parse_args()
    if (args.deadline_ns - args.started_ns != WALL_SECONDS * NANO
            or not args.started_ns <= monotonic_ns() < args.deadline_ns):
        raise TimeoutError("Invalid or elapsed rotation split case budget")
    if args.phase == "execute":
        execute(args.output, args.started_ns, args.deadline_ns)
    else:
        verify_draft(args.output, args.started_ns, args.deadline_ns)


if __name__ == "__main__":
    main()
