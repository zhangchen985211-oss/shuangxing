"""One cgroup-limited process for the registered artificial F16 audit."""

import argparse
import json
import mmap
import os
from pathlib import Path
import signal
from threading import Thread
from time import monotonic_ns, sleep


ROOT = Path(__file__).resolve().parents[1]


def _emit(event, **fields):
    print(json.dumps({"event": event, **fields}, allow_nan=False), flush=True)


def _limits(memory):
    group = Path("/proc/self/cgroup").read_text().strip().split("0::", 1)[1]
    folder = Path("/sys/fs/cgroup") / group.lstrip("/")
    limits = {key: int((folder / key).read_text()) for key in
              ("memory.max", "memory.swap.max", "pids.max", "pids.current", "memory.peak")}
    limits["pids_denied"] = int(dict(line.split() for line in (folder / "pids.events").read_text().splitlines())["max"])
    if (limits["memory.max"], limits["memory.swap.max"], limits["pids.max"], limits["pids.current"]) != (memory, 0, 1, 1):
        raise ValueError("F16 worker does not have the registered kernel limits")
    return {"cgroup": group, **limits}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=("search", "thread_probe", "memory_probe"))
    parser.add_argument("--deadline-ns", type=int, required=True)
    parser.add_argument("--memory-bytes", type=int, required=True)
    parser.add_argument("--session", type=Path)
    parser.add_argument("--head")
    parser.add_argument("--stop-stage", choices=("before_receipt", "after_receipt", "after_receipt_stall"))
    parser.add_argument("--stop-ordinal", type=int)
    args = parser.parse_args()
    remaining = args.deadline_ns - monotonic_ns()
    if remaining <= 0:
        raise TimeoutError("F16 worker budget elapsed before startup")
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.setitimer(signal.ITIMER_REAL, remaining / 1e9)
    _emit("limits", **_limits(args.memory_bytes))

    if args.scenario == "thread_probe":
        try:
            Thread(target=lambda: None).start()
        except RuntimeError:
            _emit("thread_denied", **_limits(args.memory_bytes))
            return
        raise ValueError("Kernel allowed a second F16 task")
    if args.scenario == "memory_probe":
        with mmap.mmap(-1, 2 * args.memory_bytes) as area:
            for offset in range(0, len(area), mmap.PAGESIZE):
                area[offset] = 1
        raise ValueError("Kernel allowed F16 probe above its resident-memory limit")

    from dualstar.evaluation.f16_coverage_replay import read_record
    from dualstar.f16_search_contract import load_cases
    from dualstar.verify.f16_search_checkpoint import search_with_checkpoints

    session = read_record(args.session)
    if (session["deadline_ns"] != args.deadline_ns or session["memory_bytes"] != args.memory_bytes
            or session["boot_id"] != Path("/proc/sys/kernel/random/boot_id").read_text().strip()):
        raise ValueError("F16 session budget or host clock changed")
    case = load_cases(read_record(ROOT / "configs/f16_artificial_search.json"))[session["case_contract"]["case"]]

    def interrupt(stage, ordinal):
        if ordinal != args.stop_ordinal or stage != args.stop_stage.removesuffix("_stall"):
            return
        _emit("interruption", ordinal=ordinal, stage=args.stop_stage, monotonic_ns=monotonic_ns())
        if args.stop_stage.endswith("_stall"):
            sleep(max(0, (args.deadline_ns - monotonic_ns()) / 1e9) + 5)
        else:
            os.kill(os.getpid(), signal.SIGKILL)

    result = search_with_checkpoints(args.session.parent / "journal", case, session,
                                     head=args.head, hook=interrupt if args.stop_stage else None)
    _emit("result", **result, **_limits(args.memory_bytes), finished_ns=monotonic_ns())


if __name__ == "__main__":
    main()
