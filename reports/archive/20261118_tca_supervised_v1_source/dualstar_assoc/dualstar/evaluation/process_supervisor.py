"""Run one disposable POSIX process tree with sampled resource monitoring.

This module does not import a solver or resume previous runs. RSS is sampled,
not a kernel-enforced memory ceiling. The caller must validate worker artifacts
and write its own final elapsed-time receipt after consuming this function's
return value. Module imports and caller preparation precede this function's
clock; metadata publication cannot include its own completed publication time.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time
from typing import Any
import uuid

import psutil


_THREAD_ENVIRONMENT = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}
_STOPPED_STATUSES = {psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD}
_MIB = 1024 * 1024
_DESCENDANT_CLEANUP_WAIT_S = 1.0


def _positive_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite positive number")
    try:
        number = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite positive number") from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return number


def _path(value: Any, name: str) -> Path:
    if not isinstance(value, (str, os.PathLike)):
        raise TypeError(f"{name} must be a filesystem path")
    raw = os.fspath(value)
    if not isinstance(raw, str) or not raw or "\0" in raw:
        raise ValueError(f"{name} must be a nonempty text path without NULs")
    return Path(raw).absolute()


def _open_output(path: Path) -> int:
    if path.is_symlink():
        raise ValueError("output must not be a symlink")
    path.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        if os.listdir(descriptor):
            raise ValueError("output must be a new or empty directory; resume is not supported")
    except BaseException:
        os.close(descriptor)
        raise
    return descriptor


def _new_file(directory_fd: int, name: str) -> int:
    return os.open(
        name,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
        0o600,
        dir_fd=directory_fd,
    )


def _publish_terminal(directory_fd: int, result: dict[str, Any]) -> None:
    """Atomically create terminal.json without following or replacing a target."""
    temporary = f".terminal-{uuid.uuid4().hex}.tmp"
    descriptor = _new_file(directory_fd, temporary)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(result, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(
            temporary,
            "terminal.json",
            src_dir_fd=directory_fd,
            dst_dir_fd=directory_fd,
            follow_symlinks=False,
        )
    finally:
        try:
            os.unlink(temporary, dir_fd=directory_fd)
        except FileNotFoundError:
            pass
    os.fsync(directory_fd)


def _cgroup_availability() -> dict[str, Any]:
    """Read availability only; writability is not proof of delegated control."""
    mount = Path("/sys/fs/cgroup")
    controllers = mount / "cgroup.controllers"
    result: dict[str, Any] = {
        "v2_detected": controllers.is_file(),
        "mountpoint": str(mount),
        "root_writable": os.access(mount, os.W_OK),
        "delegation_checked": False,
        "used": False,
        "policy": "read_only_probe_no_controller_mutation",
    }
    try:
        result["available_controllers"] = controllers.read_text().split() if controllers.is_file() else []
        result["process_cgroup"] = Path("/proc/self/cgroup").read_text().strip()
    except OSError as exc:
        result["probe_error"] = f"{type(exc).__name__}: {exc}"
    return result


class _Monitor:
    def __init__(self):
        self.supervisor = psutil.Process()
        self.worker: psutil.Process | None = None
        self.known: dict[int, psutil.Process] = {}
        self.sample_count = 0
        self.peak_rss = 0
        self.peak_supervisor_rss = 0
        self.peak_worker_tree_rss = 0
        self.last_sample_at: float | None = None
        self.max_sample_gap_s = 0.0
        self.max_sample_duration_s = 0.0
        self.access_errors: set[str] = set()

    def attach(self, pid: int) -> None:
        self.worker = psutil.Process(pid)
        self.known[pid] = self.worker

    def _remember(self, process: psutil.Process) -> None:
        if process.pid == self.supervisor.pid:
            return
        try:
            previous = self.known.get(process.pid)
            if previous is None or previous.create_time() != process.create_time():
                self.known[process.pid] = process
        except psutil.NoSuchProcess:
            pass

    def discover(self) -> None:
        if self.worker is None:
            return
        for process in list(self.known.values()):
            try:
                if not process.is_running():
                    continue
                if process.pid != self.worker.pid and process.ppid() in self.known:
                    continue
                for child in process.children(recursive=True):
                    self._remember(child)
            except psutil.NoSuchProcess:
                pass
            except psutil.AccessDenied:
                self.access_errors.add(f"children:{process.pid}")
        # The direct child remains unreaped during discovery, reserving the
        # session ID even after exit. Include orphans and separate groups.
        for pid in psutil.pids():
            try:
                if os.getsid(pid) == self.worker.pid:
                    self._remember(psutil.Process(pid))
            except (ProcessLookupError, psutil.NoSuchProcess):
                pass
            except (PermissionError, psutil.AccessDenied):
                self.access_errors.add(f"process_session:{pid}")

    def sample(self) -> int:
        sample_started = time.monotonic()
        self.discover()
        supervisor_rss = self.supervisor.memory_info().rss
        worker_rss = 0
        for process in list(self.known.values()):
            try:
                if process.is_running():
                    worker_rss += process.memory_info().rss
            except psutil.NoSuchProcess:
                pass
            except psutil.AccessDenied:
                self.access_errors.add(f"rss:{process.pid}")
        sampled_at = time.monotonic()
        if self.last_sample_at is not None:
            self.max_sample_gap_s = max(self.max_sample_gap_s, sampled_at - self.last_sample_at)
        self.last_sample_at = sampled_at
        self.max_sample_duration_s = max(self.max_sample_duration_s, sampled_at - sample_started)
        self.sample_count += 1
        combined = supervisor_rss + worker_rss
        self.peak_rss = max(self.peak_rss, combined)
        self.peak_supervisor_rss = max(self.peak_supervisor_rss, supervisor_rss)
        self.peak_worker_tree_rss = max(self.peak_worker_tree_rss, worker_rss)
        return combined

    def worker_exited(self) -> bool:
        assert self.worker is not None
        try:
            return not self.worker.is_running() or self.worker.status() in _STOPPED_STATUSES
        except psutil.NoSuchProcess:
            return True


def _alive(process: psutil.Process) -> bool:
    try:
        return process.is_running() and process.status() not in _STOPPED_STATUSES
    except psutil.NoSuchProcess:
        return False


def _cleanup(child: subprocess.Popen | None, monitor: _Monitor) -> dict[str, Any]:
    result: dict[str, Any] = {
        "worker_reaped": child is None,
        "returncode": None,
        "remaining_live_pids": [],
        "unreaped_descendant_zombie_pids": [],
        "errors": [],
    }
    if child is None:
        result["complete"] = True
        return result
    try:
        monitor.discover()
    except Exception as exc:
        result["errors"].append(f"discovery: {type(exc).__name__}: {exc}")
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except OSError as exc:
        result["errors"].append(f"killpg: {type(exc).__name__}: {exc}")
    for process in list(monitor.known.values()):
        try:
            process.kill()
        except psutil.NoSuchProcess:
            pass
        except psutil.Error as exc:
            result["errors"].append(f"kill:{process.pid}: {type(exc).__name__}: {exc}")
    # SIGKILL has no cooperative grace period. Reaping is deliberately outside
    # the execution deadline; an uninterruptible kernel wait can delay it.
    monitor.worker = None
    result["returncode"] = child.wait()
    result["worker_reaped"] = True
    until = time.monotonic() + _DESCENDANT_CLEANUP_WAIT_S
    while True:
        remaining = []
        for process in list(monitor.known.values()):
            if process.pid == child.pid:
                continue
            try:
                if _alive(process):
                    remaining.append(process)
            except psutil.AccessDenied:
                result["errors"].append(f"status:{process.pid}: AccessDenied")
                remaining.append(process)
        if not remaining or time.monotonic() >= until:
            break
        for process in remaining:
            try:
                process.kill()
            except psutil.NoSuchProcess:
                pass
            except psutil.Error as exc:
                result["errors"].append(f"kill:{process.pid}: {type(exc).__name__}: {exc}")
        time.sleep(0.01)
    result["remaining_live_pids"] = sorted(process.pid for process in remaining)
    for process in list(monitor.known.values()):
        if process.pid == child.pid:
            continue
        try:
            if process.is_running() and process.status() == psutil.STATUS_ZOMBIE:
                result["unreaped_descendant_zombie_pids"].append(process.pid)
        except psutil.NoSuchProcess:
            pass
        except psutil.AccessDenied:
            result["errors"].append(f"status:{process.pid}: AccessDenied")
    result["complete"] = not result["remaining_live_pids"] and not result["errors"]
    return result


def supervise(
    argv: Sequence[str],
    output: Path,
    *,
    wall_time_s: float,
    max_rss_mib: float = 2048,
    poll_interval_s: float = 0.02,
    cwd: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Execute argv without a shell and publish logs plus atomic terminal.json.

    The output directory must be new or empty and must not be a symlink. All
    four thread environment variables are forced to 1 in the worker only.
    Every exit, including a parent exception, kills the worker process group
    and all discovered descendants, then reaps the direct child and closes
    both disk logs before publishing. Parent exceptions are re-raised after
    cleanup and, when possible, publishing a worker_error terminal.

    ``observed_elapsed_s`` ends before terminal serialization/publication.
    ``elapsed_s`` and ``terminal_publication_elapsed_s`` exist only in the
    returned receipt. Check ``wall_limit_exceeded_after_terminal`` there
    before using the output. An outer caller owns the final end-to-end receipt.
    """
    started = time.monotonic()
    if os.name != "posix":
        raise NotImplementedError("process supervision requires POSIX process groups")
    if isinstance(argv, (str, bytes)) or not isinstance(argv, Sequence) or not argv:
        raise TypeError("argv must be a nonempty sequence of argument strings")
    arguments = list(argv)
    if not arguments[0] or any(not isinstance(value, str) or "\0" in value for value in arguments):
        raise ValueError("argv must contain strings without NULs and a nonempty executable")
    wall = _positive_finite(wall_time_s, "wall_time_s")
    rss_limit = _positive_finite(max_rss_mib, "max_rss_mib")
    interval = _positive_finite(poll_interval_s, "poll_interval_s")
    if interval > 0.05:
        raise ValueError("poll_interval_s must be at most 0.05 seconds")
    destination = _path(output, "output")
    working_directory = _path(cwd, "cwd") if cwd is not None else None
    monitor = _Monitor()
    directory_fd = _open_output(destination)
    child: subprocess.Popen | None = None
    reason: str | None = None
    error: dict[str, str] | None = None
    parent_exception: BaseException | None = None
    exit_observed_s: float | None = None
    cgroups: dict[str, Any] = {}
    cleanup: dict[str, Any] = {}
    cleanup_started = time.monotonic()
    try:
        with ExitStack() as streams:
            stdout = streams.enter_context(os.fdopen(_new_file(directory_fd, "stdout.log"), "wb"))
            stderr = streams.enter_context(os.fdopen(_new_file(directory_fd, "stderr.log"), "wb"))
            try:
                cgroups = _cgroup_availability()
                environment = dict(os.environ)
                environment.update(_THREAD_ENVIRONMENT)
                rss = monitor.sample()
                if time.monotonic() - started >= wall:
                    reason = "TIMEOUT"
                elif rss / _MIB > rss_limit:
                    reason = "MEMORY_LIMIT"
                else:
                    try:
                        child = subprocess.Popen(
                            arguments,
                            stdin=subprocess.DEVNULL,
                            stdout=stdout,
                            stderr=stderr,
                            cwd=working_directory,
                            env=environment,
                            shell=False,
                            start_new_session=True,
                            close_fds=True,
                        )
                    except OSError as exc:
                        reason = "worker_error"
                        error = {"type": type(exc).__name__, "message": str(exc)}
                    else:
                        monitor.attach(child.pid)
                        while True:
                            sample_started = time.monotonic()
                            if sample_started - started >= wall:
                                reason = "TIMEOUT"
                                break
                            rss = monitor.sample()
                            now = time.monotonic()
                            if now - started >= wall:
                                reason = "TIMEOUT"
                                break
                            if rss / _MIB > rss_limit:
                                reason = "MEMORY_LIMIT"
                                break
                            if monitor.worker_exited():
                                exit_observed_s = now - started
                                break
                            next_sample = sample_started + interval
                            time.sleep(max(0.0, min(next_sample, started + wall) - time.monotonic()))
            except BaseException as exc:
                parent_exception = exc
                reason = "worker_error"
                error = {"type": type(exc).__name__, "message": str(exc)}
            finally:
                cleanup_started = time.monotonic()
                cleanup = _cleanup(child, monitor)
        cleanup_elapsed = time.monotonic() - cleanup_started
        try:
            monitor.sample()
        except Exception as exc:
            if parent_exception is None:
                parent_exception = exc
                error = {"type": type(exc).__name__, "message": str(exc)}
            reason = "worker_error"
        observed_elapsed = time.monotonic() - started
        if reason is None:
            reason = "success" if cleanup["returncode"] == 0 and cleanup["complete"] else "worker_error"
        if reason not in {"TIMEOUT", "MEMORY_LIMIT"}:
            if observed_elapsed >= wall:
                reason = "TIMEOUT"
            elif monitor.peak_rss / _MIB > rss_limit:
                reason = "MEMORY_LIMIT"
        result: dict[str, Any] = {
            "schema_version": 1,
            "reason": reason,
            "returncode": cleanup["returncode"],
            "argv": arguments,
            "output": str(destination),
            "cwd": str(working_directory) if working_directory is not None else None,
            "worker_pid": child.pid if child is not None else None,
            "error": error,
            "limits": {"wall_time_s": wall, "max_rss_mib": rss_limit, "poll_interval_s": interval},
            "thread_environment": dict(_THREAD_ENVIRONMENT),
            "observed_elapsed_s": observed_elapsed,
            "worker_exit_observed_s": exit_observed_s,
            "cleanup_elapsed_s": cleanup_elapsed,
            "cleanup": cleanup,
            "sampled_peak_rss_bytes": monitor.peak_rss,
            "sampled_peak_rss_mib": monitor.peak_rss / _MIB,
            "monitoring": {
                "strategy": "psutil_sampled_supervisor_worker_and_discovered_descendant_rss",
                "kernel_memory_limit_enforced": False,
                "supervisor_included": True,
                "unrelated_supervisor_children_included": False,
                "sample_count": monitor.sample_count,
                "max_sample_gap_s": monitor.max_sample_gap_s,
                "max_sample_duration_s": monitor.max_sample_duration_s,
                "sampled_peak_supervisor_rss_bytes": monitor.peak_supervisor_rss,
                "sampled_peak_worker_tree_rss_bytes": monitor.peak_worker_tree_rss,
                "discovered_worker_pids": sorted(monitor.known),
                "access_errors": sorted(monitor.access_errors),
                "limitations": [
                    "RSS samples can miss spikes and processes born and exited between discovery passes.",
                    "Per-process RSS sums count shared pages repeatedly and exclude swap and kernel memory.",
                    "Discovery and RSS reads are not atomic; an unseen descendant can escape its session.",
                    "Polling sleeps are at most 50ms; setup, sampling and OS scheduling can extend actual gaps.",
                    "SIGKILL cleanup and direct-child reaping may extend beyond the execution deadline.",
                    "Non-child zombies must be reaped by their parent or the system reaper.",
                ],
            },
            "cgroups": cgroups,
            "timing": {
                "start": "supervise_entry_before_validation_and_output_setup",
                "includes_execution_cleanup_and_stdout_stderr_closure": True,
                "terminal_publication_included_in_observed_elapsed": False,
                "module_imports_and_caller_setup_included": False,
                "final_elapsed_receipt_owner": "outer_caller",
            },
            "worker_output_eligible_for_validation": reason == "success" and not monitor.access_errors,
            "worker_output_trusted": False,
            "interval_certified": False,
            "coverage_closed": False,
            "confirmed_match": False,
            "pruning": False,
        }
        publication_started = time.monotonic()
        _publish_terminal(directory_fd, result)
        publication_finished = time.monotonic()
    finally:
        os.close(directory_fd)
    result["terminal_publication_elapsed_s"] = publication_finished - publication_started
    result["elapsed_s"] = time.monotonic() - started
    result["wall_limit_exceeded_after_terminal"] = result["elapsed_s"] >= wall
    if result["wall_limit_exceeded_after_terminal"]:
        result["worker_output_eligible_for_validation"] = False
    if parent_exception is not None:
        raise parent_exception
    return result
