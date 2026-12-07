from __future__ import annotations

import json
import os
import signal
import sys
import time

import psutil
import pytest

from dualstar.evaluation import process_supervisor as supervisor


pytestmark = pytest.mark.skipif(os.name != "posix", reason="requires POSIX process groups")


def _python(source, *args):
    return [sys.executable, "-c", source, *args]


def _terminal(output):
    terminal = json.loads((output / "terminal.json").read_text())
    assert terminal["worker_output_trusted"] is False
    for key in ("interval_certified", "coverage_closed", "confirmed_match", "pruning"):
        assert terminal[key] is False
    return terminal


def _assert_reaped(receipt):
    assert receipt["cleanup"]["worker_reaped"] is True
    assert receipt["cleanup"]["complete"] is True
    with pytest.raises(ChildProcessError):
        os.waitpid(receipt["worker_pid"], os.WNOHANG)


def _assert_not_running(pid):
    try:
        assert psutil.Process(pid).status() in (psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD)
    except psutil.NoSuchProcess:
        pass


def test_success_preserves_literal_argv_and_closes_large_logs(tmp_path, monkeypatch):
    output = tmp_path / "run"
    output.mkdir()
    thread_vars = ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]
    for key in thread_vars:
        monkeypatch.setenv(key, "7")
    literal = "$(touch attempted-shell) ; & |"
    argvs = _python(
        "import json, os, sys\n"
        "print(json.dumps([os.getcwd(), sys.argv[1:3], [os.environ[k] for k in sys.argv[3:]], "
        "os.getpid(), os.getsid(0)]), flush=True)\n"
        "sys.stdout.buffer.write(b'x' * 300000)\n"
        "sys.stderr.buffer.write(b'y' * 300000)\n",
        literal, "", *thread_vars,
    )
    receipt = supervisor.supervise(argvs, output, wall_time_s=5, cwd=tmp_path)
    terminal = _terminal(output)
    first, rest = (output / "stdout.log").read_bytes().split(b"\n", 1)
    assert json.loads(first) == [str(tmp_path), [literal, ""], ["1"] * 4, receipt["worker_pid"], receipt["worker_pid"]]
    assert rest == b"x" * 300000
    assert (output / "stderr.log").read_bytes() == b"y" * 300000
    assert {path.name for path in output.iterdir()} == {"stdout.log", "stderr.log", "terminal.json"}
    assert {os.environ[key] for key in thread_vars} == {"7"}
    assert terminal["reason"] == receipt["reason"] == "success"
    assert terminal["returncode"] == 0
    assert receipt["worker_output_eligible_for_validation"] is True
    assert 0 <= terminal["cleanup_elapsed_s"] < terminal["observed_elapsed_s"] <= receipt["elapsed_s"]
    assert 0 < terminal["worker_exit_observed_s"] < receipt["elapsed_s"]
    assert receipt["terminal_publication_elapsed_s"] > 0
    assert "elapsed_s" not in terminal
    assert "terminal_publication_elapsed_s" not in terminal
    assert terminal["monitoring"]["sample_count"] >= 2
    assert terminal["monitoring"]["kernel_memory_limit_enforced"] is False
    assert terminal["cgroups"]["used"] is False
    assert receipt["sampled_peak_rss_bytes"] >= terminal["monitoring"]["sampled_peak_supervisor_rss_bytes"] > 0
    _assert_reaped(receipt)


def test_nonzero_exit_sampled_as_worker_error(tmp_path):
    output = tmp_path / "failed"
    receipt = supervisor.supervise(_python("print('partial', flush=True); raise SystemExit(13)"), output, wall_time_s=5)
    terminal = _terminal(output)
    assert terminal["reason"] == receipt["reason"] == "worker_error"
    assert terminal["returncode"] == 13
    assert (output / "stdout.log").read_text() == "partial\n"
    assert terminal["worker_output_eligible_for_validation"] is False
    _assert_reaped(receipt)


def test_failed_exec_still_publishes_terminal(tmp_path):
    output = tmp_path / "missing-worker"
    receipt = supervisor.supervise([str(tmp_path / "not-a-program")], output, wall_time_s=5)
    assert receipt["reason"] == "worker_error"
    assert receipt["returncode"] is None
    assert _terminal(output)["error"]["type"] == "FileNotFoundError"


def test_timeout_kills_worker_and_sigterm_ignoring_descendants(tmp_path):
    output = tmp_path / "timeout"
    child_code = (
        "import os, signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "print(os.getpid(), flush=True); time.sleep(30)"
    )
    worker_code = (
        "import signal, subprocess, sys, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "subprocess.Popen([sys.executable, '-c', sys.argv[1]]); "
        "subprocess.Popen([sys.executable, '-c', sys.argv[1]], process_group=0); time.sleep(30)"
    )
    receipt = supervisor.supervise(_python(worker_code, child_code), output, wall_time_s=0.6)
    terminal = _terminal(output)
    pids = [int(line) for line in (output / "stdout.log").read_text().splitlines()]
    assert len(pids) == 2
    assert set(pids).issubset(terminal["monitoring"]["discovered_worker_pids"])
    assert terminal["reason"] == "TIMEOUT"
    assert terminal["returncode"] == -signal.SIGKILL
    assert terminal["observed_elapsed_s"] >= 0.6
    assert receipt["elapsed_s"] < 3
    assert terminal["worker_output_eligible_for_validation"] is False
    _assert_reaped(receipt)
    for pid in pids:
        _assert_not_running(pid)


def test_memory_limit_includes_resident_supervisor_before_launch(tmp_path):
    output = tmp_path / "tiny"
    receipt = supervisor.supervise(_python("print('not launched')"), output, wall_time_s=5, max_rss_mib=1)
    terminal = _terminal(output)
    assert terminal["reason"] == "MEMORY_LIMIT"
    assert terminal["worker_pid"] is None
    assert terminal["returncode"] is None
    assert terminal["sampled_peak_rss_mib"] > 1
    assert terminal["worker_output_eligible_for_validation"] is False
    assert (output / "stdout.log").stat().st_size == 0
    assert receipt["cleanup"]["complete"] is True


def test_descendant_rss_can_trigger_combined_memory_limit(tmp_path):
    output = tmp_path / "oom"
    child_code = (
        "import os, time; chunk = bytearray(56 * 1024**2); "
        "chunk[::4096] = b'1' * (len(chunk)//4096); print(os.getpid(), flush=True); time.sleep(30)"
    )
    worker_code = (
        "import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', sys.argv[1]]); time.sleep(30)"
    )
    limit = psutil.Process().memory_info().rss / 1024**2 + 44
    receipt = supervisor.supervise(_python(worker_code, child_code), output, wall_time_s=5, max_rss_mib=limit)
    terminal = _terminal(output)
    assert terminal["reason"] == "MEMORY_LIMIT"
    assert terminal["returncode"] == -signal.SIGKILL
    assert terminal["sampled_peak_rss_mib"] > limit
    assert terminal["monitoring"]["sampled_peak_worker_tree_rss_bytes"] > 44 * 1024**2
    assert terminal["worker_output_eligible_for_validation"] is False
    pids = set(terminal["monitoring"]["discovered_worker_pids"]) - {terminal["worker_pid"]}
    assert len(pids) == 1
    _assert_reaped(receipt)
    for pid in pids:
        _assert_not_running(pid)


def test_cleanup_on_parent_exception(tmp_path, monkeypatch):
    output = tmp_path / "exception"
    original_sample = supervisor._Monitor.sample

    def interrupted_after_discovery(monitor):
        rss = original_sample(monitor)
        if len(monitor.known) >= 2 and monitor.worker is not None:
            raise KeyboardInterrupt("test interruption")
        return rss

    monkeypatch.setattr(supervisor._Monitor, "sample", interrupted_after_discovery)
    worker_code = (
        "import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
        "time.sleep(30)"
    )
    with pytest.raises(KeyboardInterrupt, match="test interruption"):
        supervisor.supervise(_python(worker_code), output, wall_time_s=5)
    terminal = _terminal(output)
    assert terminal["reason"] == "worker_error"
    assert terminal["returncode"] == -signal.SIGKILL
    assert terminal["error"]["type"] == "KeyboardInterrupt"
    _assert_reaped(terminal)
    for pid in terminal["monitoring"]["discovered_worker_pids"]:
        _assert_not_running(pid)


def test_post_publication_receipt_detects_late_terminal(tmp_path, monkeypatch):
    output = tmp_path / "late"
    publish = supervisor._publish_terminal

    def slow_publication(directory_fd, result):
        publish(directory_fd, result)
        time.sleep(0.5)

    monkeypatch.setattr(supervisor, "_publish_terminal", slow_publication)
    receipt = supervisor.supervise(_python("pass"), output, wall_time_s=0.4)
    terminal = _terminal(output)
    assert terminal["reason"] == "success"
    assert terminal["observed_elapsed_s"] < 0.4 <= receipt["elapsed_s"]
    assert receipt["wall_limit_exceeded_after_terminal"] is True
    assert receipt["worker_output_eligible_for_validation"] is False


@pytest.mark.parametrize("argv", ["echo x", [], [""], ["python", 3], ["nul\0"]])
def test_invalid_argv_rejected_before_creating_output(tmp_path, argv):
    output = tmp_path / "invalid"
    with pytest.raises((TypeError, ValueError), match="argv"):
        supervisor.supervise(argv, output, wall_time_s=5)
    assert not output.exists()


@pytest.mark.parametrize("limits", [
    {"wall_time_s": True},
    {"wall_time_s": float("nan")},
    {"wall_time_s": float("inf")},
    {"wall_time_s": 0},
    {"max_rss_mib": False},
    {"max_rss_mib": -1},
    {"poll_interval_s": 0.051},
])
def test_invalid_limits_rejected_before_creating_output(tmp_path, limits):
    output = tmp_path / "invalid"
    with pytest.raises((TypeError, ValueError), match=r"wall_time_s|max_rss_mib|poll_interval_s"):
        supervisor.supervise(_python("pass"), output, **({"wall_time_s": 5} | limits))
    assert not output.exists()


def test_nonempty_and_symlinked_output_are_never_overwritten(tmp_path):
    output = tmp_path / "out"
    output.mkdir()
    sentinel = tmp_path / "sentinel"
    sentinel.write_text("keep")
    (output / "stdout.log").symlink_to(sentinel)
    with pytest.raises(ValueError, match="new or empty"):
        supervisor.supervise(_python("pass"), output, wall_time_s=5)
    assert sentinel.read_text() == "keep"
    assert (output / "stdout.log").is_symlink()
    assert not (output / "terminal.json").exists()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        supervisor.supervise(_python("pass"), alias, wall_time_s=5)
    assert not list(elsewhere.iterdir())
