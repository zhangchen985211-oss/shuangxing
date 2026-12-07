"""Placeholder-only checks for fail-closed thread-pool receipt validation."""

import pytest

from threadpool_runtime_receipt_20261201 import validate_threadpool_snapshot


def _example(direct_threads=1, scanner_threads=1):
    direct = [{
        "path": "/runtime/lib/libopenblas.so",
        "family": "blas",
        "getters": {"openblas_get_num_threads": direct_threads},
    }]
    scanner = [{"filepath": "/runtime/lib/libopenblas.so", "num_threads": scanner_threads}]
    return direct, scanner


def test_matching_independent_and_scanner_limits_pass():
    direct, scanner = _example()
    receipt = validate_threadpool_snapshot(direct, scanner, opencv_threads=1)
    assert receipt["decision"] == "PASS_RUNTIME_THREADPOOL_CROSSCHECK"
    assert receipt["issues"] == []


@pytest.mark.parametrize(
    "direct_threads,scanner_threads,opencv_threads,expected_issue",
    [
        (2, 2, 1, "direct thread limit is not one"),
        (1, 2, 1, "direct/scanner thread count mismatch"),
        (1, 1, 2, "OpenCV thread limit is not one"),
    ],
)
def test_non_single_or_mismatched_limit_fails(direct_threads, scanner_threads, opencv_threads, expected_issue):
    direct, scanner = _example(direct_threads, scanner_threads)
    receipt = validate_threadpool_snapshot(direct, scanner, opencv_threads=opencv_threads)
    assert receipt["decision"] == "FAIL_RUNTIME_THREADPOOL_CROSSCHECK"
    assert any(expected_issue in issue for issue in receipt["issues"])


def test_unverified_or_unmatched_libraries_fail_closed():
    direct, scanner = _example()
    direct[0]["unverified"] = "unsupported CPU runtime"
    receipt = validate_threadpool_snapshot(direct, scanner, opencv_threads=1)
    assert receipt["decision"].startswith("FAIL_")
    assert any("unverified mapped library" in issue for issue in receipt["issues"])

    direct, scanner = _example()
    scanner.append({"filepath": "/runtime/lib/libhiddenblas.so", "num_threads": 1})
    receipt = validate_threadpool_snapshot(direct, scanner, opencv_threads=1)
    assert any("missing from independent inventory" in issue for issue in receipt["issues"])


def test_empty_or_malformed_inventory_fails_closed():
    receipt = validate_threadpool_snapshot([], [], opencv_threads=1)
    assert receipt["decision"].startswith("FAIL_")
    assert "no independently recognized loaded CPU libraries" in receipt["issues"]

    direct, scanner = _example()
    scanner[0]["num_threads"] = True
    receipt = validate_threadpool_snapshot(direct, scanner, opencv_threads=1)
    assert "threadpoolctl scanner contains an invalid row" in receipt["issues"]

