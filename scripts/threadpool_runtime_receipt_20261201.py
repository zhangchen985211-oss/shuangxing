"""Fail-closed runtime thread-pool inventory for the versioned smoke worker."""

import ctypes
import os
from pathlib import Path


BLAS_PREFIXES = ("libopenblas", "libscipy_openblas", "libblas")
OMP_PREFIXES = ("libgomp", "libomp", "libiomp")
UNSUPPORTED_PREFIXES = ("libmkl_rt", "libblis", "libflexiblas", "libtbb")
BLAS_GETTERS = tuple(
    f"{prefix}openblas_get_num_threads{suffix}"
    for prefix in ("", "scipy_") for suffix in ("", "64_", "_64")
)


def _library_family(path: str) -> str | None:
    name = Path(path).name
    if name.startswith(BLAS_PREFIXES):
        return "blas"
    if name.startswith(OMP_PREFIXES):
        return "openmp"
    if name.startswith(UNSUPPORTED_PREFIXES):
        return "unsupported"
    return None


def mapped_cpu_libraries(maps_text: str | None = None) -> list[dict]:
    """Independently inspect loaded BLAS/OpenMP libraries and their limit getters."""
    if maps_text is None:
        maps_text = Path("/proc/self/maps").read_text(encoding="utf-8")
    paths = set()
    for line in maps_text.splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) != 6 or not fields[5].startswith("/"):
            continue
        path = fields[5].removesuffix(" (deleted)")
        if _library_family(path) is not None:
            paths.add(os.path.realpath(path))

    rows = []
    for path in sorted(paths):
        row = {"path": path, "family": _library_family(path), "getters": {}}
        rows.append(row)
        if row["family"] == "unsupported":
            row["unverified"] = "unsupported CPU runtime"
            continue
        try:
            library = ctypes.CDLL(path, mode=os.RTLD_NOLOAD)
            names = BLAS_GETTERS if row["family"] == "blas" else ("omp_get_max_threads",)
            for name in names:
                getter = getattr(library, name, None)
                if getter is not None:
                    getter.argtypes = []
                    getter.restype = ctypes.c_int
                    row["getters"][name] = int(getter())
        except (OSError, AttributeError) as exc:
            row["unverified"] = f"direct library query failed: {type(exc).__name__}"
            continue
        if not row["getters"]:
            row["unverified"] = "no recognized thread-count getter"
    return rows


def validate_threadpool_snapshot(
    direct_libraries: list[dict],
    scanner_rows: list[dict],
    *,
    opencv_threads: int,
) -> dict:
    """Compare independent mapped-library counts to threadpoolctl/OpenCV."""
    issues = []
    direct_by_path = {}
    for row in direct_libraries:
        path = row.get("path")
        if not isinstance(path, str) or not path:
            issues.append("direct inventory contains an invalid path")
            continue
        if path in direct_by_path:
            issues.append(f"duplicate direct library path: {path}")
        direct_by_path[path] = row

    scanner_by_path = {}
    for row in scanner_rows:
        path, threads = row.get("filepath"), row.get("num_threads")
        if not isinstance(path, str) or not path or isinstance(threads, bool) or not isinstance(threads, int):
            issues.append("threadpoolctl scanner contains an invalid row")
            continue
        path = os.path.realpath(path)
        if path in scanner_by_path:
            issues.append(f"duplicate threadpoolctl path: {path}")
        scanner_by_path[path] = threads

    if not direct_by_path:
        issues.append("no independently recognized loaded CPU libraries")
    for path, row in direct_by_path.items():
        if row.get("unverified"):
            issues.append(f"unverified mapped library: {path}: {row['unverified']}")
        getters = row.get("getters")
        if not isinstance(getters, dict) or not getters:
            issues.append(f"no direct thread-count getter: {path}")
            continue
        values = list(getters.values())
        if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
            issues.append(f"invalid direct thread count: {path}")
        if any(value != 1 for value in values):
            issues.append(f"direct thread limit is not one: {path}")
        if path not in scanner_by_path:
            issues.append(f"mapped library missing from threadpoolctl: {path}")
        elif any(value != scanner_by_path[path] for value in values):
            issues.append(f"direct/scanner thread count mismatch: {path}")
    for path in sorted(scanner_by_path.keys() - direct_by_path.keys()):
        issues.append(f"threadpoolctl library missing from independent inventory: {path}")
        if scanner_by_path[path] != 1:
            issues.append(f"scanner thread limit is not one: {path}")
    if isinstance(opencv_threads, bool) or not isinstance(opencv_threads, int) or opencv_threads != 1:
        issues.append("OpenCV thread limit is not one")

    return {
        "kind": "runtime_threadpool_receipt_v1",
        "decision": "PASS_RUNTIME_THREADPOOL_CROSSCHECK" if not issues else "FAIL_RUNTIME_THREADPOOL_CROSSCHECK",
        "opencv_threads": opencv_threads,
        "direct_libraries": [direct_by_path[path] for path in sorted(direct_by_path)],
        "scanner_libraries": [
            {"path": path, "num_threads": scanner_by_path[path]} for path in sorted(scanner_by_path)
        ],
        "issues": issues,
    }
