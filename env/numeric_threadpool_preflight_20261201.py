#!/usr/bin/env python3
"""Linux CPU-library diagnostic: imports only numerical packages, not project code.

Runs in a new namespace with a read-only runtime. A verified wheel may be used
from sys.path in that child; it is never installed. The one-thread check fails
if a mapped CPU library is missing from the scanner or if stderr is nonempty.
"""

import argparse
import ctypes
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys


WHEEL_NAME = "threadpoolctl-3.6.0-py3-none-any.whl"
WHEEL_PATH = f"/{WHEEL_NAME}"
WHEEL_SHA256 = "43a0b8fd5a2928500110039e43a5eed8480b918967083ea48dc3ab9f13c4a7fb"
CHILD_SCRIPT = "/numeric_threadpool_preflight.py"
THREAD_ENV = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
BLAS_PREFIXES = ("libopenblas", "libscipy_openblas", "libblas")
OMP_PREFIXES = ("libgomp", "libomp", "libiomp")
OTHER_PREFIXES = ("libmkl_rt", "libblis", "libflexiblas", "libtbb")
BLAS_GETTERS = tuple(
    f"{prefix}openblas_get_num_threads{suffix}"
    for prefix in ("", "scipy_") for suffix in ("", "64_", "_64")
)


def mapped_limits():
    paths = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and fields[5].startswith("/"):
            path = Path(fields[5])
            if path.name.startswith(BLAS_PREFIXES + OMP_PREFIXES + OTHER_PREFIXES):
                paths.add(path.resolve())
    result = []
    for path in sorted(paths):
        row = {"path": str(path), "getters": {}}
        result.append(row)
        if path.name.startswith(OTHER_PREFIXES):
            row["unverified"] = "unsupported CPU runtime in this diagnostic"
            continue
        try:
            lib = ctypes.CDLL(str(path), mode=os.RTLD_NOLOAD)
            getters = BLAS_GETTERS if path.name.startswith(BLAS_PREFIXES) else ("omp_get_max_threads",)
            for name in getters:
                getter = getattr(lib, name, None)
                if getter is not None:
                    getter.argtypes = []
                    getter.restype = ctypes.c_int
                    row["getters"][name] = getter()
        except OSError as exc:
            row["unverified"] = str(exc)
        if not row["getters"] and "unverified" not in row:
            row["unverified"] = "no matching thread-count getter"
    return result


def inspect(profile):
    # The host launcher mounts exactly one file at WHEEL_PATH, if requested.
    if Path(WHEEL_PATH).is_file():
        if sha256(Path(WHEEL_PATH).read_bytes()).hexdigest() != WHEEL_SHA256:
            raise ValueError("unexpected threadpoolctl wheel digest")
        sys.path.insert(0, WHEEL_PATH)
    imports = ["numpy"] if profile == "numpy" else ["numpy", "scipy.linalg", "sklearn", "cv2"]
    versions = {}
    for name in imports:
        importlib.import_module(name)
        root = name.split(".", 1)[0]
        versions[root] = sys.modules[root].__version__
    cv2 = sys.modules.get("cv2")
    if cv2 is not None:
        cv2.setNumThreads(1)
    ctl = importlib.import_module("threadpoolctl")
    scanner = ctl.threadpool_info()
    for row in scanner:
        row["filepath"] = os.path.realpath(row["filepath"])
    return {
        "profile": profile, "python_version": sys.version.split()[0], "packages": versions,
        "scanner_version": ctl.__version__, "scanner_module": ctl.__file__,
        "thread_environment": {name: os.environ[name] for name in THREAD_ENV},
        "mapped_libraries": mapped_limits(), "scanner_report": scanner,
        "opencv_threads": cv2.getNumThreads() if cv2 is not None else None,
        "mounts": {cols[4]: cols[5].split(",") for line in Path("/proc/self/mountinfo").read_text().splitlines()
                   if (cols := line.split())[4] in ("/", "/runtime", CHILD_SCRIPT, WHEEL_PATH, "/tmp")},
    }


def assess(report, stderr, wheel):
    issues = ["scanner emitted stderr"] if stderr else []
    direct = {row["path"]: row for row in report["mapped_libraries"]}
    scanned = {row["filepath"]: row["num_threads"] for row in report["scanner_report"]}
    if not direct:
        issues.append("no independently recognized CPU libraries")
    if len(scanned) != len(report["scanner_report"]):
        issues.append("duplicate scanner paths")
    for path in sorted(scanned.keys() - direct.keys()):
        issues.append(f"scanner library missing from independent inventory: {path}")
    for path, row in direct.items():
        if "unverified" in row:
            issues.append(f"could not independently verify CPU library: {path}: {row['unverified']}")
        elif not row["getters"]:
            issues.append(f"no measured thread limit: {path}")
        if path not in scanned:
            issues.append(f"mapped library missing from scanner: {path}")
        for symbol, value in row["getters"].items():
            if scanned.get(path) != value:
                issues.append(f"scanner and direct getter differ: {path}: {symbol}={value}")
            if value != 1:
                issues.append(f"expected one thread: {path}: {symbol}={value}")
    if report["profile"] == "numeric" and report["opencv_threads"] != 1:
        issues.append("expected one OpenCV thread")
    readonly = ["/", "/runtime", CHILD_SCRIPT] + ([WHEEL_PATH] if wheel else [])
    for path in readonly:
        if "ro" not in report["mounts"].get(path, ()):
            issues.append(f"expected read-only mount: {path}")
    if wheel and (report["scanner_version"] != "3.6.0"
                  or report["scanner_module"] != WHEEL_PATH + "/threadpoolctl.py"):
        issues.append("candidate scanner was not imported from the pinned wheel")
    return issues


def sandbox_cmd(runtime, wheel, threads, profile):
    cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--clearenv", "--ro-bind", "/usr", "/usr"]
    for alias in ("bin", "lib", "lib64"):
        if Path(f"/{alias}").is_symlink():
            cmd += ["--symlink", os.readlink(f"/{alias}"), f"/{alias}"]
        elif Path(f"/{alias}").is_dir():
            cmd += ["--ro-bind", f"/{alias}", f"/{alias}"]
    cmd += ["--ro-bind", str(runtime), "/runtime", "--dir", "/etc",
            "--ro-bind-try", "/etc/ld.so.cache", "/etc/ld.so.cache",
            "--ro-bind", str(Path(__file__).resolve()), CHILD_SCRIPT, "--proc", "/proc", "--dev", "/dev",
            "--tmpfs", "/tmp", "--chdir", "/tmp",
            "--setenv", "PATH", "/runtime/bin:/usr/bin", "--setenv", "HOME", "/tmp"]
    if wheel is not None:
        cmd += ["--ro-bind", str(wheel), WHEEL_PATH]
    cmd += ["--remount-ro", "/"]
    for name in THREAD_ENV:
        cmd += ["--setenv", name, str(threads)]
    return cmd + ["/usr/bin/prlimit", "--as=2147483648:2147483648", "--",
                  "/runtime/bin/python3", "-I", "-B", CHILD_SCRIPT, "--child", profile]


def main():
    if __file__ == CHILD_SCRIPT and len(sys.argv) == 3 and sys.argv[1] == "--child":
        print(json.dumps(inspect(sys.argv[2]), sort_keys=True))
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=Path(sys.prefix))
    parser.add_argument("--wheel", type=Path, help=f"verified {WHEEL_NAME} (optional)")
    parser.add_argument("--profile", choices=("numeric", "numpy"), default="numeric")
    parser.add_argument("--threads", type=int, choices=(1, 2), default=1,
                        help="environment request; 2 is for testing rejection of the one-thread check")
    args = parser.parse_args()
    runtime = args.runtime.resolve()
    if not (runtime / "bin/python3").is_file():
        parser.error("--runtime must contain bin/python3")
    wheel = args.wheel.resolve() if args.wheel else None
    if wheel and (not wheel.is_file() or sha256(wheel.read_bytes()).hexdigest() != WHEEL_SHA256):
        parser.error("--wheel must match the pinned SHA-256")
    proc = subprocess.run(sandbox_cmd(runtime, wheel, args.threads, args.profile),
                          capture_output=True, timeout=45, check=False)
    sys.stderr.buffer.write(proc.stderr)
    if proc.returncode:
        sys.stdout.buffer.write(proc.stdout)
        return 1
    report = json.loads(proc.stdout)
    report["issues"] = assess(report, proc.stderr, wheel)
    report["verified"] = not report["issues"]
    print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))
    return int(not report["verified"])


if __name__ == "__main__":
    sys.exit(main())
