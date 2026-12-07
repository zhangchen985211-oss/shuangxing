#!/usr/bin/env python3
"""Register and run the public-only v3_rebuild_v1 exhaustive-reference preflight."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "dualstar_assoc"
GATE_ROOT = ROOT / "runs/20261125_v3_rebuild_v1_mechanism_v1"
RUN_ROOT = ROOT / "runs/20261125_v3_rebuild_v1_reference_preflight_v1"
REGISTRATION_DOC = ROOT / "docs/审查附件/v3_rebuild_v1数值参照预检登记_v1.0.md"
SCRIPT = Path(__file__).resolve()
CASE_NAMES = tuple(f"{family}/k{k}" for family in ("nominal", "informative", "lowinfo") for k in (2, 3))
SOLVER = {
    "mode": "exhaustive",
    "seed": 2026112504,
    "seed_family": "v3_rebuild_v1_mechanism_reference_v1",
    "budget_s": 180.0,
    "beam_width": 4,
    "five_point_subsets": 2,
    "max_nfev": 200,
    "v_floor": 1e-24,
    "ftol": 1e-10,
    "xtol": 1e-10,
    "gtol": 1e-10,
}

sys.path.insert(0, str(PACKAGE))

import numpy as np
from threadpoolctl import threadpool_limits
from dualstar.baselines.g0 import solve_g0
from dualstar.geometry.objective import OBJECTIVE_VERSION
from dualstar.io.v3_reader import read_scene


def sha_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha_file(path: Path) -> str:
    return sha_bytes(path.read_bytes())


def canonical_json(value: object) -> bytes:
    return (json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def read_json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def source_hashes() -> dict[str, str]:
    return {path.relative_to(PACKAGE).as_posix(): sha_file(path)
            for path in sorted((PACKAGE / "dualstar").rglob("*.py"))}


def public_case(name: str) -> tuple[Path, dict[str, str], str]:
    case_root = GATE_ROOT / name
    public = case_root / "public"
    tasks = public / "tasks.csv"
    metadata = public / "solver_input/_meta.json"
    task_rows = list(csv.reader(tasks.read_text(encoding="utf-8").splitlines()))
    if len(task_rows) != 2 or task_rows[0] != ["opaque_id"] or len(task_rows[1]) != 1:
        raise ValueError(f"Malformed public task list: {name}")
    opaque = task_rows[1][0]
    scene = public / f"solver_input/{opaque}.jsonl"
    expected = {tasks, metadata, scene}
    actual = {path for path in public.rglob("*") if path.is_file()}
    if actual != expected or any(path.is_symlink() or path.stat().st_nlink != 1 for path in actual):
        raise ValueError(f"Public input tree differs from the registered whitelist: {name}")
    hashes = {path.relative_to(public).as_posix(): sha_file(path) for path in sorted(actual)}
    return scene, hashes, opaque


def build_registration() -> dict:
    gate_verification = read_json(GATE_ROOT / "verification.json")
    if gate_verification.get("status") != "PASS_ARTIFICIAL_MECHANISM_GATE":
        raise ValueError("The bound mechanism gate did not pass")
    if set(gate_verification.get("case_sha256", {})) != set(CASE_NAMES):
        raise ValueError("The bound mechanism gate case set differs")

    cases = {}
    for name in CASE_NAMES:
        scene, public_hashes, opaque = public_case(name)
        batch = read_scene(scene)
        batch.require_core()
        if batch.n_a != 5 or batch.k != int(name.rsplit("k", 1)[1]):
            raise ValueError(f"Public scene dimensions differ from its registered identity: {name}")
        cases[name] = {"opaque_id": opaque, "input_sha256": batch.input_hash,
                       "public_files_sha256": public_hashes}

    return {
        "schema_version": "v3-rebuild-numeric-reference-registration-v1",
        "status": "REGISTERED_PUBLIC_ONLY_NUMERICAL_PREFLIGHT",
        "date": "2026-11-25",
        "scope": "N=5/K=2-3 exhaustive discrete-mapping numerical capacity on six locked artificial mechanism fixtures",
        "prohibited_claims": [
            "algorithm accuracy or generalization estimate",
            "continuous-pose global optimum for any mapping",
            "global exclusion of competing mappings",
            "identity confirmation or uniqueness",
            "evidence about old v2/v3 or teacher v4 resources",
        ],
        "mechanism_gate_verification_sha256": sha_file(GATE_ROOT / "verification.json"),
        "registration_document_sha256": sha_file(REGISTRATION_DOC),
        "runner_sha256": sha_file(SCRIPT),
        "objective_version": OBJECTIVE_VERSION,
        "solver": SOLVER,
        "completion_criterion": {
            "case_count": 6,
            "mappings_per_case": 120,
            "diagnostics_completion_state": "complete",
            "discrete_exhaustive": True,
            "timed_out": False,
        },
        "runtime": {
            "executable": sys.executable,
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": importlib.metadata.version("scipy"),
            "opencv": importlib.metadata.version("opencv-python-headless"),
        },
        "frozen_dualstar_python_sha256": source_hashes(),
        "cases": cases,
        "data_boundary": {
            "public_inputs_only": True,
            "private_paths_read": False,
            "dev_generated": False,
            "formal_roles_opened": False,
        },
    }


def atomic_store(path: Path, raw: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.is_symlink() or path.read_bytes() != raw:
            raise ValueError(f"Refusing to replace a different locked artifact: {path}")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def register() -> None:
    registration = build_registration()
    raw = canonical_json(registration)
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    atomic_store(RUN_ROOT / "registration.json", raw)
    atomic_store(RUN_ROOT / "registration.sha256", (sha_bytes(raw) + "\n").encode())
    print(f"REGISTERED_PUBLIC_ONLY_NUMERICAL_PREFLIGHT sha256={sha_bytes(raw)}")


def verify_registration(registration: dict, raw: bytes) -> None:
    if sha_bytes(raw) != (RUN_ROOT / "registration.sha256").read_text().strip():
        raise ValueError("Registration digest sidecar mismatch")
    if registration != build_registration():
        raise ValueError("Runtime, source, document, or public input differs from registration")


def validate_saved_case(path: Path, registration: dict, name: str) -> dict:
    saved = read_json(path)
    expected = registration["cases"][name]
    if (saved.get("registration_sha256") != sha_file(RUN_ROOT / "registration.json")
            or saved.get("case") != name or saved.get("input_sha256") != expected["input_sha256"]
            or saved.get("solver_parameters") != SOLVER):
        raise ValueError(f"Existing per-case result is not bound to this registration: {name}")
    return saved


def run(resume: bool) -> None:
    registration_path = RUN_ROOT / "registration.json"
    raw = registration_path.read_bytes()
    registration = json.loads(raw)
    verify_registration(registration, raw)
    results = {}
    with threadpool_limits(limits=1):
        for name in CASE_NAMES:
            result_path = RUN_ROOT / "cases" / name / "solver.json"
            if result_path.exists():
                if not resume:
                    raise ValueError(f"Result exists; use --run --resume: {name}")
                saved = validate_saved_case(result_path, registration, name)
                results[name] = saved
                print(f"REUSED {name} elapsed_s={saved['solver_result']['elapsed_s']:.3f}", flush=True)
                continue

            scene_path, public_hashes, opaque = public_case(name)
            expected = registration["cases"][name]
            if opaque != expected["opaque_id"] or public_hashes != expected["public_files_sha256"]:
                raise ValueError(f"Public inputs changed after registration: {name}")
            batch = read_scene(scene_path)
            batch.require_core()
            solver_result = solve_g0(batch, **SOLVER)
            saved = {
                "schema_version": "v3-rebuild-numeric-reference-case-v1",
                "case": name,
                "registration_sha256": sha_file(registration_path),
                "input_sha256": batch.input_hash,
                "public_files_sha256": public_hashes,
                "solver_parameters": SOLVER,
                "solver_result": solver_result,
            }
            atomic_store(result_path, canonical_json(saved))
            results[name] = saved
            diagnostics = solver_result["diagnostics"]
            print(f"DONE {name} state={solver_result['state']} completion={diagnostics['completion_state']} "
                  f"ranked={diagnostics['mappings_ranked']}/120 completed={diagnostics['mappings_completed']}/120 "
                  f"elapsed_s={solver_result['elapsed_s']:.3f}", flush=True)

    cases = {}
    for name, saved in results.items():
        solver_result = saved["solver_result"]
        diagnostics = solver_result["diagnostics"]
        completed = (diagnostics.get("completion_state") == "complete"
                     and diagnostics.get("mappings_ranked") == 120
                     and diagnostics.get("mappings_completed") == 120
                     and diagnostics.get("mappings_unstarted") == 0
                     and solver_result.get("discrete_exhaustive") is True
                     and diagnostics.get("timed_out") is False)
        cases[name] = {
            "solver_result_sha256": sha_file(RUN_ROOT / "cases" / name / "solver.json"),
            "input_sha256": saved["input_sha256"],
            "state": solver_result["state"],
            "completion_state": diagnostics.get("completion_state"),
            "mappings_ranked": diagnostics.get("mappings_ranked"),
            "mappings_completed": diagnostics.get("mappings_completed"),
            "mappings_unstarted": diagnostics.get("mappings_unstarted"),
            "timed_out": diagnostics.get("timed_out"),
            "elapsed_s": solver_result["elapsed_s"],
            "complete_discrete_enumeration": completed,
        }
    all_complete = len(cases) == 6 and all(item["complete_discrete_enumeration"] for item in cases.values())
    verification = {
        "schema_version": "v3-rebuild-numeric-reference-verification-v1",
        "status": "PASS_NUMERICAL_REFERENCE_PREFLIGHT" if all_complete else "REFERENCE_CAPACITY_INSUFFICIENT",
        "registration_sha256": sha_file(registration_path),
        "case_count": len(cases),
        "all_120_mappings_completed_in_all_cases": all_complete,
        "cases": cases,
        "limits": registration["prohibited_claims"],
    }
    verification_raw = canonical_json(verification)
    atomic_store(RUN_ROOT / "verification.json", verification_raw)
    atomic_store(RUN_ROOT / "verification.sha256", (sha_bytes(verification_raw) + "\n").encode())
    print(f"{verification['status']} cases={len(cases)} "
          f"complete={sum(item['complete_discrete_enumeration'] for item in cases.values())}/6 "
          f"verification_sha256={sha_bytes(verification_raw)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--register", action="store_true")
    group.add_argument("--run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.resume and not args.run:
        parser.error("--resume is valid only with --run")
    if args.register:
        register()
    else:
        run(resume=args.resume)


if __name__ == "__main__":
    main()
