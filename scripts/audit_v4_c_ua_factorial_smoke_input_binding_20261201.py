#!/usr/bin/env python3
"""Read-only retrospective audit of paired public smoke inputs and dispatch."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/20261201_v4_c_ua_factorial_engineering_smoke_v4"
INPUT = ROOT / "data/v4_fresh_dev/20261126_v4_uf_stratified_v1/payload/anonymous_stage"
WORKER = "scripts/v4_c_ua_factorial_smoke_worker_20261201.py"
ARMS = {"FC_SC": ("C", "C"), "FC_SU": ("C", "UA"),
        "FU_SC": ("UA", "C"), "FU_SU": ("UA", "UA")}
FRONT_PAIRS = {"C": ("FC_SC", "FC_SU"), "UA": ("FU_SC", "FU_SU")}
ROSTER = ("S8878", "S6762")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    require(path.is_file() and path.resolve() == path, f"Expected canonical file: {path}")
    return digest_bytes(path.read_bytes())


def canonical_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def canonical_sha(value):
    return digest_bytes(canonical_bytes(value))


def _name(node):
    return ast.unparse(node)


def _calls(function):
    return [node for node in ast.walk(function) if isinstance(node, ast.Call)]


def _static_dispatch_contract(source):
    tree = ast.parse(source)
    functions = {node.name: node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    require("_solve" in functions and "main" in functions, "Smoke worker entrypoint functions are missing")
    solve_calls = _calls(functions["_solve"])
    rank_call = next((node for node in solve_calls if isinstance(node.func, ast.Attribute)
                      and node.func.attr == "solve" and _name(node.func.value) == "rank"), None)
    ua_call = next((node for node in solve_calls if isinstance(node.func, ast.Attribute)
                    and node.func.attr == "solve_affine" and _name(node.func.value) == "affine"), None)
    require(rank_call is not None and [_name(x) for x in rank_call.args[:1]] == ["batch"],
            "C solver call no longer consumes the admitted batch")
    require(ua_call is not None and [_name(x) for x in ua_call.args] == ["batch", "tracking", "camera", "deadline"],
            "UA solver call arguments differ from the registered worker source")

    main_calls = _calls(functions["main"])
    admitted = next((node for node in main_calls if isinstance(node.func, ast.Name)
                     and node.func.id == "admitted"), None)
    dispatched = next((node for node in main_calls if isinstance(node.func, ast.Name)
                       and node.func.id == "_solve"), None)
    require(admitted is not None and [_name(x) for x in admitted.args] ==
            ["tracking", "sequence.camera", "cfg"],
            "Admission no longer receives the produced tracking state and public camera")
    require(dispatched is not None and [_name(x) for x in dispatched.args[:4]] ==
            ["solver_name", "batch", "tracking", "sequence.camera"],
            "Factorial dispatch no longer receives the registered batch/tracking/camera values")
    return {
        "admission_call": "admitted(tracking, sequence.camera, cfg)",
        "C_call": "rank.solve(batch, norm_r2, subsets=1, deadline=deadline)",
        "UA_call": "affine.solve_affine(batch, tracking, camera, deadline)",
        "dispatch_call": "_solve(solver_name, batch, tracking, sequence.camera, deadline)",
    }


def audit():
    # Re-run the existing public-only audit as a prerequisite; it verifies the
    # frozen roster, payload hashes, no-truth scope, and old locked artifacts.
    reports = str(ROOT / "reports")
    scripts = str(ROOT / "scripts")
    for path in (reports, scripts):
        if path not in sys.path:
            sys.path.insert(0, path)
    import audit_v4_c_ua_factorial_smoke_20261201 as base_audit

    base = base_audit.audit()
    registration = read_json(RUN / "smoke_registration.json")
    require(registration["scoring"] is False and registration["truth_access"] is False,
            "Smoke registration has an invalid scope")
    source_pins = registration["app_source_sha256"]
    require(WORKER in source_pins, "Factorial worker is not source-pinned")
    worker_path = RUN / "app" / WORKER
    worker_source = worker_path.read_text(encoding="utf-8")
    require(digest(worker_path) == source_pins[WORKER] == digest(ROOT / WORKER),
            "Factorial worker snapshot differs from its frozen source")
    dispatch = _static_dispatch_contract(worker_source)

    sources = {
        "scripts/v4_1_full_dev_worker.py": "F0-to-admission adapter",
        "scripts/v4_affine_trial_worker.py": "UA affine solver adapter",
        "dualstar_assoc/dualstar/baselines/g0_v4_rank.py": "C rank solver",
        "dualstar_assoc/dualstar/io/v4_candidate.py": "candidate admission",
    }
    for rel in sources:
        require(rel in source_pins and digest(RUN / "app" / rel) == source_pins[rel]
                == digest(ROOT / rel), f"Solver/admission source pin differs: {rel}")

    scenes = {}
    pair_checks = {}
    for sid in ROSTER:
        registered = registration["inputs"][sid]["files"]
        actual_files = {}
        for rel, expected in registered.items():
            path = INPUT / rel
            actual = digest(path)
            require(actual == expected, f"Public input pin differs: {sid}/{rel}")
            actual_files[rel.rsplit("/", 1)[-1]] = actual
        camera_sha = actual_files["camera.json"]
        rows = {}
        for arm, (front, solver) in ARMS.items():
            result = read_json(RUN / arm / sid / "payload/result.json")
            job = read_json(RUN / f"{arm}_job.json")
            require(job["factorial_smoke"] == {"frontend": front, "solver": solver},
                    f"Job factor differs: {arm}")
            require(result["arm"] == arm and result["frontend_factor"] == front
                    and result["solver_factor"] == solver,
                    f"Result factor differs: {arm}/{sid}")
            frame_sha = canonical_sha(result["tracking"]["frames"])
            require(frame_sha == result["frontend_receipt"]["tracking_frames_sha256"],
                    f"Frame receipt does not bind saved frames: {arm}/{sid}")
            require(result["truth_opened"] is False and result["scoring_performed"] is False,
                    f"Smoke payload scope differs: {arm}/{sid}")
            rows[arm] = {
                "frontend": front,
                "solver": solver,
                "arrays": result["arrays"],
                "camera_sha256": camera_sha,
                "exposures_sha256": canonical_sha(job["exposures"]),
                "tracking_sha256": canonical_sha(result["tracking"]),
                "frames_sha256": frame_sha,
                "admission_sha256": canonical_sha(result["admission"]),
                "raw_batch_sha256": result["admission"].get("raw_batch_sha256"),
                "admitted": result["admission"]["admitted"],
                "prediction_present": result["prediction"] is not None,
                "solver_dispatch": result["solver_receipt"]["dispatch"],
                "solver_config_sha256": canonical_sha(job["solver"]),
            }
            require((rows[arm]["admitted"] == rows[arm]["prediction_present"]),
                    f"Admission/prediction handoff differs: {arm}/{sid}")
            if rows[arm]["admitted"]:
                require(result["solver_receipt"]["solver"] == solver,
                        f"Wrong solver dispatch receipt: {arm}/{sid}")
            else:
                require(result["solver_receipt"]["dispatch"] == "skipped_not_admitted",
                        f"Refused input reached a solver: {arm}/{sid}")

        pairs = {}
        for front, (left, right) in FRONT_PAIRS.items():
            a, b = rows[left], rows[right]
            shared = ("arrays", "camera_sha256", "exposures_sha256", "tracking_sha256",
                      "frames_sha256", "admission_sha256", "raw_batch_sha256", "admitted")
            require(all(a[key] == b[key] for key in shared),
                    f"Full saved upstream state differs across solver factors: {sid}/{front}")
            state = {key: a[key] for key in shared}
            pairs[front] = {
                "left_arm": left,
                "right_arm": right,
                "shared_upstream_state_sha256": canonical_sha(state),
                "tracking_sha256": a["tracking_sha256"],
                "admission_sha256": a["admission_sha256"],
                "raw_batch_sha256": a["raw_batch_sha256"],
                "admitted": a["admitted"],
                "solver_configs_differ_as_registered": a["solver_config_sha256"] != b["solver_config_sha256"],
            }
            require(pairs[front]["solver_configs_differ_as_registered"],
                    f"Expected different C/UA solver configurations: {sid}/{front}")
        scenes[sid] = {"arms": rows, "paired_solver_inputs": pairs}
        pair_checks[sid] = pairs

    return {
        "kind": "v4_c_ua_smoke_upstream_input_binding_audit_v1",
        "batch_id": registration["batch_id"],
        "decision": "PASS_PAIRED_UPSTREAM_STATE_STATIC_DISPATCH_RUNTIME_ARGUMENT_RECEIPT_MISSING",
        "scope": {
            "truth_opened": False,
            "scoring_performed": False,
            "solver_invoked_by_audit": False,
            "worker_invoked_by_audit": False,
            "existing_solver_outputs_read": True,
            "existing_public_inputs_hashed": True,
        },
        "base_audit_sha256": digest(RUN / "smoke_audit_v3.json"),
        "base_audit_tasks_verified": base["tasks_verified"],
        "source_binding": {rel: {"sha256": source_pins[rel], "role": role}
                            for rel, role in {WORKER: "factorial worker", **sources}.items()},
        "static_dispatch": dispatch,
        "scenes": scenes,
        "pair_checks": pair_checks,
        "limitation": (
            "The worker does not persist a canonical digest of the actual in-process solver arguments at dispatch. "
            "This audit binds the saved complete tracking/admission state, raw-batch hash, public camera/input pins, "
            "and the frozen source call sites; it cannot retrospectively prove the runtime object identity or deadline value."
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write a new JSON receipt; never overwrites")
    args = parser.parse_args(argv)
    rendered = json.dumps(audit(), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.out is None:
        print(rendered, end="")
    else:
        with args.out.open("x", encoding="utf-8") as stream:
            stream.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
