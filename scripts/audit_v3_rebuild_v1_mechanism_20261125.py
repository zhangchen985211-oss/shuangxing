#!/usr/bin/env python3
"""Read-only independent receipt and exact-witness replay for the v3 mechanism gate."""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import importlib.metadata
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "dualstar_assoc"
sys.path.insert(0, str(PACKAGE))

import numpy as np
from dualstar.evaluation.exact_candidate_replay import replay_candidate
from dualstar.io.v3_reader import read_scene

RUN_ROOT = ROOT / "runs/20261125_v3_rebuild_v1_mechanism_v1"
SUPERVISOR = ROOT / "scripts/run_v3_rebuild_v1_mechanism_artificial_20261125.py"
AUDIT_OUTPUT = RUN_ROOT / "independent_replay_audit.json"
CASE_NAMES = tuple(f"{family}/k{k}" for family in ("nominal", "informative", "lowinfo") for k in (2, 3))
TOLERANCE = 1e-8


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha_file(path: Path) -> str:
    return sha_bytes(path.read_bytes())


def canonical_json(value: object) -> bytes:
    return (json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def read_json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def source_hashes(directory: Path) -> dict[str, str]:
    return {path.relative_to(directory).as_posix(): sha_file(path)
            for path in sorted(directory.rglob("*.py"))}


def extract_worker_source() -> str:
    tree = ast.parse(SUPERVISOR.read_text(encoding="utf-8"), filename=str(SUPERVISOR))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "PUBLIC_WORKER" for target in node.targets):
            value = ast.literal_eval(node.value)
            require(isinstance(value, str), "Frozen public worker source is not a string")
            return value
    raise ValueError("Frozen public worker source is missing")


def verify_sources(registration: dict) -> dict:
    frozen = registration["frozen_sources"]
    package_actual = source_hashes(PACKAGE / "dualstar")
    require(package_actual == frozen["package_py"], "Solver package source hashes differ from registration")

    # The audit is launched by file path, so the repository root is not
    # necessarily an import package and ``scripts`` has no __init__.py.
    # Import the registered supervisor from its source directory explicitly.
    sys.path.insert(0, str(SUPERVISOR.parent))
    import run_v3_rebuild_v1_mechanism_artificial_20261125 as supervisor_module

    helper_path = Path(supervisor_module.observed_ray.__code__.co_filename).resolve()
    require(sha_file(SUPERVISOR) == frozen["supervisor"], "Supervisor source hash differs from registration")
    require(sha_file(helper_path) == frozen["sphere_noise_helper"], "Sphere/noise helper hash differs from registration")
    worker_hash = sha_bytes(extract_worker_source().encode())
    require(worker_hash == frozen["solver_worker"], "Public worker source hash differs from registration")

    runtime = registration["runtime"]
    require(sys.executable == runtime["executable"] and sys.version.split()[0] == runtime["python"],
            "Python runtime differs from registration")
    require(np.__version__ == runtime["numpy"]
            and importlib.metadata.version("scipy") == runtime["scipy"]
            and importlib.metadata.version("opencv-python-headless") == runtime["opencv"],
            "Numerical package versions differ from registration")
    return {"package_python_files": len(package_actual), "package_hashes_match": True,
            "g0_source_sha256": sha_file(PACKAGE / "dualstar/baselines/g0.py"),
            "reader_source_sha256": sha_file(PACKAGE / "dualstar/io/v3_reader.py"),
            "supervisor_hash_matches": True, "sphere_noise_helper_hash_matches": True,
            "public_worker_hash_matches": True, "runtime_matches": True}


def public_input(case: Path, opaque: str) -> tuple[Path, dict[str, str]]:
    public = case / "public"
    scene_path = public / f"solver_input/{opaque}.jsonl"
    expected = {public / "tasks.csv", public / "solver_input/_meta.json", scene_path}
    actual = {path for path in public.rglob("*") if path.is_file()}
    require(actual == expected, f"Public input tree has missing or unexpected files at {case}")
    require(all(not path.is_symlink() and path.stat().st_nlink == 1 for path in actual),
            f"Public input contains a link or multiply-linked file at {case}")
    task_rows = list(csv.reader((public / "tasks.csv").read_text().splitlines()))
    require(task_rows == [["opaque_id"], [opaque]], f"Public task list differs at {case}")
    metadata = read_json(public / "solver_input/_meta.json")
    require(metadata == {"schema_version": "v3.2", "fov_half_deg": 20.0, "window_s": 1.0, "note": ""},
            f"Public metadata differs at {case}")
    return scene_path, {path.relative_to(public).as_posix(): sha_file(path) for path in sorted(actual)}


def verify_endpoint_reuse(root: Path) -> dict:
    results = {}
    for family in ("nominal", "informative", "lowinfo"):
        scenes = {}
        for k in (2, 3):
            case = root / family / f"k{k}"
            opaque = next(item["opaque"] for item in read_json(root / "registration.json")["cases"]
                          if item["family"] == family and item["K"] == k)
            path, _ = public_input(case, opaque)
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            require(len(rows) == 2 * 5 * k, f"Unexpected observation count in {family}/k{k}")
            keys = [(row["frame_time_s"], row["camera"], row["tracklet"]) for row in rows]
            require(len(keys) == len(set(keys)), f"Duplicate public observation in {family}/k{k}")
            scenes[k] = {(row["frame_time_s"], row["camera"], row["tracklet"]):
                         {key: value for key, value in row.items() if key != "epoch"}
                         for row in rows}
        endpoints = {key: row for key, row in scenes[2].items()}
        compared = {key: row for key, row in scenes[3].items() if key[0] in (0.0, 1.0)}
        require(endpoints == compared, f"K=2 endpoint observations were not reused in {family}")
        middle = sum(key[0] == 0.5 for key in scenes[3])
        require(middle == 10, f"K=3 middle observation count differs in {family}")
        results[family] = {"shared_endpoint_rows": len(endpoints), "additional_middle_rows": middle,
                           "all_non_epoch_fields_equal": True}
    return results


def mapping_columns(batch, mapping_ids: list[list[int]]) -> tuple[int, ...]:
    a_ids, b_ids = list(map(int, batch.tracklet_ids_a)), list(map(int, batch.tracklet_ids_b))
    lookup = {int(a): int(b) for a, b in mapping_ids}
    require(set(lookup) == set(a_ids) and set(lookup.values()) == set(b_ids), "Prediction is not a public-ID bijection")
    return tuple(b_ids.index(lookup[a]) for a in a_ids)


def verify_case(root: Path, name: str, verification: dict, registration: dict) -> dict:
    case = root / name
    saved = read_json(case / "case_verification.json")
    lock = read_json(case / "prediction_lock.json")
    truth = read_json(case / "private/truth_pose.json")
    opaque = next(item["opaque"] for item in registration["cases"]
                  if item["family"] == saved["family"] and item["K"] == saved["K"])
    scene_path, public_hashes = public_input(case, opaque)
    batch = read_scene(scene_path)
    batch.require_core()

    require(saved["status"] == "PASS_ARTIFICIAL_CASE" and saved["family"] == name.split("/")[0]
            and saved["K"] == int(name.split("/k")[1]), f"Case receipt identity/status mismatch for {name}")
    require(sha_file(case / "case_verification.json") == verification["case_sha256"][name],
            f"Case receipt digest differs from summary for {name}")
    require(saved["prediction_lock_sha256"] == sha_file(case / "prediction_lock.json"),
            f"Prediction lock digest differs for {name}")
    require(lock["registration_sha256"] == sha_file(root / "registration.json")
            and lock["public_sha256"] == public_hashes
            and lock["payload_sha256"] == sha_bytes(canonical_json(lock["payload"])),
            f"Prediction lock binding differs for {name}")
    require(saved["input_sha256"] == batch.input_hash == lock["payload"]["input_sha256"],
            f"Input digest differs for {name}")
    require(saved["truth_pose_sha256"] == sha_file(case / "private/truth_pose.json"),
            f"Private truth pose digest differs for {name}")

    truth_pairs = truth["tracklet_ids_by_target"]
    truth_lookup = {int(a): int(truth_pairs["B"][truth_pairs["A"].index(a)]) for a in truth_pairs["A"]}
    truth_columns = tuple(list(map(int, batch.tracklet_ids_b)).index(truth_lookup[int(a)])
                          for a in map(int, batch.tracklet_ids_a))
    swap_columns = list(truth_columns)
    first_two_a = [list(map(int, batch.tracklet_ids_a)).index(int(a)) for a in truth_pairs["A"][:2]]
    swap_columns[first_two_a[0]], swap_columns[first_two_a[1]] = swap_columns[first_two_a[1]], swap_columns[first_two_a[0]]
    expected_columns = {"truth": tuple(truth_columns), "swap": tuple(swap_columns)}

    replay_count = 0
    replay_summary = {}
    for mapping_name, saved_witnesses in saved["witnesses"].items():
        require(mapping_name in expected_columns, f"Unexpected witness name in {name}")
        for pose_name in ("fixed", "local"):
            witness = saved_witnesses[pose_name]
            pose = witness["pose_raw_binary64"]
            replayed = replay_candidate(
                scene_path,
                witness["mapping_ids"],
                pose["q_bar"],
                pose["t_bar"],
                v_floor=registration["fixed_replay"]["v_floor"],
                depth_margin=registration["fixed_replay"]["depth_margin"],
                parallax_sine_floor=registration["fixed_replay"]["parallax_sine_floor"],
                sqrt_bits=registration["fixed_replay"]["sqrt_bits"],
                retry_sqrt_bits=registration["fixed_replay"]["retry_sqrt_bits"],
                expected_input_sha256=batch.input_hash,
            )
            require(replayed == witness, f"Exact candidate replay differs for {name} {mapping_name}/{pose_name}")
            require(mapping_columns(batch, witness["mapping_ids"]) == expected_columns[mapping_name],
                    f"Witness mapping differs from the registered truth/swap for {name} {mapping_name}")
            replay_count += 1
            replay_summary[f"{mapping_name}_{pose_name}"] = {
                "J_upper": witness["J_interval"]["float_upper"],
                "positive_depth": witness["positive_depth_proved"],
                "feasible_upper_bound": witness["feasible_upper_bound_proved"],
            }

    good_mappings = {
        tuple(witness["mapping_columns"])
        for mapping in saved["witnesses"].values()
        for witness in (mapping["fixed"], mapping["local"])
        if witness["status"] == "passed" and witness["feasible_upper_bound_proved"] is True
        and witness["J_interval"]["float_upper"] is not None
        and witness["J_interval"]["float_upper"] <= registration["exact_replay_J_tolerance"]
    }
    expected_geometry = ("COMPETING_FEASIBLE_EXPLANATION"
                         if {truth_columns, tuple(swap_columns)} <= good_mappings else "EVIDENCE_INSUFFICIENT")
    require(saved["geometric_evidence"]["status"] == expected_geometry
            and saved["geometric_evidence"]["excluded"] is False
            and saved["geometric_evidence"]["lower_bound"] == 0.0,
            f"Geometric evidence label is inconsistent for {name}")
    require(not any(saved["witnesses"][mapping][pose].get("confirmed_match", False)
                    or saved["witnesses"][mapping][pose].get("coverage_closed", False)
                    for mapping in ("truth", "swap") for pose in ("fixed", "local")),
            f"A fixed witness was promoted to confirmation/coverage closure for {name}")

    if name == "informative/k3":
        lower_limit = registration["informative_swap_J_lower_min_fixed_and_local"]
        require(all(saved["witnesses"]["swap"][pose]["J_interval"]["float_lower"] > lower_limit
                    for pose in ("fixed", "local")), "Registered informative K=3 contrast no longer holds")
        require(expected_geometry == "EVIDENCE_INSUFFICIENT",
                "One local/fixed replay was incorrectly promoted to global competition exclusion")

    solver = lock["payload"]["solver"]
    shortlist_rows = solver["diagnostics"]["mapping_fit"]
    shortlist = [tuple(row["mapping_columns"]) for row in shortlist_rows]
    require(len(shortlist) == len(set(shortlist)), f"Duplicate candidate in locked shortlist for {name}")
    truth_in_shortlist = truth_columns in shortlist
    fit_map = {tuple(row["mapping_columns"]): any(
        attempt["feasible"] and attempt["J"] is not None for attempt in row["fit_attempts"])
        for row in shortlist_rows}
    predicted = solver["predicted_mapping"]
    selected = mapping_columns(batch, predicted) if predicted is not None else None
    # Preserve the registered three-state meaning: a mapping that was not
    # shortlisted was never fit, so its feasibility is null rather than false.
    true_fit_feasible = fit_map.get(truth_columns)
    stage = ("CANDIDATE_TRUNCATION" if not truth_in_shortlist else
             "REFINEMENT_OR_SELECTION_FAILURE" if true_fit_feasible is not True else
             "CORRECT_SELECTION" if selected == truth_columns else
             "REFINEMENT_OR_SELECTION_FAILURE")
    reason = ("true_mapping_not_shortlisted" if not truth_in_shortlist else
              "true_mapping_has_no_feasible_returned_fit" if true_fit_feasible is not True else
              "true_feasible_fit_not_selected" if selected != truth_columns else "true_mapping_selected")
    pipeline = {"stage": stage, "reason": reason, "truth_in_shortlist": truth_in_shortlist,
                "true_fit_feasible": true_fit_feasible, "predicted_columns": selected}
    recorded = saved["anonymous_pipeline"]
    require((recorded["stage"], recorded["reason"], recorded["truth_in_shortlist"], recorded["true_fit_feasible"])
            == (stage, reason, truth_in_shortlist, true_fit_feasible),
            f"Anonymous pipeline classification differs for {name}")
    require(recorded["predicted_mapping"] == predicted, f"Anonymous selected mapping differs for {name}")

    return {"case_receipt_sha256_matches": True, "input_and_prediction_lock_bound": True,
            "private_truth_hash_matches": True, "anonymous_failure_stage_replayed": pipeline,
            "exact_witness_replays": replay_count, "witness_summary": replay_summary,
            "geometric_evidence_replayed": expected_geometry}


def verify_faults(root: Path, registration: dict) -> dict:
    faults = read_json(root / "fault_controls.json")
    require(sha_file(root / "fault_controls.json") == read_json(root / "verification.json")["fault_controls_sha256"],
            "Fault control digest differs from mechanism summary")
    actual = faults["post_lock_faults"]
    require(set(actual) == set(registration["expected_fault_statuses"]), "Fault-control set differs from registration")
    for name, (expected_stage, expected_geometry) in registration["expected_fault_statuses"].items():
        item = actual[name]
        require((item["algorithm_stage"], item["geometric_evidence"]["status"])
                == (expected_stage, expected_geometry), f"Fault-control classification differs for {name}")
        require(item["injected"] is True and item["geometric_evidence"]["excluded"] is False,
                f"Fault-control provenance or evidence boundary differs for {name}")
    require(faults["replay_negative_controls"] == {"reversed_depth": "failed_positive_depth",
                                                       "wrong_input_hash": "REJECTED"},
            "Exact replay negative-control results differ")
    return {"fault_controls": len(actual), "registered_statuses_match": True,
            "replay_negative_controls_match": True}


def build_audit(root: Path) -> dict:
    registration = read_json(root / "registration.json")
    verification = read_json(root / "verification.json")
    require(registration["role"] == "artificial_smoke" and registration["formal_data_allowed"] is False,
            "Registration role/data boundary differs")
    require(verification["status"] == "PASS_ARTIFICIAL_MECHANISM_GATE"
            and verification["formal_data_accessed"] is False and verification["dev_generated"] is False
            and verification["continuous_exclusion_claimed"] is False,
            "Mechanism summary overstates role or scope")
    require(set(verification["case_sha256"]) == set(CASE_NAMES) and verification["case_count"] == 6,
            "Mechanism summary case set differs")

    registration_path = root / "registration.json"
    require(verification["registration_sha256"] == sha_file(registration_path), "Registration digest differs")
    log = ROOT / "runs/logs/shuangxing_v3_rebuild_mechanism_20261125_initial.log"
    exit_file = log.with_suffix(log.suffix + ".exit")
    require(log.is_file() and exit_file.read_text().strip() == "0", "Original screen run did not exit successfully")
    verification_line = f"PASS_ARTIFICIAL_MECHANISM_GATE verification_sha256={sha_file(root / 'verification.json')}"
    require(verification_line in log.read_text(encoding="utf-8"), "Screen log does not bind the summary digest")

    sources = verify_sources(registration)
    endpoint_reuse = verify_endpoint_reuse(root)
    cases = {name: verify_case(root, name, verification, registration) for name in CASE_NAMES}
    fault_controls = verify_faults(root, registration)
    require(verification["endpoint_reuse"] == endpoint_reuse, "Endpoint reuse differs from summary")
    return {
        "schema_version": "v3-rebuild-mechanism-independent-audit-v1",
        "status": "PASS_INDEPENDENT_MECHANISM_RECEIPT_AUDIT",
        "scope": "receipt integrity, registered fixture pairing, locked prediction classification, and fixed-witness exact replay",
        "limits": [
            "The exact arithmetic replay implementation is reused in a fresh audit process.",
            "No continuous-pose global exclusion or uniqueness proof is performed.",
            "No development data or formal role is opened or generated.",
            "Artificial cases are mechanism checks, not algorithm accuracy estimates.",
        ],
        "registration_sha256": sha_file(registration_path),
        "original_verification_sha256": sha_file(root / "verification.json"),
        "original_log_sha256": sha_file(log),
        "original_log_exit_code": 0,
        "source_checks": sources,
        "endpoint_reuse": endpoint_reuse,
        "case_count": len(cases),
        "exact_witness_replays": sum(item["exact_witness_replays"] for item in cases.values()),
        "cases": cases,
        "fault_control_checks": fault_controls,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=RUN_ROOT)
    args = parser.parse_args()
    root = args.run_root.resolve()
    require(root == RUN_ROOT.resolve(), "Audit is bound to the registered mechanism run root")
    audit = build_audit(root)
    output = canonical_json(audit)
    output_path = AUDIT_OUTPUT
    if output_path.exists():
        require(output_path.read_bytes() == output, "Existing independent audit receipt differs")
    else:
        output_path.write_bytes(output)
    print(f"{audit['status']} cases={audit['case_count']} exact_witness_replays={audit['exact_witness_replays']} "
          f"audit_sha256={sha_file(output_path)}")


if __name__ == "__main__":
    main()
