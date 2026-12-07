"""Registered artificial-only diagnostic for global mapping identifiability."""

from __future__ import annotations

import argparse
from datetime import datetime
from fractions import Fraction
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from zoneinfo import ZoneInfo

import numpy as np

from exact_mapping_gap_20261121 import SHIFT_BITS, replay_competition_lower


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "20261121_geometry_identifiability_v1"
RUN = ROOT / "runs" / RUN_ID
REG = ROOT / "reports" / f"{RUN_ID}_registration.json"
SNAPSHOT = ROOT / "reports" / "reproducibility" / RUN_ID
PLAN = "技术实施方案_从零实现_完整版_20261117.md"
SPEC = "reports/几何歧义与全域下界诊断实验规格_20261121.md"
SOURCES = (
    "reports/audit_geometry_identifiability_20261121.py",
    "reports/exact_mapping_gap_20261121.py",
    "reports/replay_geometry_identifiability_20261121.py",
    "reports/test_geometry_identifiability_20261121.py",
    "reports/run_geometry_identifiability_20261121_screen.sh",
    "dualstar_assoc/dualstar/__init__.py",
    "dualstar_assoc/dualstar/evaluation/__init__.py",
    "dualstar_assoc/dualstar/evaluation/assignment_verifier.py",
    "dualstar_assoc/dualstar/evaluation/exact_bound_replay.py",
    "dualstar_assoc/dualstar/evaluation/exact_candidate_replay.py",
    "dualstar_assoc/dualstar/evaluation/exact_joint_bound.py",
    "dualstar_assoc/dualstar/evaluation/process_supervisor.py",
    "dualstar_assoc/dualstar/geometry/__init__.py",
    "dualstar_assoc/dualstar/geometry/essential.py",
    "dualstar_assoc/dualstar/geometry/objective.py",
    "dualstar_assoc/dualstar/io/__init__.py",
    "dualstar_assoc/dualstar/io/v3_reader.py",
    "dualstar_assoc/dualstar/schema.py",
    "dualstar_assoc/dualstar/search/__init__.py",
    "dualstar_assoc/dualstar/search/pose_charts.py",
    "dualstar_assoc/pyproject.toml",
    SPEC,
)
WALL_SECONDS = 120.
RSS_MIB = 2048.
V_FLOOR = 1e-24
Q_BAR = [1., 0., 0., 0.]
T_BAR = [1., 0., 0.]
IDENTITY = list(range(5))
SWAP_01 = [1, 0, 2, 3, 4]


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _source_manifest():
    names = set(SOURCES)
    for directory in ("dualstar_assoc/dualstar", "dualstar_assoc/tests", "scripts"):
        names.update(str(path.relative_to(ROOT)) for path in (ROOT/directory).rglob("*.py"))
    names.update(str(path.relative_to(ROOT)) for path in (ROOT/"scripts").glob("*.sh"))
    for directory in ("docs", "configs", "env"):
        names.update(str(path.relative_to(ROOT)) for path in (ROOT/directory).rglob("*")
                     if path.is_file() and "__pycache__" not in path.parts)
    return {name: _sha(ROOT/name) for name in sorted(names)}


def _registered():
    registration = _read(REG)
    if registration["run_id"] != RUN_ID:
        raise ValueError("Unexpected run id")
    current = _source_manifest()
    if current != registration["source_sha256"]:
        raise ValueError("A registered source changed after preparation")
    for name, digest in registration["input_sha256"].items():
        if _sha(ROOT / name) != digest:
            raise ValueError(f"A registered input changed after preparation: {name}")
    if _sha(SNAPSHOT / "registration.json") != _sha(REG):
        raise ValueError("Working registration differs from the frozen snapshot")
    return registration


def _scaled_ray(vector):
    norm = math.sqrt(sum(value*value for value in vector))
    scale = round((1/norm) * (1 << 40)) / (1 << 40)
    return [float(value * scale) for value in vector]


def _rows(case_id, epochs):
    if case_id == "coplanar_multi_feasible_k2":
        slopes_a = [-.25, -.125, 0., .125, .25]
        slopes_b = [.75, .875, 1., 1.125, 1.25]
        points = [(slope, 0., 1.) for slope in slopes_a]
        targets = [(slope, 0., 1.) for slope in slopes_b]
        perturbation = None
    else:
        points = [(-.25, .5, 4.), (-.125, -.75, 5.), (0., 1.25, 6.),
                  (.125, -1., 4.5), (.25, .75, 5.5)]
        velocities = [(.125, .25, .25), (-.125, .375, -.25), (.1875, -.25, .125),
                      (-.0625, .125, .375), (.0625, -.375, -.125)]
        perturbation = 2**-12 if case_id == "generic_unique_weak_perturb_k3" else None
        targets = None
    result = []
    for epoch in range(epochs):
        for camera in ("A", "B"):
            for i in range(5):
                if case_id == "coplanar_multi_feasible_k2":
                    vector = points[i] if camera == "A" else targets[i]
                else:
                    vector = [points[i][j] + epoch*velocities[i][j] for j in range(3)]
                    if camera == "B":
                        vector[0] += 1.
                        if perturbation is not None and (epoch, i) == (1, 2):
                            vector[1] += perturbation
                result.append({
                    "epoch": epoch,
                    "camera": camera,
                    "tracklet": (10 if camera == "A" else 100) + i,
                    "bearing": _scaled_ray(vector),
                    "sigma_rad": .001,
                    "frame_time_s": float(epoch),
                })
    return result


def _case_catalogue():
    return [
        {"case_id": "coplanar_multi_feasible_k2", "input": f"runs/{RUN_ID}/public/coplanar_k2.jsonl",
         "n": 5, "k": 2, "known_mapping_columns": IDENTITY,
         "candidate_mappings": [{"name": "identity", "columns": IDENTITY},
                                {"name": "swap_01", "columns": SWAP_01}],
         "expect": "ambiguity_witnesses",
         "description": "All A and B rays lie in y=0; two distinct full mappings share one positive-depth pose and exact zero objective."},
        {"case_id": "generic_unique_exact_k2", "input": f"runs/{RUN_ID}/public/generic_exact_k2.jsonl",
         "n": 5, "k": 2, "known_mapping_columns": IDENTITY,
         "candidate_mappings": [{"name": "identity", "columns": IDENTITY}], "expect": "strict_gap",
         "description": "First two epochs of the varied dyadic 3D scene."},
        {"case_id": "generic_unique_exact_k3", "input": f"runs/{RUN_ID}/public/generic_exact_k3.jsonl",
         "n": 5, "k": 3, "known_mapping_columns": IDENTITY,
         "candidate_mappings": [{"name": "identity", "columns": IDENTITY}], "expect": "strict_gap",
         "description": "Exact fixed-pose correspondences from varied dyadic 3D rays across three epochs."},
        {"case_id": "generic_unique_weak_perturb_k3", "input": f"runs/{RUN_ID}/public/generic_weak_perturb_k3.jsonl",
         "n": 5, "k": 3, "known_mapping_columns": IDENTITY,
         "candidate_mappings": [{"name": "identity", "columns": IDENTITY}], "expect": "strict_gap",
         "description": "The generic scene with one registered 2^-12 B-y perturbation at epoch 1, track 2."},
    ]


def prepare():
    if any(path.exists() for path in (RUN, REG, SNAPSHOT)):
        raise FileExistsError("Run, registration or snapshot already exists")
    if "v1.32" not in (ROOT/PLAN).read_text(encoding="utf-8"):
        raise ValueError("This experiment is registered against plan v1.32")
    RUN.mkdir(parents=True)
    (RUN / "public").mkdir()
    cases = _case_catalogue()
    input_paths = {}
    for case in cases:
        filename = Path(case["input"]).name
        rows = _rows(case["case_id"], case["k"])
        target = RUN / "public" / filename
        with target.open("x", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")
        input_paths[case["input"]] = _sha(target)
    _write(RUN / "cases.json", {"cases": cases, "pose_q_bar": Q_BAR, "pose_t_bar": T_BAR,
                                 "v_floor": V_FLOOR})
    input_paths[f"runs/{RUN_ID}/cases.json"] = _sha(RUN / "cases.json")
    sources = _source_manifest()
    registration = {
        "run_id": RUN_ID,
        "registered_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "source_sha256": sources,
        "input_sha256": input_paths,
        "snapshot": str(SNAPSHOT.relative_to(ROOT)),
        "plan_version": "v1.32",
        "plan_snapshot": {"path": PLAN, "sha256": _sha(ROOT/PLAN), "version": "v1.32"},
        "environment": {"python": sys.version, "executable": sys.executable,
                        "numpy": np.__version__, "platform": sys.platform},
        "proposal": {"method": "float64 eigvalsh only to propose dyadic mu",
                     "shift_bits": SHIFT_BITS, "initial_shift": "floor(max(lambda_min,0)*2^80/4)",
                     "proof": "exact Fraction Schur pivots in producer replay and independent integer Bareiss leading minors"},
        "scope": "Generated public artificial inputs only; N=5, K=2/3; no formal/test sample or historical data access.",
        "root_comparison": {"cells": 24, "cell_source": "pose_charts.root_cells",
                            "methods": ["exact B0+B1 baseline", "exact joint B1"],
                            "assignment_arithmetic": "exact rational, no quantization",
                            "scope": "Unsplit root lower bounds only; the roots cover the full pose chart but are not search leaves."},
        "limits": {"wall_seconds": WALL_SECONDS, "sampled_rss_mib": RSS_MIB,
                   "worker_threads": 1, "sqrt_bits": 192},
        "acceptance": ["both coplanar mapping witnesses pass exact objective and positive-depth replay",
                       "all 119 wrong mappings in each generic case have exact strict lower above the candidate feasible upper",
                       "independent verifier reconstructs all Gram matrices and all 24 root comparisons",
                       "no solver pruning, confirmed match, test score or generalization claim"],
        "flags": {"interval_certified": False, "coverage_closed": False,
                  "confirmed_match": False, "pruning": False},
    }
    SNAPSHOT.mkdir(parents=True)
    for name in sources:
        target = SNAPSHOT / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    for name in input_paths:
        target = SNAPSHOT / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    target = SNAPSHOT / PLAN
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / PLAN, target)
    _write(RUN / "registration.json", registration)
    _write(SNAPSHOT / "registration.json", registration)
    _write(REG, registration)
    print(f"registered {len(cases)} artificial inputs and {len(sources)} source files", flush=True)


def _fraction_from_record(value):
    return Fraction(int(value["numerator"]), int(value["denominator"]))


def _candidate_replays(case, public_path, input_hash):
    from dualstar.evaluation.exact_candidate_replay import replay_candidate

    results = []
    for item in case["candidate_mappings"]:
        mapping_ids = [[10+i, 100+column] for i, column in enumerate(item["columns"])]
        replay = replay_candidate(public_path, mapping_ids, Q_BAR, T_BAR, v_floor=V_FLOOR,
                                  expected_input_sha256=input_hash)
        results.append({"name": item["name"], "mapping_columns": item["columns"], "replay": replay})
        print(f"candidate {case['case_id']} {item['name']}: {replay['status']} J<={replay['J_interval']['float_upper']}",
              flush=True)
    return results


def _propose_shifts(public_path, incumbent):
    from dualstar.io.v3_reader import read_scene

    batch = read_scene(public_path)
    candidates = []
    shifts = []
    scale = 1 << SHIFT_BITS
    for mapping in itertools.permutations(range(batch.n_a)):
        if list(mapping) == incumbent:
            continue
        gram = np.zeros((9, 9), dtype=np.float64)
        for epoch in range(batch.k):
            for i, j in enumerate(mapping):
                design = np.outer(batch.bearing_b[epoch, j], batch.bearing_a[epoch, i]).reshape(-1)
                gram += np.outer(design, design)
        eigenvalue = float(np.linalg.eigvalsh(gram)[0])
        numerator = max(0, math.floor(eigenvalue * scale / 4)) if math.isfinite(eigenvalue) else 0
        candidates.append({"mapping_columns": list(mapping), "lambda_min_proposal": eigenvalue,
                           "initial_shift_numerator": numerator})
        shifts.append({"mapping_columns": list(mapping), "shift_numerator": numerator})
    return candidates, shifts


def _root_comparison(public_path, incumbent, input_hash):
    from dualstar.evaluation.assignment_verifier import assignment_dp
    from dualstar.evaluation.exact_joint_bound import replay_joint_cell
    from dualstar.search.pose_charts import root_cells

    results = {"baseline": [], "joint": []}
    for index, root in enumerate(root_cells(), 1):
        cell = {"rotation_chart": root.rotation_chart, "translation_axis": root.translation_axis,
                "translation_sign": root.translation_sign, "lower": root.lower.tolist(),
                "upper": root.upper.tolist()}
        exact = replay_joint_cell(public_path, cell, v_floor=V_FLOOR, sqrt_bits=192,
                                  expected_input_sha256=input_hash)
        for method, matrix in (("baseline", exact.baseline_edge_lower), ("joint", exact.edge_lower)):
            scale = math.lcm(*(v.denominator for row in matrix for v in row))
            costs = [[int(value * scale) for value in row] for row in matrix]
            competition = assignment_dp(costs, exclude_mapping=incumbent)
            if not competition["feasible"]:
                raise AssertionError("A full N=5 competition assignment must exist")
            results[method].append({"root_id": root.cell_id,
                                    "competition_lower_exact": str(Fraction(competition["integer_cost"], scale)),
                                    "competition_mapping_columns": list(competition["mapping"])})
        if index % 4 == 0:
            print(f"root replay {index}/24", flush=True)
    for records in results.values():
        records.sort(key=lambda row: row["root_id"])
    return {method: {"root_count": len(records),
                     "global_min_exact": str(min(Fraction(row["competition_lower_exact"]) for row in records)),
                     "zero_root_count": sum(Fraction(row["competition_lower_exact"]) == 0 for row in records),
                     "roots": records}
            for method, records in results.items()}


def _worker():
    registration = _registered()
    catalogue = _read(RUN / "cases.json")
    analysis = []
    for case in catalogue["cases"]:
        public_path = ROOT / case["input"]
        input_hash = registration["input_sha256"][case["input"]]
        candidate_results = _candidate_replays(case, public_path, input_hash)
        proposal_records, shifts = _propose_shifts(public_path, case["known_mapping_columns"])
        competition = replay_competition_lower(public_path, case["known_mapping_columns"], shifts,
                                                expected_input_sha256=input_hash, v_floor=V_FLOOR)
        candidate_upper = max(_fraction_from_record(row["replay"]["J_interval"]["upper"])
                              for row in candidate_results
                              if row["mapping_columns"] == case["known_mapping_columns"])
        candidate_feasible = any(row["mapping_columns"] == case["known_mapping_columns"]
                                 and row["replay"]["feasible_upper_bound_proved"]
                                 for row in candidate_results)
        minimum_lower = Fraction(competition["minimum_lower_exact"])
        unique_by_bound = candidate_feasible and competition["positive_count"] == 119 and minimum_lower > candidate_upper
        ambiguity_witnesses = (len({tuple(row["mapping_columns"]) for row in candidate_results}) >= 2 and all(
            row["replay"]["feasible_upper_bound_proved"]
            and _fraction_from_record(row["replay"]["J_interval"]["upper"]) == 0
            for row in candidate_results))
        roots = _root_comparison(public_path, case["known_mapping_columns"], input_hash)
        record = {"case_id": case["case_id"], "input_sha256": input_hash,
                  "candidate_replays": candidate_results, "proposal_diagnostics": proposal_records,
                  "competition_certificate": competition, "candidate_upper_exact": str(candidate_upper),
                  "candidate_feasible": candidate_feasible, "unique_mapping_by_global_bound": unique_by_bound,
                  "two_feasible_zero_cost_mappings": ambiguity_witnesses,
                  "root_bound_comparison": roots,
                  "root_bound_comparison_scope": "exact unsplit 24-root union; not an adaptive search run"}
        analysis.append(record)
        print(f"completed {case['case_id']}: strict_unique={unique_by_bound}, witnesses={ambiguity_witnesses}",
              flush=True)
    checks = {
        "expected_outcomes": all(row[{"ambiguity_witnesses": "two_feasible_zero_cost_mappings",
                                      "strict_gap": "unique_mapping_by_global_bound"}[case["expect"]]]
                                 for case, row in zip(catalogue["cases"], analysis, strict=True)),
        "complete_119_rosters": all(row["competition_certificate"]["permutation_count"] == 119
                                     for row in analysis),
        "all_24_roots_per_method": all(
            row["root_bound_comparison"][method]["root_count"] == 24
            for row in analysis for method in ("baseline", "joint")),
        "generic_bound_improves_on_both_unsplit_root_comparisons": all(
            Fraction(row["competition_certificate"]["minimum_lower_exact"]) >
            max(Fraction(arm["global_min_exact"]) for arm in row["root_bound_comparison"].values())
            for case, row in zip(catalogue["cases"], analysis, strict=True) if case["expect"] == "strict_gap"),
    }
    _write(RUN / "analysis.json", {"status": "PASS" if all(checks.values()) else "HOLD",
                                    "checks": checks, "cases": analysis,
                                    "flags": registration["flags"]})
    print(f"analysis status={('PASS' if all(checks.values()) else 'HOLD')}", flush=True)


def run():
    _registered()
    from dualstar.evaluation.process_supervisor import supervise

    monitor = RUN / "producer_monitor"
    result = supervise([sys.executable, str(Path(__file__).resolve()), "worker"], monitor,
                       wall_time_s=WALL_SECONDS, max_rss_mib=RSS_MIB, cwd=ROOT)
    _write(RUN / "producer_supervisor_receipt.json", result)
    if not result["worker_output_eligible_for_validation"]:
        raise RuntimeError(f"Producer worker ineligible: {result['reason']}")
    files = {}
    for path in sorted(RUN.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Unexpected symlink in run: {path}")
        if path.is_file() and path.name not in {"artifact_manifest.json", "verification.json"}:
            files[str(path.relative_to(RUN))] = _sha(path)
    _write(RUN / "artifact_manifest.json", {"files": files})
    print(f"producer complete in {result['elapsed_s']:.2f}s, sampled RSS {result['sampled_peak_rss_mib']:.1f} MiB",
          flush=True)


def regression():
    registration = _registered()
    with tempfile.TemporaryDirectory(prefix="shuangxing-geometry-regression-") as name:
        isolated = Path(name)
        for source in registration["source_sha256"]:
            target = isolated/source
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(SNAPSHOT/source, target)
        started = time.monotonic()
        env = {**os.environ, "PYTHONPATH": f"{isolated}/dualstar_assoc:{isolated}/scripts:{isolated}/reports"}
        result = subprocess.run([sys.executable, "-m", "pytest", "-q", "-o", "addopts=",
                                 "-p", "no:cacheprovider", "--junitxml", "regression.xml",
                                 "dualstar_assoc/tests", "reports/test_geometry_identifiability_20261121.py"],
                                cwd=isolated, env=env, check=False)
        suites = ET.parse(isolated/"regression.xml").getroot()
        metrics = {key: sum(int(s.get(key, 0)) for s in suites)
                   for key in ("tests", "failures", "errors", "skipped")}
        _write(RUN/"regression.json", {"status": "PASS" if result.returncode == 0 else "FAIL",
                                       **metrics, "seconds": time.monotonic()-started,
                                       "source_config_only": True, "python": sys.executable,
                                       "registration_sha256": _sha(REG)})
        shutil.copyfile(isolated/"regression.xml", RUN/"regression.xml")
        if result.returncode:
            raise RuntimeError("Isolated regression failed")
    _registered()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "worker", "regression"))
    args = parser.parse_args()
    {"prepare": prepare, "run": run, "worker": _worker, "regression": regression}[args.command]()


if __name__ == "__main__":
    main()
