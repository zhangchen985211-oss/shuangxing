"""Registered fixed-pose perturbation sweep for an artificial N5/K3 scene."""

from __future__ import annotations

from datetime import datetime
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
from zoneinfo import ZoneInfo

from audit_geometry_identifiability_20261121 import (
    Q_BAR, ROOT, RUN as V1_RUN, RUN_ID as V1_RUN_ID, SNAPSHOT as V1_SNAPSHOT,
    T_BAR, V_FLOOR, _propose_shifts, _rows as _base_rows, _scaled_ray,
)
from exact_mapping_gap_20261121 import (
    SHIFT_BITS, _gram_term, _positive_shift, replay_competition_lower,
)


RUN_ID = "20261121_geometry_noise_sweep_v1"
RUN = ROOT/"runs"/RUN_ID
REG = ROOT/"reports"/f"{RUN_ID}_registration.json"
SNAPSHOT = ROOT/"reports/reproducibility"/RUN_ID
V1_REG = ROOT/"reports"/f"{V1_RUN_ID}_registration.json"
SPEC = "reports/几何下界固定位姿扰动扫描规格_20261121.md"
PLAN = "技术实施方案_从零实现_完整版_20261117.md"
LOCAL_SOURCES = (
    "reports/audit_geometry_noise_sweep_20261121.py",
    "reports/replay_geometry_noise_sweep_20261121.py",
    "reports/test_geometry_noise_sweep_20261121.py",
    "reports/run_geometry_noise_sweep_20261121_screen.sh",
    SPEC,
)
AMPLITUDES = (Fraction(0), Fraction(1, 4096), Fraction(1, 1024), Fraction(1, 512),
              Fraction(1, 256), Fraction(1, 128), Fraction(1, 64), Fraction(1, 16))
WALL_SECONDS = 60.
RSS_MIB = 2048.
IDENTITY = list(range(5))


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write(path, payload):
    path = Path(path)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")


def _registered():
    registration = _read(REG)
    if _sha(SNAPSHOT/"registration.json") != _sha(REG):
        raise ValueError("Working registration differs from frozen snapshot")
    for name, digest in registration["source_sha256"].items():
        if _sha(ROOT/name) != digest:
            raise ValueError(f"Registered source changed: {name}")
    for name, digest in registration["input_sha256"].items():
        if _sha(ROOT/name) != digest:
            raise ValueError(f"Registered input changed: {name}")
    return registration


def _source_manifest():
    v1_registration = _read(V1_REG)
    for name, digest in v1_registration["source_sha256"].items():
        if _sha(V1_SNAPSHOT/name) != digest:
            raise ValueError(f"The v1 diagnostic snapshot is damaged: {name}")
    sources = dict(v1_registration["source_sha256"])
    sources.update({name: _sha(ROOT/name) for name in LOCAL_SOURCES})
    return sources


def _rows(amplitude):
    result = _base_rows("generic_unique_exact_k3", 3)
    row, = (r for r in result if (r["epoch"], r["camera"], r["tracklet"]) == (1, "B", 102))
    row["bearing"] = _scaled_ray([19/16, 1 + float(amplitude), 49/8])
    return result


def prepare():
    if any(path.exists() for path in (RUN, REG, SNAPSHOT)):
        raise FileExistsError("Run, registration or snapshot already exists")
    v1_registration = _read(V1_REG)
    v1_analysis = _read(V1_RUN/"analysis.json")
    if v1_analysis["status"] != "PASS" or _read(V1_RUN/"verification.json")["status"] != "PASS":
        raise ValueError("The preceding registered diagnostic did not pass")
    if "v1.32" not in (ROOT/PLAN).read_text(encoding="utf-8"):
        raise ValueError("Expected main plan v1.32")
    RUN.mkdir()
    (RUN/"public").mkdir()
    cases = []
    inputs = {}
    for index, amplitude in enumerate(AMPLITUDES):
        case_id = f"perturb_{index:02d}"
        relative = f"runs/{RUN_ID}/public/{case_id}.jsonl"
        target = ROOT/relative
        with target.open("x", encoding="utf-8") as handle:
            for row in _rows(amplitude):
                handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False)+"\n")
        inputs[relative] = _sha(target)
        cases.append({"case_id": case_id, "input": relative, "amplitude_exact": str(amplitude),
                      "mapping_columns": IDENTITY})
    cases_path = RUN/"cases.json"
    _write(cases_path, {"cases": cases, "q_bar": Q_BAR, "t_bar": T_BAR, "v_floor": V_FLOOR,
                        "sigma_rad": .001})
    inputs[f"runs/{RUN_ID}/cases.json"] = _sha(cases_path)
    anchors = [v1_registration["input_sha256"][f"runs/{V1_RUN_ID}/public/{name}.jsonl"]
               for name in ("generic_exact_k3", "generic_weak_perturb_k3")]
    if [inputs[case["input"]] for case in cases[:2]] != anchors:
        raise ValueError("The zero and weak endpoints must reproduce both registered input hashes")
    sources = _source_manifest()
    registration = {
        "run_id": RUN_ID, "registered_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "source_sha256": sources, "input_sha256": inputs,
        "snapshot": str(SNAPSHOT.relative_to(ROOT)), "plan_version": "v1.32",
        "plan_snapshot": {"path": PLAN, "sha256": _sha(ROOT/PLAN)},
        "parent_registration_sha256": _sha(V1_REG),
        "parent_analysis_sha256": _sha(V1_RUN/"analysis.json"),
        "zero_and_weak_anchor_input_sha256": anchors,
        "amplitudes_exact": [str(value) for value in AMPLITUDES],
        "fixed_pose": {"q_bar": Q_BAR, "t_bar": T_BAR}, "v_floor": V_FLOOR,
        "proposal": {"shift_bits": SHIFT_BITS, "same_rule_as_parent": True,
                     "proposer_noncertifying": "numpy eigvalsh"},
        "threshold_control": "Test exact positive definiteness of G - (V*U/2) I per competitor",
        "limits": {"wall_seconds_per_phase": WALL_SECONDS, "sampled_rss_mib": RSS_MIB,
                   "single_thread": True},
        "scope": "Eight generated N5/K3 inputs; one fixed pose and one altered B bearing coordinate; no solver search or external data.",
        "acceptance": ["all eight candidate upper bounds pass exact positive-depth replay",
                       "all 119 competing mappings per input are replayed by exact rational arithmetic",
                       "independent Bareiss verifier recomputes each lower bound and strict-gap count",
                       "no monotonicity, robustness, identity confirmation or generalization assumption"],
    }
    SNAPSHOT.mkdir(parents=True)
    for name, digest in sources.items():
        target = SNAPSHOT/name
        target.parent.mkdir(parents=True, exist_ok=True)
        if name in v1_registration["source_sha256"]:
            shutil.copyfile(V1_SNAPSHOT/name, target)
        else:
            shutil.copyfile(ROOT/name, target)
        if _sha(target) != digest:
            raise ValueError(f"Snapshot copy hash mismatch: {name}")
    for name in inputs:
        target = SNAPSHOT/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/name, target)
    target = SNAPSHOT/PLAN
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT/PLAN, target)
    _write(RUN/"registration.json", registration)
    _write(SNAPSHOT/"registration.json", registration)
    _write(REG, registration)
    print(f"registered {len(cases)} perturbation levels", flush=True)


def _fraction_record(interval):
    item = interval["upper"]
    return Fraction(int(item["numerator"]), int(item["denominator"]))


def _threshold_map(public, certificate, upper):
    from dualstar.evaluation.exact_bound_replay import _read_raw_scene
    from dualstar.evaluation.exact_candidate_replay import _raw_vectors

    scene = _read_raw_scene(public, sqrt_bits=192)
    if scene["input_sha256"] != certificate["input_sha256"]:
        raise ValueError("Input changed before threshold test")
    raw = _raw_vectors(public, scene)
    terms = [[[_gram_term(raw[e, "A", i], raw[e, "B", j]) for j in scene["ids_b"]]
              for i in scene["ids_a"]] for e in range(3)]
    shift = Fraction(certificate["variance_upper_exact"])*upper/2
    return [_positive_shift([terms[e][i][j] for e in range(3) for i, j in enumerate(row["mapping_columns"])], shift)
            for row in certificate["competitors"]]


def _worker():
    from dualstar.evaluation.exact_candidate_replay import replay_candidate

    registration = _registered()
    catalogue = _read(RUN/"cases.json")
    results = []
    for case in catalogue["cases"]:
        public = ROOT/case["input"]
        digest = registration["input_sha256"][case["input"]]
        candidate = replay_candidate(public, [[10+i,100+i] for i in range(5)], catalogue["q_bar"],
                                     catalogue["t_bar"], v_floor=catalogue["v_floor"],
                                     expected_input_sha256=digest)
        proposal, shifts = _propose_shifts(public, case["mapping_columns"])
        competition = replay_competition_lower(public, case["mapping_columns"], shifts,
                                                expected_input_sha256=digest, v_floor=catalogue["v_floor"])
        upper = _fraction_record(candidate["J_interval"])
        rows = competition["competitors"]
        excluded = sum(Fraction(row["lower_exact"]) > upper for row in rows)
        threshold = _threshold_map(public, competition, upper)
        minimum = Fraction(competition["minimum_lower_exact"])
        results.append({"case_id": case["case_id"], "input_sha256": digest,
                        "amplitude_exact": case["amplitude_exact"], "candidate": candidate,
                        "proposal_diagnostics": proposal, "competition_certificate": competition,
                        "candidate_upper_exact": str(upper), "minimum_wrong_lower_exact": str(minimum),
                        "gap_lower_exact": str(minimum-upper), "excluded_count": excluded,
                        "threshold_pass_by_mapping_order": threshold, "threshold_pass_count": sum(threshold),
                        "candidate_feasible": candidate["feasible_upper_bound_proved"]})
        print(f"{case['case_id']} amp={case['amplitude_exact']} U={float(upper):.9g} "
              f"L={float(minimum):.9g} quarter={excluded}/119 threshold={sum(threshold)}/119", flush=True)
    checks = {"eight_cases": len(results) == 8,
              "all_candidate_depths_proved": all(row["candidate_feasible"] for row in results),
              "all_competitor_rosters_complete": all(row["competition_certificate"]["permutation_count"] == 119
                                                     for row in results),
              "threshold_dominates_quarter_shift": all(row["threshold_pass_count"] >= row["excluded_count"]
                                                       for row in results)}
    _write(RUN/"analysis.json", {"status": "PASS" if all(checks.values()) else "HOLD",
                                  "checks": checks, "cases": results,
                                  "claim_boundary": "A failed strict gap is inconclusive, never proof of ambiguity."})


def run():
    _registered()
    from dualstar.evaluation.process_supervisor import supervise

    receipt = supervise([sys.executable, str(Path(__file__).resolve()), "worker"], RUN/"producer_monitor",
                        wall_time_s=WALL_SECONDS, max_rss_mib=RSS_MIB, cwd=ROOT)
    _write(RUN/"producer_supervisor_receipt.json", receipt)
    if not receipt["worker_output_eligible_for_validation"]:
        raise RuntimeError(f"Producer ineligible: {receipt['reason']}")
    files = {str(path.relative_to(RUN)): _sha(path) for path in sorted(RUN.rglob("*"))
             if path.is_file() and path.name not in {"artifact_manifest.json", "verification.json"}}
    _write(RUN/"artifact_manifest.json", {"files": files})
    print(f"sweep producer complete in {receipt['elapsed_s']:.2f}s", flush=True)


def verify():
    registration = _registered()
    frozen = {**registration["source_sha256"], **registration["input_sha256"],
              PLAN: registration["plan_snapshot"]["sha256"]}
    for name, digest in frozen.items():
        if _sha(SNAPSHOT/name) != digest:
            raise ValueError(f"Frozen sweep file mismatch: {name}")
    if _sha(RUN/"registration.json") != _sha(REG):
        raise ValueError("Run registration differs")
    manifest = _read(RUN/"artifact_manifest.json")["files"]
    for name, digest in manifest.items():
        if _sha(RUN/name) != digest:
            raise ValueError(f"Producer artifact mismatch: {name}")
    from dualstar.evaluation.process_supervisor import supervise

    monitor = RUN/"verifier_monitor"
    with tempfile.TemporaryDirectory(prefix="shuangxing-geometry-sweep-") as temp:
        staged = Path(temp)/"root"
        shutil.copytree(SNAPSHOT, staged)
        staged_run = staged/RUN.relative_to(ROOT)
        for name in ("registration.json", "analysis.json"):
            shutil.copyfile(RUN/name, staged_run/name)
        bootstrap = ("import runpy,sys; sys.path[:0] = ['dualstar_assoc','reports']; "
                     "runpy.run_path('reports/replay_geometry_noise_sweep_20261121.py',run_name='__main__')")
        receipt = supervise([sys.executable, "-I", "-B", "-c", bootstrap], monitor,
                            wall_time_s=WALL_SECONDS, max_rss_mib=RSS_MIB, cwd=staged)
        _write(RUN/"verifier_supervisor_receipt.json", receipt)
        if not receipt["worker_output_eligible_for_validation"]:
            raise RuntimeError(f"Sweep verifier ineligible: {receipt['reason']}")
        verification = _read(staged_run/"independent_verification.json")
        _write(RUN/"independent_verification.json", verification)
    _write(RUN/"verification.json", {"status": verification["status"], "checks": verification["checks"],
                                      "clean_frozen_snapshot": True,
                                      "elapsed_s": receipt["elapsed_s"],
                                      "sampled_peak_rss_mib": receipt["sampled_peak_rss_mib"],
                                      "independent_verification_sha256": _sha(RUN/"independent_verification.json"),
                                      "producer_manifest_sha256": _sha(RUN/"artifact_manifest.json"),
                                      "verifier_terminal_sha256": _sha(monitor/"terminal.json")})
    print(f"clean sweep verification {verification['status']} in {receipt['elapsed_s']:.2f}s", flush=True)
    if verification["status"] != "PASS":
        raise RuntimeError("The registered perturbation sweep did not pass")


def main():
    command = sys.argv[1]
    if command == "prepare":
        prepare()
    elif command == "worker":
        _worker()
    elif command == "run":
        run()
    elif command == "verify":
        verify()
    else:
        raise ValueError("Unknown command")


if __name__ == "__main__":
    main()
