"""Refine one registered artificial identity pose, then recheck frozen certificates."""

from datetime import datetime
from fractions import Fraction
from pathlib import Path
import json
import shutil
import sys
import tempfile
from zoneinfo import ZoneInfo

import numpy as np

from essential_structure_pose_protocol_20261121_v2 import (
    CLAIM_BOUNDARY, DEPENDENCIES, FAILED_RECEIPT, FAILED_REG, IDENTITY, INPUTS, LIMITS, PLAN, PLAN_SHA, REG_REL,
    ROOT, RUN_ID, RUN_REL, SNAPSHOT_REL, SOURCES, STRESS, STRESS_REG, V_FLOOR,
    case_contract, digest, mapping_ids, read, verify_hashes, verify_registration, write,
)


RUN = ROOT/RUN_REL
SNAPSHOT = ROOT/SNAPSHOT_REL
REG = ROOT/REG_REL
PRODUCER = "reports/audit_essential_structure_pose_20261121_v2.py"
VERIFIER = "reports/replay_essential_structure_pose_20261121_v2.py"
PRODUCER_FILES = ("analysis.json", "registration.json", "producer_supervisor_receipt.json",
                  "producer_monitor/stdout.log", "producer_monitor/stderr.log", "producer_monitor/terminal.json")


def _observations(case):
    from dualstar.geometry.essential import tangent_basis, unit_vector
    from dualstar.geometry.objective import PairedObservations

    rows = [json.loads(line) for line in (ROOT/case["input"]).read_text(encoding="utf-8").splitlines()]
    if len(rows) != 30:
        raise ValueError("Expected the fixed complete N5/K3 public observations")
    by_key = {(row["epoch"], row["camera"], row["tracklet"]): row for row in rows}
    a, b, sa, sb = [], [], [], []
    for epoch in range(3):
        for i in range(5):
            ra = by_key[(epoch, "A", 10+i)]
            rb = by_key[(epoch, "B", 100+i)]
            a.append(ra["bearing"])
            b.append(rb["bearing"])
            sa.append(ra["sigma_rad"])
            sb.append(rb["sigma_rad"])
    a, b = unit_vector(np.asarray(a)), unit_vector(np.asarray(b))
    sa, sb = np.asarray(sa, dtype=float), np.asarray(sb, dtype=float)
    if not np.all(sa == sb[0]) or not np.all(sb == sb[0]) or sa[0] != sb[0]:
        raise ValueError("objective_v1 requires common angular sigma")
    return PairedObservations(a, b, sa, sb, tangent_basis(a), tangent_basis(b), tuple(IDENTITY))


def _candidate(case, q, t):
    from dualstar.evaluation.exact_candidate_replay import replay_candidate

    return replay_candidate(ROOT/case["input"], mapping_ids(IDENTITY), q, t, v_floor=V_FLOOR,
                            expected_input_sha256=case["input_sha256"])


def prepare():
    import scipy
    if any(path.exists() or path.is_symlink() for path in (RUN, SNAPSHOT, REG)):
        raise FileExistsError("Pose-refit run, snapshot, or registration already exists")
    case = case_contract(ROOT)
    sources = {name: digest(ROOT/name) for name in SOURCES}
    prior_sources = read(ROOT/STRESS_REG)["source_sha256"]
    if any(sources[name] != prior_sources[name] for name in DEPENDENCIES
           if name in prior_sources):
        raise ValueError("Shared exact-bound source changed since stress test")
    registration = {
        "run_id": RUN_ID, "registered_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "plan_snapshot": {"version": "v1.32", "path": PLAN, "sha256": PLAN_SHA},
        "snapshot": str(SNAPSHOT_REL), "input_sha256": INPUTS, "source_sha256": sources,
        "case": case, "limits": LIMITS,
        "failed_prior_attempt": {"registration": FAILED_REG, "producer_receipt": FAILED_RECEIPT,
                                 "reason": "NumPy boolean was not JSON serializable at analysis publication",
                                 "usable_results_published": False},
        "environment": {"python": sys.version, "executable": sys.executable,
                        "numpy": np.__version__, "scipy": scipy.__version__},
        "objective": "objective_v1; identity mapping fixed across all three epochs",
        "procedure": "one local pose refinement from the archived fixed pose; exact replay selects the better feasible U",
        "scope": "Artificial perturb_07 only; fixed mapping pose refinement, followed by exact threshold/certificate replay.",
        "claim_boundary": CLAIM_BOUNDARY,
    }
    RUN.mkdir()
    for name, expected in {**sources, **INPUTS}.items():
        target = SNAPSHOT/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/name, target)
        if digest(target) != expected:
            raise ValueError(f"Snapshot mismatch: {name}")
    write(REG, registration)
    target = SNAPSHOT/RUN_REL/"registration.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(REG, target)
    shutil.copyfile(REG, RUN/"registration.json")
    print(f"registered {RUN_ID}: identity mapping frozen; 48 prior unresolved", flush=True)


def worker():
    from dualstar.geometry.refinement import refine_pose
    from dualstar.geometry.essential import quaternion_from_rotation

    registration = verify_registration(ROOT)
    case = registration["case"]
    original = _candidate(case, case["initial_q_bar"], case["initial_t_bar"])
    if not original["feasible_upper_bound_proved"] or Fraction(int(original["J_interval"]["upper"]["numerator"]),
                int(original["J_interval"]["upper"]["denominator"])) != Fraction(case["initial_upper_exact"]):
        raise ValueError("Original fixed-pose upper bound changed")
    fitted = refine_pose(_observations(case), np.eye(3), np.array([1.,0.,0.]),
                         v_floor=V_FLOOR, max_nfev=LIMITS["max_nfev"], source="artificial_fixed_mapping_refit")
    q_fit = quaternion_from_rotation(fitted.rotation).tolist()
    t_fit = fitted.translation.tolist()
    refined = _candidate(case, q_fit, t_fit)
    old_upper = Fraction(case["initial_upper_exact"])
    new_upper = Fraction(int(refined["J_interval"]["upper"]["numerator"]),
                         int(refined["J_interval"]["upper"]["denominator"]))
    improved = refined["feasible_upper_bound_proved"] and new_upper < old_upper
    selected_name, selected = ("refined", refined) if improved else ("original", original)
    selected_upper = new_upper if selected_name == "refined" else old_upper
    bound_updates = []
    additional = 0
    if selected_name == "refined":
        from essential_structure_bound_20261121 import check_certificate, propose
        from audit_essential_structure_20261121 import _gram, _terms
        terms, vmax = _terms(case)
        if vmax != Fraction(case["variance_upper_exact"]):
            raise ValueError("Frozen variance bound changed")
        threshold = vmax*selected_upper/2
        prior = read(ROOT/f"{STRESS}/analysis.json")["case"]["residual_mappings"]
        prior_rows = {tuple(row["mapping_columns"]): row for row in prior}
        old_residual = {tuple(mapping) for mapping in case["previous_unresolved_mappings"]}
        for columns in case["roster"]:
            key = tuple(columns)
            if key in old_residual:
                result = propose(_gram(terms, columns), threshold)
            else:
                row = prior_rows[key]
                if row["certificate"] is None:
                    raise ValueError("Prior excluded mapping lacks an exact certificate")
                valid = check_certificate(_gram(terms, columns), threshold,
                                          row["certificate"]["multiplier_numerators"],
                                          row["certificate"]["multiplier_bits"])
                if not valid:
                    raise ArithmeticError("Lowering the threshold cannot invalidate a prior proof")
                result = {"certificate": row["certificate"], "status": "inherited_exact_pd",
                          "lp_iterations": 0}
            bound_updates.append({"mapping_columns": columns, **result})
        additional = sum(row["certificate"] is not None for row in bound_updates)
    write(RUN/"analysis.json", {
        "status": "COMPLETE", "run_id": RUN_ID, "claim_boundary": CLAIM_BOUNDARY,
        "pose_fit": {"success": fitted.success, "message": fitted.message, "nfev": fitted.nfev,
                     "numeric_feasible": fitted.feasible, "numeric_objective": fitted.objective.J if fitted.objective else None,
                     "source": fitted.source, "diagnostics": fitted.diagnostics,
                     "q_bar": q_fit, "t_bar": t_fit, "refined_exact_replay": refined},
        "selected": {"pose_source": selected_name, "candidate": selected,
                     "upper_exact": str(selected_upper), "upper_improved": selected_name == "refined"},
        "bound_recheck": {"ran": selected_name == "refined",
                          "half_threshold_exact": str(Fraction(case["variance_upper_exact"])*selected_upper/2)
                          if selected_name == "refined" else None,
                          "structure_excluded": additional if selected_name == "refined" else 71,
                          "prior_unresolved": len(case["previous_unresolved_mappings"]),
                          "mappings": bound_updates},
    })
    print(f"pose result: U {float(old_upper):.9g} -> {float(selected_upper):.9g}; "
          f"depth={selected['positive_depth_proved']}; bound recheck={selected_name == 'refined'} "
          f"({additional if improved else 71}/119)", flush=True)


def _stage(destination):
    registration = verify_registration(ROOT)
    reg_sha = digest(REG)
    frozen = {**registration["source_sha256"], **registration["input_sha256"],
              str(RUN_REL/"registration.json"): reg_sha}
    if digest(RUN/"registration.json") != reg_sha:
        raise ValueError("Registration copies differ")
    for name, expected in frozen.items():
        source, target = SNAPSHOT/name, destination/name
        if digest(source) != expected:
            raise ValueError(f"Snapshot hash mismatch: {name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    verify_hashes(destination, frozen)


def _supervise(staged, name, script, args):
    from dualstar.evaluation.process_supervisor import supervise

    bootstrap = ("import runpy,sys; sys.path[:0] = ['dualstar_assoc','reports']; "
                 f"runpy.run_path({script!r},run_name='__main__')")
    result = supervise([sys.executable, "-I", "-B", "-c", bootstrap, *args],
                       RUN/f"{name}_monitor", wall_time_s=LIMITS[f"{name}_wall_seconds"],
                       max_rss_mib=LIMITS["sampled_rss_mib"], cwd=staged)
    write(RUN/f"{name}_supervisor_receipt.json", result)
    if not result["worker_output_eligible_for_validation"]:
        raise RuntimeError(f"{name} ineligible: {result['reason']}")
    return result


def produce():
    with tempfile.TemporaryDirectory(prefix="shuangxing-structure-pose-producer-") as tmp:
        staged = Path(tmp)
        _stage(staged)
        _supervise(staged, "producer", PRODUCER, ["worker"])
        write(RUN/"analysis.json", read(staged/RUN_REL/"analysis.json"))
    write(RUN/"artifact_manifest.json", {"files": {name: digest(RUN/name) for name in PRODUCER_FILES}})


def verify():
    manifest = read(RUN/"artifact_manifest.json")["files"]
    if set(manifest) != set(PRODUCER_FILES):
        raise ValueError("Incomplete producer manifest")
    verify_hashes(RUN, manifest)
    with tempfile.TemporaryDirectory(prefix="shuangxing-structure-pose-verifier-") as tmp:
        staged = Path(tmp)
        _stage(staged)
        shutil.copyfile(RUN/"analysis.json", staged/RUN_REL/"analysis.json")
        verify_hashes(staged/RUN_REL, {"analysis.json": manifest["analysis.json"]})
        result = _supervise(staged, "verifier", VERIFIER, [])
        independent = read(staged/RUN_REL/"independent_verification.json")
        write(RUN/"independent_verification.json", independent)
    verify_hashes(RUN, manifest)
    write(RUN/"verification.json", {
        "status": independent["status"], "checks": independent["checks"], "clean_frozen_snapshot": True,
        "elapsed_s": result["elapsed_s"], "sampled_peak_rss_mib": result["sampled_peak_rss_mib"],
        "independent_verification_sha256": digest(RUN/"independent_verification.json"),
        "producer_manifest_sha256": digest(RUN/"artifact_manifest.json"),
        "verifier_terminal_sha256": digest(RUN/"verifier_monitor/terminal.json"),
    })
    if independent["status"] != "PASS":
        raise RuntimeError("Pose-refit verifier did not pass")
    print("clean pose-refit verification PASS", flush=True)


if __name__ == "__main__":
    {"prepare": prepare, "worker": worker, "produce": produce, "verify": verify}[sys.argv[1]]()
