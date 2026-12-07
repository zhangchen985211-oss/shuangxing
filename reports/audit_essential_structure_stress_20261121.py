"""Producer and clean verifier for the artificial 1/16 structure stress test."""

from datetime import datetime
from fractions import Fraction
from pathlib import Path
import shutil
import sys
import tempfile
from zoneinfo import ZoneInfo

from essential_structure_stress_protocol_20261121 import (
    CLAIM_BOUNDARY, DEPENDENCIES, INPUTS, LIMITS, PLAN, PLAN_SHA, REG_REL, ROOT, ROSTER,
    RUN_ID, RUN_REL, SNAPSHOT_REL, SOURCES, SWEEP, V1_REG,
    digest, parent_case, read, verify_hashes, verify_registration, write,
)


RUN = ROOT/RUN_REL
SNAPSHOT = ROOT/SNAPSHOT_REL
REG = ROOT/REG_REL
PRODUCER = "reports/audit_essential_structure_stress_20261121.py"
VERIFIER = "reports/replay_essential_structure_stress_20261121.py"
PRODUCER_FILES = ("analysis.json", "registration.json", "producer_supervisor_receipt.json",
                  "producer_monitor/stdout.log", "producer_monitor/stderr.log", "producer_monitor/terminal.json")


def prepare():
    import numpy
    import scipy
    from essential_structure_bound_20261121 import (
        LP_SECONDS, LP_STEPS, MIN_NUMERIC_EIGENVALUE, MULTIPLIER_BITS, MULTIPLIER_LIMIT,
    )

    if any(path.exists() or path.is_symlink() for path in (RUN, SNAPSHOT, REG)):
        raise FileExistsError("Stress run, snapshot, or registration already exists")
    case = parent_case(ROOT)
    sources = {name: digest(ROOT/name) for name in SOURCES}
    previous_sources = read(ROOT/V1_REG)["source_sha256"]
    if any(sources[name] != previous_sources[name] for name in DEPENDENCIES):
        raise ValueError("Shared source changed after the prior structure run")
    registration = {
        "run_id": RUN_ID, "registered_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "plan_snapshot": {"version": "v1.32", "path": PLAN, "sha256": PLAN_SHA},
        "snapshot": str(SNAPSHOT_REL), "input_sha256": INPUTS, "source_sha256": sources,
        "case": case, "limits": LIMITS,
        "environment": {"python": sys.version, "executable": sys.executable,
                        "numpy": numpy.__version__, "scipy": scipy.__version__},
        "objective": "objective_v1; fixed identity candidate and common variance upper V",
        "proposal": {"method": "bounded float64 exchange LP (HiGHS dual simplex)",
                     "lp_step_limit": LP_STEPS, "lp_step_seconds": LP_SECONDS,
                     "normalized_multiplier_bound": MULTIPLIER_LIMIT, "dyadic_bits": list(MULTIPLIER_BITS),
                     "minimum_normalized_proposal_eigenvalue": MIN_NUMERIC_EIGENVALUE,
                     "proof": "exact Fraction Schur pivots with independent column-major integer Bareiss replay"},
        "scope": "One frozen artificial N5/K3 1/16 stress case; no candidate refit, solver, Dev, calibration, or test input.",
        "claim_boundary": CLAIM_BOUNDARY,
    }
    RUN.mkdir()
    for name, expected in {**sources, **INPUTS}.items():
        target = SNAPSHOT/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/name, target)
        if digest(target) != expected:
            raise ValueError(f"Frozen snapshot differs: {name}")
    write(REG, registration)
    target = SNAPSHOT/RUN_REL/"registration.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(REG, target)
    shutil.copyfile(REG, RUN/"registration.json")
    print(f"registered {RUN_ID}: {len(ROSTER)} complete competitors", flush=True)


def worker():
    from audit_essential_structure_20261121 import _fixed_sweep_candidate, _gram, _terms
    from essential_structure_bound_20261121 import propose

    registration = verify_registration(ROOT)
    case = registration["case"]
    terms, vmax = _terms(case)
    candidate = _fixed_sweep_candidate(case, read(ROOT/f"{SWEEP}/analysis.json"))
    if vmax != Fraction(case["variance_upper_exact"]):
        raise ValueError("Variance cap changed since the original sweep")
    threshold = vmax*Fraction(case["upper_exact"])/2
    rows = []
    for columns in ROSTER:
        result = propose(_gram(terms, columns), threshold)
        rows.append({"mapping_columns": columns, **result})
        print(f"stress {columns}: {result['status']} after {result['lp_iterations']} LPs", flush=True)
    additional = sum(row["certificate"] is not None for row in rows)
    write(RUN/"analysis.json", {
        "status": "COMPLETE", "run_id": RUN_ID, "claim_boundary": CLAIM_BOUNDARY,
        "case": {"candidate": candidate, "half_threshold_exact": str(threshold),
                 "variance_upper_exact": str(vmax), "gram_excluded": 0,
                 "additional_excluded": additional, "competitor_count": len(ROSTER),
                 "residual_mappings": rows},
    })
    print(f"stress 1/16: old Gram 0/119; structure {additional}/119", flush=True)


def _stage(destination):
    registration = verify_registration(ROOT)
    reg_sha = digest(REG)
    frozen = {**registration["source_sha256"], **registration["input_sha256"],
              str(RUN_REL/"registration.json"): reg_sha}
    if digest(RUN/"registration.json") != reg_sha:
        raise ValueError("Registration copy differs")
    for name, expected in frozen.items():
        source, target = SNAPSHOT/name, destination/name
        if digest(source) != expected:
            raise ValueError(f"Snapshot mismatch: {name}")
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
    with tempfile.TemporaryDirectory(prefix="shuangxing-structure-stress-producer-") as tmp:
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
    with tempfile.TemporaryDirectory(prefix="shuangxing-structure-stress-verifier-") as tmp:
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
        raise RuntimeError("Stress verifier did not pass")
    print("clean stress verification PASS", flush=True)


if __name__ == "__main__":
    {"prepare": prepare, "worker": worker, "produce": produce, "verify": verify}[sys.argv[1]]()
