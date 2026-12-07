"""Register, produce, and isolate verification of the artificial-only comparison."""

from datetime import datetime
from fractions import Fraction
from pathlib import Path
import shutil
import sys
import tempfile
from zoneinfo import ZoneInfo

from essential_structure_protocol_20261121 import (
    CLAIM_BOUNDARY, DEPENDENCIES, IDENT_REG, IDENTITY, INPUTS, LIMITS, PLAN, PLAN_SHA,
    Q_BAR, REG_REL, ROOT, RUN_ID, RUN_REL, SNAPSHOT_REL, SOURCES, SWAP_01, T_BAR, V_FLOOR,
    anchor_contract, by_case, candidate_upper, digest, mapping_ids, read, verify_hashes,
    verify_registration, write, SWEEP,
)


RUN = ROOT/RUN_REL
SNAPSHOT = ROOT/SNAPSHOT_REL
REG = ROOT/REG_REL
PRODUCER = "reports/audit_essential_structure_20261121.py"
VERIFIER = "reports/replay_essential_structure_20261121.py"
PRODUCER_FILES = ("analysis.json", "registration.json", "producer_supervisor_receipt.json",
                  "producer_monitor/stdout.log", "producer_monitor/stderr.log", "producer_monitor/terminal.json")


def prepare():
    import numpy
    import scipy
    from essential_structure_bound_20261121 import (
        LP_SECONDS, LP_STEPS, MIN_NUMERIC_EIGENVALUE, MULTIPLIER_BITS, MULTIPLIER_LIMIT,
    )

    if any(path.exists() or path.is_symlink() for path in (RUN, SNAPSHOT, REG)):
        raise FileExistsError("New run, snapshot, and registration required")
    cases = anchor_contract(ROOT)
    sources = {name: digest(ROOT/name) for name in SOURCES}
    previous_sources = read(ROOT/IDENT_REG)["source_sha256"]
    if any(sources[name] != previous_sources[name] for name in DEPENDENCIES):
        raise ValueError("Previously reviewed exact replay dependencies changed")
    registration = {
        "run_id": RUN_ID, "registered_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "plan_snapshot": {"version": "v1.32", "path": PLAN, "sha256": PLAN_SHA},
        "snapshot": str(SNAPSHOT_REL), "input_sha256": INPUTS, "source_sha256": sources,
        "cases": cases, "limits": LIMITS,
        "environment": {"python": sys.version, "executable": sys.executable,
                        "numpy": numpy.__version__, "scipy": scipy.__version__},
        "objective": "objective_v1; fixed-candidate U and common variance upper V, all competitor poses",
        "proposal": {"method": "bounded float64 exchange LP (HiGHS dual simplex)",
                     "lp_step_limit": LP_STEPS, "lp_step_seconds": LP_SECONDS,
                     "normalized_multiplier_bound": MULTIPLIER_LIMIT, "dyadic_bits": list(MULTIPLIER_BITS),
                     "minimum_normalized_proposal_eigenvalue": MIN_NUMERIC_EIGENVALUE,
                     "proof": "exact Fraction Schur pivots with independently rebuilt integer Bareiss replay"},
        "pre_registration_trial": {"case_id": "perturb_06", "scope": "first six archived non-exclusions in order",
                                   "mappings": cases["target"]["gram_unexcluded_mappings"][:6],
                                   "accepted_by_producer": 6, "included_in_full_roster": True},
        "scope": "Artificial N5 cases only; no candidate refit, no association solver, no Dev/calibration/test inputs.",
        "claim_boundary": CLAIM_BOUNDARY,
    }
    RUN.mkdir()
    for name, expected in {**sources, **INPUTS, PLAN: PLAN_SHA}.items():
        target = SNAPSHOT/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/name, target)
        if digest(target) != expected:
            raise ValueError(f"Frozen snapshot copy differed: {name}")
    write(REG, registration)
    copy = SNAPSHOT/RUN_REL/"registration.json"
    copy.parent.mkdir(parents=True, exist_ok=True)
    for target in (RUN/"registration.json", copy):
        shutil.copyfile(REG, target)
    print(f"registered {RUN_ID}: {len(cases['target']['gram_unexcluded_mappings'])} residual mappings", flush=True)


def _fixed_replay(case, columns):
    from dualstar.evaluation.exact_candidate_replay import replay_candidate

    return replay_candidate(ROOT/case["input"], mapping_ids(columns), Q_BAR, T_BAR, v_floor=V_FLOOR,
                            expected_input_sha256=case["input_sha256"])


def _terms(case):
    from dualstar.evaluation.exact_bound_replay import _read_raw_scene
    from dualstar.evaluation.exact_candidate_replay import _raw_vectors
    from exact_mapping_gap_20261121 import _gram_term

    public = ROOT/case["input"]
    scene = _read_raw_scene(public, sqrt_bits=192)
    if (scene["input_sha256"] != case["input_sha256"] or scene["n"] != 5 or scene["k"] != case["k"]
            or scene["ids_a"] != list(range(10,15)) or scene["ids_b"] != list(range(100,105))):
        raise ValueError("Unexpected case bytes or scene dimensions")
    sigma, = {s for camera in ("sigma_a", "sigma_b") for epoch in scene[camera] for s in epoch}
    if sigma <= 0:
        raise ValueError("Expected a positive common angular standard deviation")
    vmax = max(2*sigma*sigma, Fraction.from_float(V_FLOOR))
    observed = _raw_vectors(public, scene)
    return ([[[_gram_term(observed[e, "A", i], observed[e, "B", j])
               for j in scene["ids_b"]] for i in scene["ids_a"]] for e in range(scene["k"])], vmax)


def _gram(terms, columns):
    selected = [epoch[i][j] for epoch in terms for i,j in enumerate(columns)]
    return [[sum(term[max(r,c)][min(r,c)] for term in selected) for c in range(9)] for r in range(9)]


def _fixed_sweep_candidate(case, previous):
    replay = _fixed_replay(case, IDENTITY)
    if (candidate_upper(replay) != Fraction(case["upper_exact"])
            or replay != by_case(previous, case["case_id"])["candidate"]):
        raise ValueError("Replayed candidate does not match the old fixed candidate")
    return replay


def worker():
    from essential_structure_bound_20261121 import propose

    registration = verify_registration(ROOT)
    cases = registration["cases"]
    target, unique, ambiguous = (cases[name] for name in ("target", "unique_control", "ambiguity_control"))
    previous = read(ROOT/f"{SWEEP}/analysis.json")
    target_candidate = _fixed_sweep_candidate(target, previous)
    unique_candidate = _fixed_sweep_candidate(unique, previous)
    ambiguity_witnesses = [_fixed_replay(ambiguous, columns) for columns in ambiguous["witness_columns"]]
    if any(candidate_upper(replay) != 0 for replay in ambiguity_witnesses):
        raise ValueError("Missing two feasible zero-objective control witnesses")
    terms, vmax = _terms(target)
    if vmax != Fraction(target["variance_upper_exact"]):
        raise ValueError("Variance upper bound does not match the target's prior bound")
    threshold = vmax*candidate_upper(target_candidate)/2
    rows = []
    for columns in target["gram_unexcluded_mappings"]:
        result = propose(_gram(terms, columns), threshold)
        rows.append({"mapping_columns": columns, **result})
        print(f"target {columns}: {result['status']} after {result['lp_iterations']} LPs", flush=True)
    amb_terms, _ = _terms(ambiguous)
    amb_result = propose(_gram(amb_terms, SWAP_01), Fraction(0))
    if amb_result["certificate"] is not None:
        raise ArithmeticError("An exact positive gap cannot coexist with a zero-objective witness")
    additional = sum(row["certificate"] is not None for row in rows)
    write(RUN/"analysis.json", {
        "status": "COMPLETE", "run_id": RUN_ID, "claim_boundary": CLAIM_BOUNDARY,
        "target": {"candidate": target_candidate, "half_threshold_exact": str(threshold),
                   "gram_excluded": target["gram_excluded"], "additional_excluded": additional,
                   "residual_mappings": rows},
        "unique_control": {"candidate": unique_candidate, "gram_excluded": unique["gram_excluded"]},
        "ambiguity_control": {"witnesses": ambiguity_witnesses,
                              "competing_mapping": {"mapping_columns": SWAP_01, **amb_result}},
    })
    print(f"target: Gram {target['gram_excluded']}/119; structure +{additional}/{len(rows)}; "
          f"zero-cost swap: {amb_result['status']}", flush=True)


def _frozen_stage(destination):
    registration = verify_registration(ROOT)
    reg_sha = digest(REG)
    frozen = {**registration["input_sha256"], **registration["source_sha256"], PLAN: PLAN_SHA,
              str(RUN_REL/"registration.json"): reg_sha}
    if reg_sha != digest(RUN/"registration.json"):
        raise ValueError("Published registration and run registration differ")
    # Copy only manifest paths, not the workspace or incidental run outputs.
    for name, expected in frozen.items():
        source, target = SNAPSHOT/name, destination/name
        if digest(source) != expected:
            raise ValueError(f"Snapshot differs from the run registration: {name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    verify_hashes(destination, frozen)


def _supervise(staged, name, script, extra):
    from dualstar.evaluation.process_supervisor import supervise

    bootstrap = ("import runpy,sys; sys.path[:0] = ['dualstar_assoc','reports']; "
                 f"runpy.run_path({script!r},run_name='__main__')")
    receipt = supervise([sys.executable, "-I", "-B", "-c", bootstrap, *extra], RUN/f"{name}_monitor",
                        wall_time_s=LIMITS[f"{name}_wall_seconds"], max_rss_mib=LIMITS["sampled_rss_mib"], cwd=staged)
    write(RUN/f"{name}_supervisor_receipt.json", receipt)
    if not receipt["worker_output_eligible_for_validation"]:
        raise RuntimeError(f"{name} ineligible: {receipt['reason']}")
    print(f"{name} eligible in {receipt['elapsed_s']:.2f}s", flush=True)
    return receipt


def produce():
    with tempfile.TemporaryDirectory(prefix="shuangxing-structure-producer-") as tmp:
        staged = Path(tmp)
        _frozen_stage(staged)
        _supervise(staged, "producer", PRODUCER, ["worker"])
        write(RUN/"analysis.json", read(staged/RUN_REL/"analysis.json"))
    write(RUN/"artifact_manifest.json", {"files": {name: digest(RUN/name) for name in PRODUCER_FILES}})


def verify():
    manifest = read(RUN/"artifact_manifest.json")["files"]
    if set(manifest) != set(PRODUCER_FILES):
        raise ValueError("Incomplete production manifest")
    verify_hashes(RUN, manifest)
    with tempfile.TemporaryDirectory(prefix="shuangxing-structure-verifier-") as tmp:
        staged = Path(tmp)
        _frozen_stage(staged)
        shutil.copyfile(RUN/"analysis.json", staged/RUN_REL/"analysis.json")
        verify_hashes(staged/RUN_REL, {"analysis.json": manifest["analysis.json"]})
        receipt = _supervise(staged, "verifier", VERIFIER, [])
        independent = read(staged/RUN_REL/"independent_verification.json")
        write(RUN/"independent_verification.json", independent)
    verify_hashes(RUN, manifest)
    write(RUN/"verification.json", {
        "status": independent["status"], "checks": independent["checks"], "clean_frozen_snapshot": True,
        "elapsed_s": receipt["elapsed_s"], "sampled_peak_rss_mib": receipt["sampled_peak_rss_mib"],
        "independent_verification_sha256": digest(RUN/"independent_verification.json"),
        "producer_manifest_sha256": digest(RUN/"artifact_manifest.json"),
        "verifier_terminal_sha256": digest(RUN/"verifier_monitor/terminal.json"),
    })
    if independent["status"] != "PASS":
        raise RuntimeError("The independent mathematical replay did not pass")
    print("clean essential-matrix verification PASS", flush=True)


if __name__ == "__main__":
    {"prepare": prepare, "worker": worker, "produce": produce, "verify": verify}[sys.argv[1]]()
