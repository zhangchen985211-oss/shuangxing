"""Frozen local proposal comparison; reuse v1 geometry without its runner."""

import argparse
from datetime import datetime
from fractions import Fraction as F
from math import pi
from pathlib import Path
import sys
import tempfile
from zoneinfo import ZoneInfo

import audit_f16_wedge_proposal_20261121 as base


ROOT = Path(__file__).resolve().parents[1]
RUN = Path("runs/20261121_f16_wedge_proposal_v2")
REG = Path("reports") / f"{RUN.name}_registration.json"
SNAPSHOT = Path("reports/reproducibility") / RUN.name
INPUT = RUN / "public/cases.jsonl"
SCRIPT = "reports/audit_f16_wedge_proposal_20261121_v2.py"
TEST = "reports/test_f16_wedge_proposal_20261121_v2.py"
OLD_LOG = "runs/logs/20261121_f16_wedge_proposal_v1_screen.log"
OLD_INPUT = str(base.RUN / "public/cases.jsonl")
INPUT_SHA = "6aee71ee87e88b103c39a07eaa08fdc0f7c0f44282bcd85bfc71687bd47957a9"
PARENTS = {
    base.PLAN: base.PLAN_SHA, base.PAPER: base.PAPER_SHA,
    base.F16_LOCAL: base.F16_LOCAL_SHA, base.REPLAY: base.REPLAY_SHA, **base.PRIOR,
    base.SCRIPT: "d1f263a073aa844203eb930af2226f8c4760b9d2b42c6542e844759c6cc40a95",
    str(base.REG): "1d16af26be466f7d89beecfde89e4c19c5decaa1472bc144870376335aa54bbd",
    OLD_LOG: "04ca75e9502101241caa34d3a25b34c8d6b76d0ef7af426b6db57ac7267bdb2e",
    OLD_LOG + ".exit": "4355a46b19d348dc2f57c046f8ef63d4538ebb936000f3c9ee954a27460dd865",
    OLD_INPUT: INPUT_SHA,
}
SOURCES = (
    SCRIPT, TEST, base.TEST, base.SPEC,
    "reports/run_f16_wedge_proposal_20261121_v2_screen.sh",
    "reports/F16楔形提议裕量人工对照修正规格_20261121.md",
    "dualstar_assoc/pyproject.toml", "dualstar_assoc/tests/test_f16_local.py", "docs/f16_spec.md",
    *base.PACKAGE_SOURCE,
)
CONTRACT = {
    "run_id": RUN.name,
    "scope": ("Fixed artificial local geometry only. No data-set reading, association search, training, pose search, "
              "Dev, calibration, test, or truth. No reference admission."),
    "limits": base.LIMITS, "proposal_margin_bits": list(base.MARGIN_BITS),
    "case_counts": {"fixed_boundary": 18, "varied_views": 96, "near_parallel": 1},
    "b_angle_rad_fixed_boundary": [0.01, 0.03],
    "input_sha256": {str(INPUT): INPUT_SHA}, "parent_sha256": PARENTS,
    "prior_unregistered_preflight_observations": {"cases": 115, "replayed_exclusions_bits30": 49,
                                                "replayed_exclusions_bits42": 55, "additions": 6, "losses": 0},
    "revision": ("Keep v1 input bytes and proposal math; include registration in the snapshot; "
                 "remove inverted aggregate direction assertion; retain actual certificates."),
}


def environment():
    import numpy
    import psutil
    import scipy

    return {"executable": sys.executable, "python": sys.version, "numpy": numpy.__version__,
            "scipy": scipy.__version__, "psutil": psutil.__version__}


def registered(root):
    reg = base.read(root / REG)
    if (any(reg.get(key) != value for key, value in CONTRACT.items())
            or set(reg["source_sha256"]) != set(SOURCES) or reg["environment"] != environment()):
        raise ValueError("Registration, source roster or environment differs")
    base._check_hashes(root, {**PARENTS, **reg["source_sha256"], **CONTRACT["input_sha256"]})
    return {**PARENTS, **reg["source_sha256"], **CONTRACT["input_sha256"], str(REG): base.digest(root / REG)}


def prepare(root=ROOT):
    if any((root / path).exists() or (root / path).is_symlink() for path in (RUN, REG, SNAPSHOT)):
        raise FileExistsError("This comparison already has a run, registration or snapshot")
    base._check_hashes(root, PARENTS)
    sources = {name: base.digest(root / name) for name in SOURCES}
    (root / INPUT).parent.mkdir(parents=True)
    with (root / INPUT).open("xb") as handle:
        handle.write((root / OLD_INPUT).read_bytes())
    base.write(root / REG, {**CONTRACT, "registered_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
                            "source_sha256": sources, "environment": environment()})
    manifest = registered(root)
    base._copy_files(root, root / SNAPSHOT, manifest)
    if registered(root / SNAPSHOT) != manifest:
        raise ValueError("Snapshot registration differs")
    print(f"registered {RUN.name}: identical v1 input {INPUT_SHA}; {len(manifest)} frozen files", flush=True)


def compare_case(case):
    from dualstar.baselines import f16_local as local
    from dualstar.evaluation.f16_local_replay import verify_exclusion, verify_witness
    from f16_exact_wedge_cell_20261121 import wedge_triangle_intersects

    u, v, vertices = case["u"], case["v"], case["vertices"]
    eps_a, eps_b = case["epsilon_a_rad"], case["epsilon_b_rad"]
    if any(F(float(x)) != x for ray in (u, v) for x in ray):
        raise ValueError("The public local batch must preserve exact ray values")
    cones = base._cones(case)
    current = local.triangle_upper_bound(base._batch(case), base.Q, vertices, epsilon_rad=eps_a, epsilon_b_rad=eps_b)
    production = current.evidence[0, 0, 0]
    records = {}
    for bits in base.MARGIN_BITS:
        normals = base.propose_normals(cones, bits)
        intersects = wedge_triangle_intersects(normals, vertices)
        proof = base._separator(cones, vertices, normals)
        if (proof is None) != intersects:
            raise ArithmeticError(f"Exact intersection and separation differ: {case['case_id']}, {bits}")
        if bits == 30 and (normals != local._support_normals(cones) or proof != production.exclusion
                           or current.upper_cardinality != int(intersects)):
            raise ArithmeticError(f"Current proposal or bound differs from production: {case['case_id']}")
        cert = None
        if proof is not None:
            dots = tuple(base._dot(proof.normal_a, g) for g in vertices)
            if (dots != proof.generator_dots or not all(dot < 0 for dot in dots)
                    or not verify_exclusion(u, v, base.Q, vertices, eps_a, proof.normal_a, epsilon_b_rad=eps_b)):
                raise ArithmeticError(f"Strict certificate failed independent replay: {case['case_id']}, {bits}")
            cert = {"normal_a": list(map(str, proof.normal_a)), "generator_dots": list(map(str, dots))}
        records[str(bits)] = {"proposal_normals_a": [list(map(str, n)) for n in normals],
                              "closed_halfspaces_intersect": intersects, "exclusion": cert}

    kind = case["cell_kind"]
    witness = None
    if kind == "interior_feasible":
        centroid = tuple(sum(col) / 3 for col in zip(*vertices, strict=True))
        point = tuple(F(4, 3) * x for x in u)
        if (not verify_witness(u, v, base.Q, centroid, eps_a, point)
                or any(row["exclusion"] is not None for row in records.values())):
            raise ArithmeticError(f"The finite-point control was not retained: {case['case_id']}")
        witness = {"point_a": list(map(str, point)), "baseline_a": list(map(str, centroid)), "angle_rad": eps_a}
    if kind == "far_outside" and not all(row["exclusion"] is not None for row in records.values()):
        raise ArithmeticError(f"Far control was not excluded by both proposals: {case['case_id']}")
    if kind == "thin_outside" and (records["30"]["exclusion"] is not None or records["42"]["exclusion"] is None):
        raise ArithmeticError(f"Known narrow-boundary control did not replay: {case['case_id']}")
    return {"case_id": case["case_id"], "family": case["family"], "cell_kind": kind,
            "production_status": production.status, "production_upper_cardinality": current.upper_cardinality,
            "point_witness": witness, "proposal": records}


def extra_controls(cases, by_id):
    from dualstar.baselines import f16_local as local
    from dualstar.evaluation.f16_local_replay import verify_exclusion
    from f16_exact_wedge_cell_20261121 import wedge_triangle_intersects

    far = next(row for row in cases if row["case_id"] == "fixed_0.01_identity_far_outside")
    cones = base._cones(far)
    off_contact = ((1, 0, 0), (1, F(1, 128), 1))
    controls = {}
    for bits in base.MARGIN_BITS:
        normals = base.propose_normals(cones, bits)
        contact, _ = base._contact_vertices(*normals)
        vertices = (*off_contact, contact)
        if (not base._det3(*vertices) or any(base._dot(n, contact) for n in normals)
                or not wedge_triangle_intersects(normals, vertices)
                or base._separator(cones, vertices, normals) is not None
                or not all(verify_exclusion(far["u"], far["v"], base.Q, off_contact, base.EPS_A, n)
                           and not verify_exclusion(far["u"], far["v"], base.Q, vertices, base.EPS_A, n)
                           for n in normals)):
            raise ArithmeticError(f"Strict separation accepted an exact halfspace contact: {bits}")
        controls[f"exact_proposal_contact_{bits}"] = {"retained": True, "vertices": [list(map(str, g)) for g in vertices]}

    parallel = by_id["control_near_zero_disparity"]
    if parallel["production_status"] != "unknown" or any(r["proposal_normals_a"] for r in parallel["proposal"].values()):
        raise ArithmeticError("Near-parallel fallback changed")
    controls["near_parallel"] = {"retained": True, "included_in_case_count": True}
    right = local.triangle_upper_bound(base._batch(far), base.Q, far["vertices"],
                                      epsilon_rad=base.EPS_A, epsilon_b_rad=pi / 2)
    if (by_id[far["case_id"]]["production_status"] != "excluded"
            or right.evidence[0, 0, 0].status != "unknown" or right.upper_cardinality != 1):
        raise ArithmeticError("Unsupported B angle did not fall back to retaining the edge")
    controls["right_angle"] = {"retained": True, "case_id_at_original_angle": far["case_id"]}
    return controls


def evaluate(root=ROOT):
    manifest = registered(root)
    cases = base._read_cases(root / INPUT)
    rows = [compare_case(case) for case in cases]
    by_id = {row["case_id"]: row for row in rows}
    if len(rows) != 115 or len(by_id) != len(rows):
        raise ValueError("Unexpected registered case roster")
    strict = {str(bits): {row["case_id"] for row in rows if row["proposal"][str(bits)]["exclusion"] is not None}
              for bits in base.MARGIN_BITS}
    return {
        "status": "PASS_ARTIFICIAL_PROPOSAL_COMPARISON", "run_id": RUN.name, "scope": CONTRACT["scope"],
        "registration_sha256": manifest[str(REG)], "input_sha256": INPUT_SHA, "case_count": len(rows),
        "strict_exclusions_replayed": {bits: len(ids) for bits, ids in strict.items()},
        "new_tight_exclusions": sorted(strict["42"] - strict["30"]),
        "current_exclusions_not_recovered_by_tight_proposal": sorted(strict["30"] - strict["42"]),
        "finite_point_controls_retained": sum(row["point_witness"] is not None for row in rows),
        "extra_controls": extra_controls(cases, by_id), "cases": rows,
        "association_solver_runs": 0, "pose_searches": 0, "training_runs": 0, "dev_runs": 0,
        "calibration_runs": 0, "test_runs": 0, "truth_read": False,
        "production_source_modified": False, "formal_reference_admitted": False, "pilot32_eligible": False,
    }


def run(*, compare=False, root=ROOT):
    from dualstar.evaluation.process_supervisor import supervise

    manifest = registered(root)
    with tempfile.TemporaryDirectory(prefix="shuangxing-f16-wedge-v2-") as tmp:
        staged = Path(tmp)
        base._copy_files(root / SNAPSHOT, staged, manifest)
        if registered(staged) != manifest:
            raise ValueError("Clean staged manifest differs")
        argv = [sys.executable, "-I", "-B", "-c", "import runpy,sys; sys.path[:0]=['dualstar_assoc','reports']; "
                f"runpy.run_path({SCRIPT!r},run_name='__main__')", "worker"]
        receipt = supervise(argv, staged / "monitor" if compare else root / RUN / "monitor",
                            cwd=staged, wall_time_s=base.LIMITS["wall_seconds"],
                            max_rss_mib=base.LIMITS["sampled_rss_mib"])
        receipt_file = root / RUN / "supervisor_receipt.json"
        if not compare:
            base.write(receipt_file, receipt)
        if not receipt["worker_output_eligible_for_validation"]:
            raise RuntimeError(f"Worker ineligible: {receipt['reason']}")
        analysis = RUN / "analysis.json"
        result = base.read(staged / analysis)
        if (result["status"] != "PASS_ARTIFICIAL_PROPOSAL_COMPARISON"
                or result["registration_sha256"] != manifest[str(REG)]):
            raise ValueError("Worker did not produce a passing result for this registration")
        base._check_hashes(root, manifest)
        record = {"analysis_sha256": base.digest(staged / analysis), "registration_sha256": manifest[str(REG)],
                  "supervisor_receipt_sha256": base.digest(receipt_file)}
        publication = root / RUN / "artifact_manifest.json"
        if compare:
            if (base.read(publication) != record or base.digest(root / analysis) != record["analysis_sha256"]
                    or not base.read(receipt_file)["worker_output_eligible_for_validation"]):
                raise ValueError("Clean frozen replay differs from the published result")
            verified = {**record, "status": "PASS", "clean_frozen_snapshot": True,
                        "byte_for_byte_clean_replay": True, "identical_v1_input_sha256": INPUT_SHA}
            verification = root / RUN / "verification.json"
            if not verification.exists():
                base.write(verification, verified)
            elif base.read(verification) != verified:
                raise ValueError("Existing verification differs")
            print("clean frozen replay byte-for-byte PASS", flush=True)
        else:
            base._copy_files(staged, root, {str(analysis): record["analysis_sha256"]})
            base.write(publication, record)
            print(f"artificial F16 comparison PASS ({receipt['elapsed_s']:.2f}s): "
                  f"{result['strict_exclusions_replayed']}; new {len(result['new_tight_exclusions'])}; "
                  f"lost {len(result['current_exclusions_not_recovered_by_tight_proposal'])}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "run", "verify", "worker"))
    action = parser.parse_args().action
    if action == "prepare":
        prepare()
    elif action == "worker":
        base.write(ROOT / RUN / "analysis.json", evaluate())
    else:
        run(compare=action == "verify")


if __name__ == "__main__":
    main()
