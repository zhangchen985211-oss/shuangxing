"""High-precision analytic preflight for the paper's fixed-pose F16 wedge."""

import argparse
from datetime import datetime
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
import tempfile
from zoneinfo import ZoneInfo

import mpmath as mp

import audit_f16_wedge_proposal_20261121_v2 as proposal
from audit_f16_wedge_boundary_20261121 import negative_face_certificate

ROOT = Path(__file__).resolve().parents[1]
RUN = Path("runs/20261121_f16_original_wedge_v1")
REG = Path("reports") / f"{RUN.name}_registration.json"
SNAPSHOT = Path("reports/reproducibility") / RUN.name
INPUT = RUN / "public/cases.jsonl"
SCRIPT = "reports/audit_f16_original_wedge_20261121.py"
TEST = "reports/test_f16_original_wedge_20261121.py"
RUNNER = "reports/run_f16_original_wedge_20261121_screen.sh"
SPEC = "reports/F16原文楔形解析预检规格_20261121.md"
PLAN = proposal.base.PLAN
PAPER = proposal.base.PAPER
PAPER_SHA = proposal.base.PAPER_SHA
F16_LOCAL = proposal.base.F16_LOCAL
F16_LOCAL_SHA = proposal.base.F16_LOCAL_SHA
REPLAY = proposal.base.REPLAY
REPLAY_SHA = proposal.base.REPLAY_SHA
PROPOSAL_SCRIPT = "reports/audit_f16_wedge_proposal_20261121_v2.py"
PROPOSAL_REG = "reports/20261121_f16_wedge_proposal_v2_registration.json"
PROPOSAL_ANALYSIS = "runs/20261121_f16_wedge_proposal_v2/analysis.json"
PROPOSAL_INPUT = "runs/20261121_f16_wedge_proposal_v2/public/cases.jsonl"
PROPOSAL_REG_SHA = "26f13dea1461ace2423b752dd9833c502801747daa6ac8401ccf13b3d4d098ea"
PROPOSAL_ANALYSIS_SHA = "da8a12cec3836042cf32751701e7bfc0bd847acf60f3da19967a3889fb506430"
PROPOSAL_INPUT_SHA = "6aee71ee87e88b103c39a07eaa08fdc0f7c0f44282bcd85bfc71687bd47957a9"
LIMITS = {"wall_seconds": 120, "sampled_rss_mib": 2048, "blas_openmp_threads": 1}
MP_DPS = 120
DECISION_TOLERANCE = "1e-70"

SOURCES = (
    SCRIPT, TEST, RUNNER, SPEC, PROPOSAL_SCRIPT, proposal.base.TEST,
    "reports/audit_f16_wedge_boundary_20261121.py",
    "reports/f16_exact_wedge_cell_20261121.py",
    "docs/f16_spec.md", PLAN, PAPER, F16_LOCAL, REPLAY,
    "dualstar_assoc/pyproject.toml", "dualstar_assoc/tests/test_f16_local.py",
    "dualstar_assoc/dualstar/__init__.py", "dualstar_assoc/dualstar/schema.py",
    "dualstar_assoc/dualstar/baselines/__init__.py", "dualstar_assoc/dualstar/baselines/f16.py",
    F16_LOCAL, "dualstar_assoc/dualstar/evaluation/__init__.py", REPLAY,
    "dualstar_assoc/dualstar/evaluation/process_supervisor.py",
)
PARENTS = {
    PLAN: proposal.base.PLAN_SHA,
    PAPER: PAPER_SHA,
    F16_LOCAL: F16_LOCAL_SHA,
    REPLAY: REPLAY_SHA,
    PROPOSAL_SCRIPT: "28d0e5d13f852e7223ed7249916a592fde03cb780b983638c4719b968e14804c",
    PROPOSAL_REG: PROPOSAL_REG_SHA,
    PROPOSAL_ANALYSIS: PROPOSAL_ANALYSIS_SHA,
    PROPOSAL_INPUT: PROPOSAL_INPUT_SHA,
}
CONTRACT = {
    "run_id": RUN.name,
    "scope": ("Fixed-pose, one-edge artificial analytic comparison of the paper's wedge formula and "
              "the current conservative local proposal. No dataset, association solver, pose search, "
              "training, Dev, calibration, test data, or formal reference admission."),
    "limits": LIMITS,
    "mpmath_dps": MP_DPS,
    "decision_tolerance": DECISION_TOLERANCE,
    "case_count": 115,
    "input_sha256": {str(INPUT): PROPOSAL_INPUT_SHA},
    "parent_sha256": PARENTS,
    "formula": "generalized two-cap support form with p=-u and q=R^T v_B, reducing to paper equations (2)-(4) when eps_A=eps_B",
    "comparison": "closed wedge-triangle intersection, with high-precision analytic decision and exact rational current proposal oracle",
}


def digest(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected regular file: {path}")
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")


def check_hashes(root, manifest):
    for name, expected in manifest.items():
        if digest(root / name) != expected:
            raise ValueError(f"Frozen digest differs: {name}")


def _mp(value):
    if isinstance(value, F):
        return mp.mpf(value.numerator) / value.denominator
    return mp.mpf(str(value))


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def _cross(a, b):
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])


def _norm(a):
    return mp.sqrt(_dot(a, a))


def _unit(a):
    length = _norm(a)
    if not length:
        raise ValueError("zero vector")
    return tuple(x / length for x in a)


def original_normals(case):
    """Construct exact-support-limit normals from the paper's wedge geometry.

    For equal thresholds this is algebraically the paper's equations (2)-(4).
    The two-threshold form solves the same two tangent support equalities.
    """
    u = _unit(tuple(_mp(x) for x in case["u"]))
    v = _unit(tuple(_mp(x) for x in case["v"]))
    p = tuple(-x for x in u)
    q = v
    cross = _cross(p, q)
    cross_length = _norm(cross)
    if cross_length == 0:
        return {"status": "unsupported", "reason": "parallel_or_antiparallel_rays", "normals": ()}
    d = _dot(p, q)
    denominator = 1 - d*d
    if denominator <= mp.mpf("1e-100"):
        return {"status": "unsupported", "reason": "singular_support_system", "normals": ()}
    eps_a = mp.mpf(str(case["epsilon_a_rad"]))
    eps_b = mp.mpf(str(case["epsilon_b_rad"]))
    sa, sb = mp.sin(eps_a), mp.sin(eps_b)
    a = (sa - d*sb) / denominator
    b = (sb - d*sa) / denominator
    center = tuple(a*p[i] + b*q[i] for i in range(3))
    height_squared = 1 - _dot(center, center)
    if height_squared < 0:
        return {"status": "unsupported", "reason": "no_unit_support_normal", "normals": (),
                "height_squared": mp.nstr(height_squared, 40)}
    n = tuple(x / cross_length for x in cross)
    height = mp.sqrt(height_squared)
    normals = (tuple(center[i] + height*n[i] for i in range(3)),
               tuple(center[i] - height*n[i] for i in range(3)))
    return {"status": "supported", "reason": "two_cap_tangent_support", "normals": normals,
            "height_squared": mp.nstr(height_squared, 40)}


def classify(normals, vertices):
    """High-precision closed halfspace/triangle intersection with a boundary flag."""
    tolerance = mp.mpf(DECISION_TOLERANCE)
    generators = tuple(tuple(_mp(x) for x in g) for g in vertices)
    if not normals:
        return {"status": "unsupported", "near_boundary": False, "candidate_count": 0}
    constraints = [(mp.mpf(1), mp.mpf(0), mp.mpf(0)),
                   (mp.mpf(0), mp.mpf(1), mp.mpf(0)),
                   (-mp.mpf(1), -mp.mpf(1), mp.mpf(1))]
    for normal in normals:
        values = tuple(_dot(normal, g) for g in generators)
        constraints.append((values[0]-values[2], values[1]-values[2], values[2]))
    candidates = []
    for left_index in range(len(constraints)):
        a, b, c = constraints[left_index]
        for right_index in range(left_index + 1, len(constraints)):
            d, e, f = constraints[right_index]
            determinant = a*e - b*d
            if abs(determinant) <= tolerance:
                continue
            x = (b*f - c*e) / determinant
            y = (c*d - a*f) / determinant
            residuals = tuple(p*x + q*y + r for p, q, r in constraints)
            candidates.append({"x": x, "y": y, "residuals": residuals})
            if all(value >= -tolerance for value in residuals):
                near = any(abs(value) <= tolerance for value in residuals)
                return {"status": "intersect", "near_boundary": near,
                        "candidate_count": len(candidates),
                        "minimum_abs_residual": mp.nstr(min(abs(value) for value in residuals), 40)}
    if not candidates:
        return {"status": "unsupported", "near_boundary": True, "candidate_count": 0}
    minimum = min(min(abs(value) for value in row["residuals"]) for row in candidates)
    return {"status": "disjoint", "near_boundary": minimum <= tolerance,
            "candidate_count": len(candidates), "minimum_abs_residual": mp.nstr(minimum, 40)}


def _json_normal(normal):
    return [mp.nstr(x, 70) for x in normal]


def evaluate_case(case):
    from f16_exact_wedge_cell_20261121 import wedge_triangle_intersects

    with mp.workdps(MP_DPS):
        original = original_normals(case)
        original_intersection = classify(original["normals"], case["vertices"])
    current_case = {**case}
    current_case["u"] = tuple(F(x) for x in case["u"])
    current_case["v"] = tuple(F(x) for x in case["v"])
    current_case["vertices"] = tuple(tuple(F(x) for x in g) for g in case["vertices"])
    cones = proposal.base._cones(current_case)
    current_normals = proposal.base.propose_normals(cones, 30) if cones is not None else ()
    current_intersection = (wedge_triangle_intersects(current_normals, current_case["vertices"])
                            if current_normals else None)
    if original["status"] == "supported":
        paper_intersection = original_intersection["status"] == "intersect"
        if original_intersection["status"] not in {"intersect", "disjoint"}:
            raise ArithmeticError(f"Original formula decision was not binary: {case['case_id']}")
    else:
        paper_intersection = None
    return {
        "case_id": case["case_id"], "family": case["family"], "cell_kind": case["cell_kind"],
        "view": case["view"], "epsilon_a_rad": case["epsilon_a_rad"],
        "epsilon_b_rad": case["epsilon_b_rad"],
        "original_wedge": {
            "status": original["status"], "reason": original["reason"],
            "normals": [_json_normal(n) for n in original["normals"]],
            "intersection": original_intersection,
        },
        "current_proposal": {
            "normal_count": len(current_normals), "closed_halfspaces_intersect": current_intersection,
            "production_current_status": "unknown" if current_intersection else "excluded"
            if current_intersection is not None else "unknown",
        },
        "agreement": (paper_intersection == current_intersection)
        if paper_intersection is not None and current_intersection is not None else original["status"] == "unsupported" and not current_normals,
        "prior_rational_boundary_certificate": (
            negative_face_certificate(case["epsilon_b_rad"], current_case["vertices"]) is not None
            if case["cell_kind"] == "thin_outside" and case["view"] == "identity" else False),
    }


def prepare(root=ROOT):
    if any((root / p).exists() or (root / p).is_symlink() for p in (RUN, REG, SNAPSHOT)):
        raise FileExistsError("This original wedge run already exists")
    check_hashes(root, PARENTS)
    sources = {name: digest(root / name) for name in SOURCES}
    (root / INPUT).parent.mkdir(parents=True)
    with (root / INPUT).open("xb") as handle:
        handle.write((root / PROPOSAL_INPUT).read_bytes())
    registration = {**CONTRACT, "registered_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
                    "source_sha256": sources, "environment": {"python": sys.version,
                    "executable": sys.executable, "mpmath": mp.__version__}}
    write(root / REG, registration)
    manifest = {**PARENTS, str(REG): digest(root / REG), **sources, **CONTRACT["input_sha256"]}
    check_hashes(root, manifest)
    proposal.base._copy_files(root, root / SNAPSHOT, manifest)
    registered(root / SNAPSHOT)
    print(f"registered {RUN.name}: 115 fixed artificial wedge cases", flush=True)


def registered(root):
    registration = read(root / REG)
    if any(registration.get(key) != value for key, value in CONTRACT.items()):
        raise ValueError("Original wedge registration contract differs")
    if set(registration["source_sha256"]) != set(SOURCES):
        raise ValueError("Original wedge source roster differs")
    if registration["environment"]["mpmath"] != mp.__version__:
        raise ValueError("mpmath environment differs")
    manifest = {**PARENTS, str(REG): digest(root / REG), **registration["source_sha256"],
                **CONTRACT["input_sha256"]}
    check_hashes(root, manifest)
    return manifest


def evaluate(root=ROOT):
    manifest = registered(root)
    cases = proposal.base._read_cases(root / INPUT)
    rows = [evaluate_case(case) for case in cases]
    mismatch = [row["case_id"] for row in rows if not row["agreement"]]
    unsupported = [row["case_id"] for row in rows if row["original_wedge"]["status"] == "unsupported"]
    thin_mismatch = [row["case_id"] for row in rows
                     if row["agreement"] is False and row["cell_kind"] == "thin_outside"]
    supported = [row for row in rows if row["original_wedge"]["status"] == "supported"]
    if len(rows) != 115 or len(mismatch) != 6 or mismatch != thin_mismatch or len(unsupported) != 3:
        raise ArithmeticError(f"Unexpected analytic/reference comparison roster: {len(rows)}, {mismatch}, {unsupported}")
    if any(row["original_wedge"]["intersection"]["near_boundary"] for row in supported):
        raise ArithmeticError("A registered non-contact analytic decision is too close to the precision tolerance")
    return {
        "status": "PASS_ORIGINAL_WEDGE_ANALYTIC_PREFLIGHT", "run_id": RUN.name,
        "scope": CONTRACT["scope"], "registration_sha256": manifest[str(REG)],
        "input_sha256": PROPOSAL_INPUT_SHA, "mpmath_dps": MP_DPS,
        "case_count": len(rows), "supported_case_count": len(supported),
        "unsupported_case_count": len(unsupported), "agreement_count": len(rows)-len(mismatch),
        "mismatch_count": len(mismatch), "paper_disjoint_current_intersect": mismatch,
        "paper_intersect_current_disjoint": [],
        "thin_boundary_prior_rational_certificates": sum(row["prior_rational_boundary_certificate"] for row in rows),
        "equal_threshold_case_count": sum(row["epsilon_a_rad"] == row["epsilon_b_rad"] for row in rows),
        "generalized_two_threshold_case_count": sum(row["epsilon_a_rad"] != row["epsilon_b_rad"] for row in rows),
        "cases": rows, "association_solver_runs": 0, "pose_searches": 0, "training_runs": 0,
        "dev_runs": 0, "calibration_runs": 0, "test_runs": 0, "truth_read": False,
        "production_source_modified": False, "formal_reference_admitted": False, "pilot32_eligible": False,
    }


def run(*, compare=False, root=ROOT):
    from dualstar.evaluation.process_supervisor import supervise

    manifest = registered(root)
    with tempfile.TemporaryDirectory(prefix="shuangxing-f16-original-wedge-") as tmp:
        staged = Path(tmp)
        proposal.base._copy_files(root / SNAPSHOT, staged, manifest)
        if registered(staged) != manifest:
            raise ValueError("Original wedge staged manifest differs")
        bootstrap = ("import runpy,sys; sys.path[:0]=['dualstar_assoc','reports']; "
                     f"runpy.run_path({SCRIPT!r},run_name='__main__')")
        monitor = staged / "monitor" if compare else root / RUN / "monitor"
        receipt = supervise([sys.executable, "-I", "-B", "-c", bootstrap, "worker"], monitor,
                            cwd=staged, wall_time_s=LIMITS["wall_seconds"],
                            max_rss_mib=LIMITS["sampled_rss_mib"])
        receipt_file = root / RUN / "supervisor_receipt.json"
        if not compare:
            write(receipt_file, receipt)
        if not receipt["worker_output_eligible_for_validation"]:
            raise RuntimeError(f"Original wedge worker ineligible: {receipt['reason']}")
        analysis = RUN / "analysis.json"
        result = read(staged / analysis)
        if result["status"] != "PASS_ORIGINAL_WEDGE_ANALYTIC_PREFLIGHT":
            raise ValueError("Original wedge worker did not pass")
        check_hashes(root, manifest)
        record = {"analysis_sha256": digest(staged / analysis), "registration_sha256": manifest[str(REG)],
                  "supervisor_receipt_sha256": digest(receipt_file)}
        publication = root / RUN / "artifact_manifest.json"
        if compare:
            if read(publication) != record or digest(root / analysis) != record["analysis_sha256"]:
                raise ValueError("Original wedge clean replay differs")
            verified = {**record, "status": "PASS", "clean_frozen_snapshot": True,
                        "byte_for_byte_clean_replay": True}
            verification = root / RUN / "verification.json"
            if not verification.exists():
                write(verification, verified)
            elif read(verification) != verified:
                raise ValueError("Existing original wedge verification differs")
            print("clean original wedge replay byte-for-byte PASS", flush=True)
        else:
            proposal.base._copy_files(staged, root, {str(analysis): record["analysis_sha256"]})
            write(publication, record)
            print(f"original wedge analytic preflight PASS ({receipt['elapsed_s']:.2f}s): "
                  f"agreement={result['agreement_count']}/{result['case_count']} "
                  f"mismatch={result['mismatch_count']}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "worker", "run", "verify"))
    action = parser.parse_args().action
    if action == "prepare":
        prepare()
    elif action == "worker":
        write(ROOT / RUN / "analysis.json", evaluate())
    else:
        run(compare=action == "verify")


if __name__ == "__main__":
    main()
