"""Reproducible analytic comparison for the paper's fixed-pose F16 wedge."""

import argparse
from datetime import datetime
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
from zoneinfo import ZoneInfo

import mpmath as mp

import audit_f16_wedge_proposal_20261121_v2 as proposal
from audit_f16_wedge_boundary_20261121 import negative_face_certificate

ROOT = Path(__file__).resolve().parents[1]
RUN = Path("runs/20261121_f16_original_wedge_v2")
REG = Path("reports") / f"{RUN.name}_registration.json"
SNAPSHOT = Path("reports/reproducibility") / RUN.name
INPUT = RUN / "public/cases.jsonl"
SCRIPT = "reports/audit_f16_original_wedge_20261121_v2.py"
TEST = "reports/test_f16_original_wedge_20261121_v2.py"
RUNNER = "reports/run_f16_original_wedge_20261121_v2_screen.sh"
SPEC = "reports/F16原文楔形解析预检规格_v2_20261121.md"
PROPOSAL_SCRIPT = proposal.SCRIPT
PROPOSAL_REG = str(proposal.REG)
PROPOSAL_ANALYSIS = str(proposal.RUN / "analysis.json")
PROPOSAL_INPUT = str(proposal.RUN / "public/cases.jsonl")
PROPOSAL_REG_SHA = "26f13dea1461ace2423b752dd9833c502801747daa6ac8401ccf13b3d4d098ea"
PROPOSAL_ANALYSIS_SHA = "da8a12cec3836042cf32751701e7bfc0bd847acf60f3da19967a3889fb506430"
PROPOSAL_INPUT_SHA = "6aee71ee87e88b103c39a07eaa08fdc0f7c0f44282bcd85bfc71687bd47957a9"
OLD_REG = "reports/20261121_f16_original_wedge_v1_registration.json"
OLD_RECEIPT = "runs/20261121_f16_original_wedge_v1/supervisor_receipt.json"
OLD_STDERR = "runs/20261121_f16_original_wedge_v1/monitor/stderr.log"
OLD_STDOUT = "runs/20261121_f16_original_wedge_v1/monitor/stdout.log"
OLD_TERMINAL = "runs/20261121_f16_original_wedge_v1/monitor/terminal.json"
OLD_LOG = "runs/logs/20261121_f16_original_wedge_v1_screen.log"
OLD_EXIT = OLD_LOG + ".exit"
OLD_FAILURE_SHA = {
    OLD_REG: "be0d02d6998d761f6541c53710bc6847cf909ff24667821df99777cc3f2992d7",
    OLD_RECEIPT: "cc30abe6aa5c8cba7838d702dffd3d2cfcf42cc8a439c707f2ddcf368ab061df",
    OLD_STDERR: "4bee18ce736ad036d1cba196e524ed842d3eb6a448b25ad657dbb529148a5c51",
    OLD_STDOUT: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    OLD_TERMINAL: "00f858f6079d047d1c90784d051e973705b6f755866f1d1f734301ae6f826fcd",
    OLD_LOG: "5664dd9c68ee7ce32b2bf0e0162e3fa6c6aba912271399296be981d26815e286",
    OLD_EXIT: "4355a46b19d348dc2f57c046f8ef63d4538ebb936000f3c9ee954a27460dd865",
}
LIMITS = {"wall_seconds": 120, "sampled_rss_mib": 2048, "blas_openmp_threads": 1}
MP_DPS = 120
DECISION_TOLERANCE = "1e-70"

PARENTS = {
    **proposal.PARENTS,
    PROPOSAL_REG: PROPOSAL_REG_SHA,
    PROPOSAL_ANALYSIS: PROPOSAL_ANALYSIS_SHA,
    PROPOSAL_INPUT: PROPOSAL_INPUT_SHA,
    **OLD_FAILURE_SHA,
}
SOURCES = tuple(dict.fromkeys((
    SCRIPT, TEST, RUNNER, SPEC,
    proposal.SCRIPT, proposal.TEST,
    "reports/run_f16_wedge_proposal_20261121_v2_screen.sh",
    "reports/F16楔形提议裕量人工对照修正规格_20261121.md",
    proposal.base.SCRIPT, proposal.base.TEST, proposal.base.RUNNER, proposal.base.SPEC,
    "dualstar_assoc/pyproject.toml", "dualstar_assoc/tests/test_f16_local.py",
    "docs/f16_spec.md", *proposal.base.PACKAGE_SOURCE,
)))
CONTRACT = {
    "run_id": RUN.name,
    "scope": (
        "Fixed-pose, one-edge artificial analytic comparison of the paper wedge and the "
        "current conservative local proposal. No dataset, association solver, pose search, "
        "training, Dev, calibration, test data, or formal reference admission."
    ),
    "limits": LIMITS,
    "mpmath_dps": MP_DPS,
    "decision_tolerance": DECISION_TOLERANCE,
    "case_count": 115,
    "input_sha256": {str(INPUT): PROPOSAL_INPUT_SHA},
    "parent_sha256": PARENTS,
    "formula": (
        "equal thresholds use the paper's direct w,n,beta construction on (u,v); "
        "unequal thresholds use the two-cap support-equation generalization with p=-u,q=v"
    ),
    "comparison": (
        "closed wedge-triangle intersection with high-precision support normals and an "
        "activity-aware decision margin, against the exact rational current proposal oracle"
    ),
    "v1_failure_preserved": {
        "run_id": "20261121_f16_original_wedge_v1",
        "status": "worker_error",
        "reason": "isolated snapshot omitted reports/audit_f16_wedge_proposal_20261121.py",
    },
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
    if isinstance(value, int):
        return mp.mpf(value)
    if isinstance(value, float):
        numerator, denominator = value.as_integer_ratio()
        return mp.mpf(numerator) / denominator
    return mp.mpf(str(value))


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def _cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _norm(a):
    return mp.sqrt(_dot(a, a))


def _unit(a):
    length = _norm(a)
    if not length:
        raise ValueError("zero vector")
    return tuple(x / length for x in a)


def _paper_equal_normals(case):
    """Implement equations (2)-(4) directly for equal thresholds."""
    u = _unit(tuple(_mp(x) for x in case["u"]))
    v = _unit(tuple(_mp(x) for x in case["v"]))
    cross = _cross(u, v)
    cross_length = _norm(cross)
    sum_vector = tuple(u[i] + v[i] for i in range(3))
    sum_length = _norm(sum_vector)
    if cross_length == 0 or sum_length == 0:
        return {"status": "unsupported", "reason": "parallel_or_antiparallel_rays", "normals": ()}
    n = tuple(x / cross_length for x in cross)
    w = tuple(x / sum_length for x in sum_vector)
    sin_alpha_half = mp.sqrt((1 - _dot(u, v)) / 2)
    if sin_alpha_half == 0:
        return {"status": "unsupported", "reason": "singular_alpha", "normals": ()}
    beta_sine = mp.sin(_mp(case["epsilon_a_rad"])) / sin_alpha_half
    beta_cosine_squared = 1 - beta_sine * beta_sine
    if beta_cosine_squared < 0:
        return {"status": "unsupported", "reason": "no_unit_support_normal", "normals": ()}
    beta_cosine = mp.sqrt(beta_cosine_squared)
    tangent = _cross(n, w)
    normals = (
        tuple(beta_sine * tangent[i] + beta_cosine * n[i] for i in range(3)),
        tuple(beta_sine * tangent[i] - beta_cosine * n[i] for i in range(3)),
    )
    return {"status": "supported", "reason": "paper_equal_threshold", "normals": normals}


def _generalized_normals(case):
    """Solve the two support equalities for unequal A and B thresholds."""
    u = _unit(tuple(_mp(x) for x in case["u"]))
    v = _unit(tuple(_mp(x) for x in case["v"]))
    p = tuple(-x for x in u)
    q = v
    cross = _cross(p, q)
    cross_length = _norm(cross)
    if cross_length == 0:
        return {"status": "unsupported", "reason": "parallel_or_antiparallel_rays", "normals": ()}
    d = _dot(p, q)
    denominator = 1 - d * d
    if denominator <= 0:
        return {"status": "unsupported", "reason": "singular_support_system", "normals": ()}
    sa = mp.sin(_mp(case["epsilon_a_rad"]))
    sb = mp.sin(_mp(case["epsilon_b_rad"]))
    coefficient_a = (sa - d * sb) / denominator
    coefficient_b = (sb - d * sa) / denominator
    center = tuple(coefficient_a * p[i] + coefficient_b * q[i] for i in range(3))
    height_squared = 1 - _dot(center, center)
    if height_squared < 0:
        return {
            "status": "unsupported",
            "reason": "no_unit_support_normal",
            "normals": (),
            "height_squared": mp.nstr(height_squared, 40),
        }
    normal_axis = tuple(x / cross_length for x in cross)
    height = mp.sqrt(height_squared)
    normals = (
        tuple(center[i] + height * normal_axis[i] for i in range(3)),
        tuple(center[i] - height * normal_axis[i] for i in range(3)),
    )
    return {
        "status": "supported",
        "reason": "two_cap_tangent_support",
        "normals": normals,
        "height_squared": mp.nstr(height_squared, 40),
    }


def original_normals(case):
    return _generalized_normals(case)


def _normal_set_error(left, right):
    return max(
        min(max(abs(a - b) for a, b in zip(candidate, other, strict=True)) for other in right)
        for candidate in left
    )


def _constraints(normals, vertices):
    generators = tuple(tuple(_mp(x) for x in g) for g in vertices)
    constraints = [
        (mp.mpf(1), mp.mpf(0), mp.mpf(0)),
        (mp.mpf(0), mp.mpf(1), mp.mpf(0)),
        (-mp.mpf(1), -mp.mpf(1), mp.mpf(1)),
    ]
    for normal in normals:
        values = tuple(_dot(normal, g) for g in generators)
        constraints.append((values[0] - values[2], values[1] - values[2], values[2]))
    return constraints


def classify(normals, vertices):
    """Intersect closed halfspaces and a triangle, ignoring forced active zeros."""
    tolerance = mp.mpf(DECISION_TOLERANCE)
    if not normals:
        return {"status": "unsupported", "near_boundary": False, "candidate_count": 0}
    constraints = _constraints(normals, vertices)
    candidates = []
    for left_index, (a, b, c) in enumerate(constraints):
        for right_index in range(left_index + 1, len(constraints)):
            d, e, f = constraints[right_index]
            determinant = a * e - b * d
            if determinant == 0:
                continue
            x = (b * f - c * e) / determinant
            y = (c * d - a * f) / determinant
            residuals = tuple(p * x + q * y + r for p, q, r in constraints)
            candidates.append(residuals)
            if all(value >= -tolerance for value in residuals):
                return {
                    "status": "intersect",
                    "near_boundary": False,
                    "boundary_contact": any(abs(value) <= tolerance for value in residuals),
                    "candidate_count": len(candidates),
                    "decision_margin": None,
                }
    if not candidates:
        return {"status": "unsupported", "near_boundary": True, "candidate_count": 0}
    violation_margin = min(-min(residuals) for residuals in candidates)
    return {
        "status": "disjoint",
        "near_boundary": violation_margin <= tolerance,
        "boundary_contact": False,
        "candidate_count": len(candidates),
        "decision_margin": mp.nstr(violation_margin, 40),
    }


def _json_normal(normal):
    return [mp.nstr(x, 70) for x in normal]


def evaluate_case(case):
    from f16_exact_wedge_cell_20261121 import wedge_triangle_intersects

    with mp.workdps(MP_DPS):
        generalized = _generalized_normals(case)
        original_intersection = classify(generalized["normals"], case["vertices"])
        equal_formula_error = None
        if case["epsilon_a_rad"] == case["epsilon_b_rad"] and generalized["status"] == "supported":
            direct = _paper_equal_normals(case)
            if direct["status"] != "supported":
                raise ArithmeticError(f"Direct equal-threshold formula became unsupported: {case['case_id']}")
            equal_formula_error = _normal_set_error(generalized["normals"], direct["normals"])
            if equal_formula_error > mp.mpf("1e-90"):
                raise ArithmeticError(f"Paper formula mismatch: {case['case_id']}")

    current_case = {
        **case,
        "u": tuple(F(x) for x in case["u"]),
        "v": tuple(F(x) for x in case["v"]),
        "vertices": tuple(tuple(F(x) for x in g) for g in case["vertices"]),
    }
    cones = proposal.base._cones(current_case)
    current_normals = proposal.base.propose_normals(cones, 30) if cones is not None else ()
    current_intersection = (
        wedge_triangle_intersects(current_normals, current_case["vertices"])
        if current_normals else None
    )
    original_status = original_intersection["status"]
    if generalized["status"] == "supported" and original_status not in {"intersect", "disjoint"}:
        raise ArithmeticError(f"Original formula decision was not binary: {case['case_id']}")
    paper_intersection = original_status == "intersect" if generalized["status"] == "supported" else None
    agreement = (
        paper_intersection == current_intersection
        if paper_intersection is not None and current_intersection is not None
        else generalized["status"] == "unsupported" and current_normals == ()
    )
    return {
        "case_id": case["case_id"],
        "family": case["family"],
        "cell_kind": case["cell_kind"],
        "view": case["view"],
        "epsilon_a_rad": case["epsilon_a_rad"],
        "epsilon_b_rad": case["epsilon_b_rad"],
        "original_wedge": {
            "status": generalized["status"],
            "reason": generalized["reason"],
            "normals": [_json_normal(n) for n in generalized["normals"]],
            "intersection": original_intersection,
            "paper_equal_formula_max_error": (
                mp.nstr(equal_formula_error, 40) if equal_formula_error is not None else None
            ),
        },
        "current_proposal": {
            "normal_count": len(current_normals),
            "closed_halfspaces_intersect": current_intersection,
            "production_current_status": (
                "unknown" if current_intersection is None else "retained" if current_intersection else "excluded"
            ),
        },
        "agreement": agreement,
        "prior_rational_boundary_certificate": (
            negative_face_certificate(case["epsilon_b_rad"], current_case["vertices"]) is not None
            if case["cell_kind"] == "thin_outside" and case["view"] == "identity" else False
        ),
    }


def prepare(root=ROOT):
    if any((root / path).exists() or (root / path).is_symlink() for path in (RUN, REG, SNAPSHOT)):
        raise FileExistsError("This original wedge v2 run already exists")
    check_hashes(root, PARENTS)
    sources = {name: digest(root / name) for name in SOURCES}
    (root / INPUT).parent.mkdir(parents=True)
    with (root / INPUT).open("xb") as handle:
        handle.write((root / PROPOSAL_INPUT).read_bytes())
    registration = {
        **CONTRACT,
        "registered_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "source_sha256": sources,
        "environment": {"python": sys.version, "executable": sys.executable, "mpmath": mp.__version__},
    }
    write(root / REG, registration)
    manifest = {**PARENTS, str(REG): digest(root / REG), **sources, **CONTRACT["input_sha256"]}
    check_hashes(root, manifest)
    proposal.base._copy_files(root, root / SNAPSHOT, manifest)
    registered(root / SNAPSHOT)
    print(f"registered {RUN.name}: 115 fixed artificial wedge cases", flush=True)


def registered(root):
    registration = read(root / REG)
    if any(registration.get(key) != value for key, value in CONTRACT.items()):
        raise ValueError("Original wedge v2 registration contract differs")
    if set(registration["source_sha256"]) != set(SOURCES):
        raise ValueError("Original wedge v2 source roster differs")
    if registration["environment"]["mpmath"] != mp.__version__:
        raise ValueError("mpmath environment differs")
    manifest = {
        **PARENTS,
        str(REG): digest(root / REG),
        **registration["source_sha256"],
        **CONTRACT["input_sha256"],
    }
    check_hashes(root, manifest)
    return manifest


def evaluate(root=ROOT):
    manifest = registered(root)
    cases = proposal.base._read_cases(root / INPUT)
    rows = [evaluate_case(case) for case in cases]
    mismatch = [row["case_id"] for row in rows if not row["agreement"]]
    unsupported = [row["case_id"] for row in rows if row["original_wedge"]["status"] == "unsupported"]
    thin_mismatch = [
        row["case_id"] for row in rows
        if row["agreement"] is False and row["cell_kind"] == "thin_outside"
    ]
    supported = [row for row in rows if row["original_wedge"]["status"] == "supported"]
    paper_disjoint_current_intersect = [
        row["case_id"] for row in rows
        if row["original_wedge"]["intersection"]["status"] == "disjoint"
        and row["current_proposal"]["closed_halfspaces_intersect"] is True
    ]
    paper_intersect_current_disjoint = [
        row["case_id"] for row in rows
        if row["original_wedge"]["intersection"]["status"] == "intersect"
        and row["current_proposal"]["closed_halfspaces_intersect"] is False
    ]
    if len(rows) != 115 or len(mismatch) != 6 or mismatch != thin_mismatch or len(unsupported) != 3:
        raise ArithmeticError(
            f"Unexpected analytic/reference comparison roster: {len(rows)}, {mismatch}, {unsupported}"
        )
    if paper_intersect_current_disjoint:
        raise ArithmeticError(f"Conservative direction reversed: {paper_intersect_current_disjoint}")
    if any(
        row["original_wedge"]["intersection"]["near_boundary"]
        for row in supported
        if row["original_wedge"]["intersection"]["status"] == "disjoint"
    ):
        raise ArithmeticError("A registered disjoint analytic decision is too close to the tolerance")
    equal_rows = [row for row in supported if row["epsilon_a_rad"] == row["epsilon_b_rad"]]
    return {
        "status": "PASS_ORIGINAL_WEDGE_ANALYTIC_PREFLIGHT_V2",
        "run_id": RUN.name,
        "scope": CONTRACT["scope"],
        "registration_sha256": manifest[str(REG)],
        "input_sha256": PROPOSAL_INPUT_SHA,
        "mpmath_dps": MP_DPS,
        "case_count": len(rows),
        "supported_case_count": len(supported),
        "unsupported_case_count": len(unsupported),
        "agreement_count": len(rows) - len(mismatch),
        "mismatch_count": len(mismatch),
        "paper_disjoint_current_intersect": paper_disjoint_current_intersect,
        "paper_intersect_current_disjoint": paper_intersect_current_disjoint,
        "thin_boundary_prior_rational_certificates": sum(
            row["prior_rational_boundary_certificate"] for row in rows
        ),
        "equal_threshold_case_count": sum(
            row["epsilon_a_rad"] == row["epsilon_b_rad"] for row in rows
        ),
        "equal_threshold_formula_checked_case_count": len(equal_rows),
        "generalized_two_threshold_case_count": sum(
            row["epsilon_a_rad"] != row["epsilon_b_rad"] for row in rows
        ),
        "cases": rows,
        "association_solver_runs": 0,
        "pose_searches": 0,
        "training_runs": 0,
        "dev_runs": 0,
        "calibration_runs": 0,
        "test_runs": 0,
        "truth_read": False,
        "production_source_modified": False,
        "formal_reference_admitted": False,
        "pilot32_eligible": False,
    }


def run(*, compare=False, root=ROOT):
    from dualstar.evaluation.process_supervisor import supervise

    manifest = registered(root)
    with tempfile.TemporaryDirectory(prefix="shuangxing-f16-original-wedge-v2-") as tmp:
        staged = Path(tmp)
        proposal.base._copy_files(root / SNAPSHOT, staged, manifest)
        if registered(staged) != manifest:
            raise ValueError("Original wedge v2 staged manifest differs")
        bootstrap = (
            "import runpy,sys; sys.path[:0]=['dualstar_assoc','reports']; "
            f"runpy.run_path({SCRIPT!r},run_name='__main__')"
        )
        monitor = staged / "monitor" if compare else root / RUN / "monitor"
        receipt = supervise(
            [sys.executable, "-I", "-B", "-c", bootstrap, "worker"],
            monitor,
            cwd=staged,
            wall_time_s=LIMITS["wall_seconds"],
            max_rss_mib=LIMITS["sampled_rss_mib"],
        )
        receipt_file = root / RUN / "supervisor_receipt.json"
        if not compare:
            write(receipt_file, receipt)
        if not receipt["worker_output_eligible_for_validation"]:
            raise RuntimeError(f"Original wedge v2 worker ineligible: {receipt['reason']}")
        analysis = RUN / "analysis.json"
        result = read(staged / analysis)
        if result["status"] != "PASS_ORIGINAL_WEDGE_ANALYTIC_PREFLIGHT_V2":
            raise ValueError("Original wedge v2 worker did not pass")
        check_hashes(root, manifest)
        record = {
            "analysis_sha256": digest(staged / analysis),
            "registration_sha256": manifest[str(REG)],
            "supervisor_receipt_sha256": digest(receipt_file),
        }
        publication = root / RUN / "artifact_manifest.json"
        if compare:
            if read(publication) != record or digest(root / analysis) != record["analysis_sha256"]:
                raise ValueError("Original wedge v2 clean replay differs")
            verified = {
                **record,
                "status": "PASS",
                "clean_frozen_snapshot": True,
                "byte_for_byte_clean_replay": True,
            }
            verification = root / RUN / "verification.json"
            if not verification.exists():
                write(verification, verified)
            elif read(verification) != verified:
                raise ValueError("Existing original wedge v2 verification differs")
            print("clean original wedge v2 replay byte-for-byte PASS", flush=True)
        else:
            proposal.base._copy_files(staged, root, {str(analysis): record["analysis_sha256"]})
            write(publication, record)
            print(
                f"original wedge v2 analytic preflight PASS ({receipt['elapsed_s']:.2f}s): "
                f"agreement={result['agreement_count']}/{result['case_count']} "
                f"mismatch={result['mismatch_count']}",
                flush=True,
            )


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
