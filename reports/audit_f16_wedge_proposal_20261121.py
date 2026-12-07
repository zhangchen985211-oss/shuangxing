"""Registered artificial-only comparison of two F16 support-normal margins."""

from datetime import datetime
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
from zoneinfo import ZoneInfo

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "20261121_f16_wedge_proposal_v1"
RUN = Path("runs") / RUN_ID
REG = Path("reports") / f"{RUN_ID}_registration.json"
SNAPSHOT = Path("reports/reproducibility") / RUN_ID
SCRIPT = "reports/audit_f16_wedge_proposal_20261121.py"
TEST = "reports/test_f16_wedge_proposal_20261121.py"
RUNNER = "reports/run_f16_wedge_proposal_20261121_screen.sh"
SPEC = "reports/F16楔形提议裕量人工对照规格_20261121.md"
PLAN = "技术实施方案_从零实现_完整版_20261117.md"
PLAN_SHA = "1145dad6b5d8f3333e97de6f1d0d1595bacb794cbda6c3652be2aa5e724f2da2"
F16_LOCAL = "dualstar_assoc/dualstar/baselines/f16_local.py"
F16_LOCAL_SHA = "642ff5c9bc39c27f35c40afa91a5ee183dd4ee46ec2fe0d206014a313689907f"
REPLAY = "dualstar_assoc/dualstar/evaluation/f16_local_replay.py"
REPLAY_SHA = "c95d23f12f4106103807b289dc4f0c82cf5b8757b33740b9fce292d18c549973"
PAPER = "文献/01_几何与未知对应/Fredriksson_2016_CVPR_unknown_correspondences.pdf"
PAPER_SHA = "66ea8193a6e59520b0755c040d8017099e694ea4cae9bcae49946b10f2fff581"
PRIOR = {
    "reports/audit_f16_wedge_boundary_20261121.py":
        "04b6b9e694bfce1c20cdec3a2e777d0590180615bd20dc147c3dedaf78608a06",
    "reports/f16_exact_wedge_cell_20261121.py":
        "c129f890ef691af51fb00e20357584cbe8b201f79cb5c325cf79bbe8666394f6",
    "reports/test_f16_wedge_boundary_20261121.py":
        "f00e1af3f28e97d0cf02e5a6a391d7e75e1424d9e4fc2d06cbaadefc1aa84631",
    "runs/20261121_f16_wedge_boundary_preflight/exploratory_analysis.json":
        "d7b289b82eb878edfc64613653e5a833a743aab0a24878d503bb660f35abbd68",
    "runs/logs/20261121_f16_wedge_boundary_preflight_tests.log":
        "6d0d464d2d743d67722418941f736b222300ae67acab57ac5971406f6ef02bbb",
}
LIMITS = {"wall_seconds": 120, "sampled_rss_mib": 2048, "blas_openmp_threads": 1}
SCOPE = ("Compare closed rational proposal halfspaces on frozen artificial local cells only; "
         "no native F16 search, pose search, dataset, solver, Dev, calibration, test, or truth.")
MARGIN_BITS = (30, 42)
Q = (1, 0, 0, 0)
U, V = (0, 0, 1), (-3, 0, 4)
EPS_A = 0.01
ROTATIONS = {
    "identity": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    "x_half_turn": ((1, 0, 0), (0, -1, 0), (0, 0, -1)),
    "y_half_turn": ((-1, 0, 0), (0, 1, 0), (0, 0, -1)),
}
PACKAGE_SOURCE = tuple(
    path.relative_to(ROOT).as_posix()
    for path in sorted((ROOT / "dualstar_assoc/dualstar").rglob("*.py"))
    if "__pycache__" not in path.parts
)
SOURCES = tuple(dict.fromkeys((
    SCRIPT, TEST, RUNNER, SPEC,
    "reports/audit_f16_wedge_boundary_20261121.py",
    "reports/f16_exact_wedge_cell_20261121.py",
    "reports/test_f16_wedge_boundary_20261121.py",
    "dualstar_assoc/tests/test_f16_local.py",
    "docs/f16_spec.md", PLAN, PAPER,
    *PACKAGE_SOURCE,
)))


def digest(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular file: {path}")
    return sha256(path.read_bytes()).hexdigest()


def write(path, value):
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(text + "\n")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _as_tuple(values):
    return tuple(F(value) for value in values)


def _dot(a, b):
    return sum((x * y for x, y in zip(a, b, strict=True)), F(0))


def _det3(a, b, c):
    return (a[0] * (b[1] * c[2] - b[2] * c[1])
            + a[1] * (b[2] * c[0] - b[0] * c[2])
            + a[2] * (b[0] * c[1] - b[1] * c[0]))


def _transform(matrix, vector):
    return tuple(sum(matrix[i][j] * vector[j] for j in range(3)) for i in range(3))


def _narrow_cell(y):
    d = F(1, 1 << 35)
    return ((F(-1), y, -d), (F(-1), y + d, d), (F(-1), y + 2*d, -d))


def build_cases():
    interior = ((F(-1), F(-1, 16), F(-1, 16)), (F(-1), F(1, 16), F(-1, 16)),
                (F(-1), F(0), F(1, 8)))
    fixed = []
    thin_y = {0.01: F(30014512, 10**9), 0.03: F(634561535, 10**10)}
    for eps_b in (0.01, 0.03):
        cells = {
            "interior_feasible": interior,
            "far_outside": _narrow_cell(F(1, 4)),
            "thin_outside": _narrow_cell(thin_y[eps_b]),
        }
        for view_name, matrix in ROTATIONS.items():
            for cell_name, vertices in cells.items():
                fixed.append({
                    "case_id": f"fixed_{eps_b:.2f}_{view_name}_{cell_name}",
                    "family": "fixed_rotated_boundary_control",
                    "cell_kind": cell_name,
                    "view": view_name,
                    "u": _transform(matrix, U),
                    "v": _transform(matrix, V),
                    "epsilon_a_rad": EPS_A,
                    "epsilon_b_rad": eps_b,
                    "vertices": tuple(_transform(matrix, g) for g in vertices),
                })

    rng = np.random.default_rng(20261121)
    varied = []
    accepted = 0
    attempts = 0
    while accepted < 96 and attempts < 10_000:
        attempts += 1
        u = tuple(map(int, rng.integers(-5, 6, size=3)))
        v = tuple(map(int, rng.integers(-5, 6, size=3)))
        if not any(u) or not any(v) or not any(np.cross(u, v)):
            continue
        eps_a = float(rng.choice([0.01, 0.04, 0.1, 0.2]))
        eps_b = eps_a + float(rng.choice([0.0, 0.01, 0.05]))
        if eps_b >= math.pi / 2:
            continue
        vertices = None
        for _ in range(40):
            candidate = tuple(tuple(map(int, rng.integers(-8, 9, size=3))) for _ in range(3))
            if any(not any(g) for g in candidate):
                continue
            if _det3(*candidate):
                vertices = candidate
                break
        if vertices is None:
            continue
        varied.append({
            "case_id": f"varied_seed20261121_{accepted:03d}",
            "family": "fixed_seed_varied_views",
            "cell_kind": "integer_triangle",
            "view": "seeded_integer_pair",
            "u": u, "v": v,
            "epsilon_a_rad": eps_a, "epsilon_b_rad": eps_b,
            "vertices": vertices,
        })
        accepted += 1
    if accepted != 96:
        raise ArithmeticError("Could not generate the registered 96 varied-view cases")
    near_parallel = [{
        "case_id": "control_near_zero_disparity",
        "family": "fallback_control",
        "cell_kind": "narrow_outside",
        "view": "near_parallel",
        "u": (0, 0, 1), "v": (F(1, 1 << 45), 0, 1),
        "epsilon_a_rad": EPS_A, "epsilon_b_rad": EPS_A,
        "vertices": _narrow_cell(F(1, 4)),
    }]
    return fixed + varied + near_parallel


def _json_case(case):
    return {
        **{key: value for key, value in case.items() if key != "vertices" and key not in {"u", "v"}},
        "u": [str(x) for x in case["u"]],
        "v": [str(x) for x in case["v"]],
        "vertices": [[str(x) for x in g] for g in case["vertices"]],
    }


def fixture_bytes():
    return "".join(json.dumps(_json_case(case), sort_keys=True) + "\n" for case in build_cases()).encode()


def _contract():
    input_path = RUN / "public/cases.jsonl"
    return {
        "run_id": RUN_ID,
        "plan_sha256": PLAN_SHA,
        "production_f16_local_sha256": F16_LOCAL_SHA,
        "independent_replay_sha256": REPLAY_SHA,
        "paper_sha256": PAPER_SHA,
        "scope": SCOPE,
        "limits": LIMITS,
        "proposal_margin_bits": list(MARGIN_BITS),
        "case_counts": {"fixed_rotated": 18, "fixed_seed_varied_views": 96,
                         "near_zero_disparity_control": 1, "case_total": 115,
                         "main_comparison": 114,
                         "exact_proposal_contacts": 2, "unsupported_right_angle": 1},
        "seed": 20261121,
        "input_sha256": {str(input_path): sha256(fixture_bytes()).hexdigest()},
        "prior_artifact_sha256": PRIOR,
        "specification": "The fixed specification explicitly bounds claims to proposal halfspaces.",
    }


def _check_hashes(root, files):
    for name, expected in files.items():
        if digest(root / name) != expected:
            raise ValueError(f"Frozen digest differs: {name}")


def _registered(root):
    reg = read(root / REG)
    contract = _contract()
    if any(reg.get(key) != value for key, value in contract.items()):
        raise ValueError("Registration differs from the frozen artificial F16 contract")
    if set(reg["source_sha256"]) != set(SOURCES):
        raise ValueError("Frozen source manifest differs")
    _check_hashes(root, {PLAN: PLAN_SHA, F16_LOCAL: F16_LOCAL_SHA,
                         REPLAY: REPLAY_SHA, PAPER: PAPER_SHA,
                         **PRIOR, **reg["source_sha256"], **reg["input_sha256"]})
    return reg


def _copy_files(source, target, manifest):
    _check_hashes(source, manifest)
    for name in manifest:
        destination = target / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        shutil.copyfile(source / name, destination)
    _check_hashes(target, manifest)


def prepare():
    import scipy

    if any((ROOT / path).exists() or (ROOT / path).is_symlink() for path in (RUN, REG, SNAPSHOT)):
        raise FileExistsError("The registered F16 proposal run already exists")
    _check_hashes(ROOT, {PLAN: PLAN_SHA, F16_LOCAL: F16_LOCAL_SHA,
                         REPLAY: REPLAY_SHA, PAPER: PAPER_SHA, **PRIOR})
    (ROOT / RUN / "public").mkdir(parents=True)
    with (ROOT / RUN / "public/cases.jsonl").open("xb") as handle:
        handle.write(fixture_bytes())
    reg = {**_contract(), "registered_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
           "source_sha256": {name: digest(ROOT / name) for name in SOURCES},
           "environment": {"python": sys.version, "executable": sys.executable,
                           "numpy": np.__version__, "scipy": scipy.__version__}}
    write(ROOT / REG, reg)
    manifest = {PLAN: PLAN_SHA, **PRIOR, **reg["source_sha256"], **reg["input_sha256"]}
    _copy_files(ROOT, ROOT / SNAPSHOT, manifest)
    _registered(ROOT / SNAPSHOT)
    print(f"registered {RUN_ID}: 115 artificial local cells and bounded controls", flush=True)


def _read_cases(path):
    result = []
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        result.append({**row, "u": _as_tuple(row["u"]), "v": _as_tuple(row["v"]),
                       "vertices": tuple(_as_tuple(g) for g in row["vertices"])})
    return result


def _cones(case):
    from dualstar.baselines import f16_local as local

    angles, sine2 = local._angles(case["epsilon_a_rad"], case["epsilon_b_rad"])
    if sine2 is None:
        return None
    # Production TrackletBatch inputs are float arrays. Recreate that boundary
    # before the production proposal is compared with the independent replay.
    u_float = tuple(float(value) for value in case["u"])
    v_float = tuple(float(value) for value in case["v"])
    return local._cone_pair(u_float, v_float, local._rotation(Q), angles, sine2)


def propose_normals(cones, margin_bits):
    """Reproduce the local formula with a registered configurable proposal margin."""
    from dualstar.baselines import f16_local as local

    u, v = local._unit_float(cones.u), local._unit_float(cones.v)
    n = np.cross(u, v)
    cross_norm = np.linalg.norm(n)
    if cross_norm <= 1e-10:
        return ()
    n /= cross_norm
    margin = 2.0 ** -margin_bits
    a, b = (math.sin(angle) + margin for angle in cones.eps)
    w = b*u + a*v
    w_norm = np.linalg.norm(w)
    s = w_norm / cross_norm
    if w_norm == 0 or s >= 1:
        return ()
    m = s * np.cross(n, w / w_norm)
    offset = np.sqrt(1 - s*s) * n
    candidates = (local._vector(m + offset), local._vector(m - offset))
    return tuple(normal for normal in candidates if cones.supports(normal))


def _separator(cones, vertices, normals):
    from dualstar.baselines import f16_local as local

    def check(normal):
        dots = tuple(local._dot(normal, g) for g in vertices)
        if all(value < 0 for value in dots):
            return local.Exclusion(normal, dots)
        return None

    for normal in normals:
        if (proof := check(normal)) is not None:
            return proof
    if len(normals) < 2:
        return None
    a, b = normals
    intercepts = [local._dot(b, g) for g in vertices]
    slopes = [local._dot(a, g) - value for g, value in zip(vertices, intercepts, strict=True)]
    for i, j in combinations(range(len(vertices)), 2):
        if slopes[i] == slopes[j]:
            continue
        t = (intercepts[j] - intercepts[i]) / (slopes[i] - slopes[j])
        if 0 < t < 1:
            normal = tuple(t*x + (1-t)*y for x, y in zip(a, b, strict=True))
            if cones.supports(normal) and (proof := check(normal)) is not None:
                return proof
    return None


def _batch(case):
    from dualstar.schema import TrackletBatch

    u = np.asarray([[tuple(map(float, case["u"]))]], dtype=float)
    v = np.asarray([[tuple(map(float, case["v"]))]], dtype=float)
    return TrackletBatch(
        scene_id="f16_wedge_proposal_artificial",
        epochs=np.array([0]), times_a_s=np.zeros((1, 1)), times_b_s=np.zeros((1, 1)),
        tracklet_ids_a=np.array([10]), tracklet_ids_b=np.array([20]),
        bearing_a=u, bearing_b=v, valid_a=np.ones((1, 1), dtype=bool),
        valid_b=np.ones((1, 1), dtype=bool), sigma_a_rad=np.full((1, 1), 0.01),
        sigma_b_rad=np.full((1, 1), 0.01), input_hash="artificial-only",
    )


def evaluate_case(case):
    from dualstar.baselines import f16_local as local
    from dualstar.evaluation.f16_local_replay import verify_exclusion
    from f16_exact_wedge_cell_20261121 import wedge_triangle_intersects

    cones = _cones(case)
    if cones is None:
        raise ValueError("Unsupported B-angle cases belong in explicit fallback controls")
    production_normals = local._support_normals(cones)
    if production_normals != propose_normals(cones, 30):
        raise ArithmeticError("The reproduced 2^-30 proposal differs from production")
    baseline = local.triangle_upper_bound(_batch(case), Q, case["vertices"],
                                         epsilon_rad=case["epsilon_a_rad"],
                                         epsilon_b_rad=case["epsilon_b_rad"])
    production_proof = baseline.evidence[0, 0, 0].exclusion
    results = {}
    for bits in MARGIN_BITS:
        normals = propose_normals(cones, bits)
        intersects = wedge_triangle_intersects(normals, case["vertices"])
        proof = _separator(cones, case["vertices"], normals)
        replayed = bool(proof and verify_exclusion(
            case["u"], case["v"], Q, case["vertices"], case["epsilon_a_rad"],
            proof.normal_a, epsilon_b_rad=case["epsilon_b_rad"]))
        if (proof is None) != intersects:
            raise ArithmeticError(f"Proposal/separation oracle disagreement: {case['case_id']} {bits}")
        if proof is not None and not replayed:
            raise ArithmeticError(f"Independent rational replay rejected {case['case_id']} {bits}")
        results[str(bits)] = {"normal_count": len(normals), "closed_halfspaces_intersect": intersects,
                              "strict_separator_found": proof is not None,
                              "independent_rational_replay": replayed,
                              "separator_dots": [str(value) for value in proof.generator_dots]
                              if proof is not None else None}
    if (production_proof is not None) != results["30"]["strict_separator_found"]:
        raise ArithmeticError(f"Existing upper bound differs from its exact proposal replay: {case['case_id']}")
    if production_proof is not None and not verify_exclusion(
            case["u"], case["v"], Q, case["vertices"], case["epsilon_a_rad"],
            production_proof.normal_a, epsilon_b_rad=case["epsilon_b_rad"]):
        raise ArithmeticError(f"Existing production proof did not replay: {case['case_id']}")
    return {"case_id": case["case_id"], "family": case["family"],
            "cell_kind": case["cell_kind"], "view": case["view"],
            "epsilon_a_rad": case["epsilon_a_rad"], "epsilon_b_rad": case["epsilon_b_rad"],
            "proposal": results}


def _contact_vertices(normal_a, normal_b):
    contact = (normal_a[1]*normal_b[2] - normal_a[2]*normal_b[1],
               normal_a[2]*normal_b[0] - normal_a[0]*normal_b[2],
               normal_a[0]*normal_b[1] - normal_a[1]*normal_b[0])
    if not any(contact):
        raise ArithmeticError("The two proposed support normals are parallel")
    axis = next(i for i, value in enumerate(contact) if value)
    others = [i for i in range(3) if i != axis]
    unit_i = tuple(F(int(i == others[0])) for i in range(3))
    unit_j = tuple(F(int(i == others[1])) for i in range(3))
    vertices = (contact, tuple(x+y for x, y in zip(contact, unit_i, strict=True)),
                tuple(x+y for x, y in zip(contact, unit_j, strict=True)))
    if not _det3(*vertices):
        raise ArithmeticError("Constructed contact control is degenerate")
    return contact, vertices


def evaluate_controls():
    from dualstar.baselines import f16_local as local
    from dualstar.evaluation.f16_local_replay import verify_exclusion
    from f16_exact_wedge_cell_20261121 import wedge_triangle_intersects

    controls = []
    base_case = {"u": _as_tuple(U), "v": _as_tuple(V), "epsilon_a_rad": EPS_A,
                 "epsilon_b_rad": 0.01}
    cones = _cones(base_case)
    for bits in MARGIN_BITS:
        normals = propose_normals(cones, bits)
        if len(normals) != 2:
            raise ArithmeticError("Expected two support planes for contact control")
        contact, vertices = _contact_vertices(*normals)
        intersects = wedge_triangle_intersects(normals, vertices)
        proof = _separator(cones, vertices, normals)
        replayed = bool(proof and verify_exclusion(U, V, Q, vertices, EPS_A, proof.normal_a,
                                                    epsilon_b_rad=0.01))
        if not intersects or proof is not None or replayed:
            raise ArithmeticError(f"Exact closed-set contact was not conservatively retained: {bits}")
        controls.append({"control_id": f"exact_contact_margin_2^-{bits}",
                         "margin_bits": bits, "contact_vertex": [str(x) for x in contact],
                         "closed_halfspaces_intersect": True, "strict_separator_found": False,
                         "independent_rational_replay": False})

    parallel = next(case for case in build_cases() if case["case_id"] == "control_near_zero_disparity")
    parallel_cones = _cones(parallel)
    if propose_normals(parallel_cones, 30) or propose_normals(parallel_cones, 42):
        raise ArithmeticError("Near-zero-disparity control unexpectedly proposed a separator")
    parallel_result = local.triangle_upper_bound(
        _batch(parallel), Q, parallel["vertices"], epsilon_rad=EPS_A, epsilon_b_rad=EPS_A)
    if parallel_result.evidence[0, 0, 0].status != "unknown":
        raise ArithmeticError("Near-zero-disparity fallback changed from unknown")
    controls.append({"control_id": parallel["case_id"], "production_status": "unknown",
                     "proposal_normal_count": 0, "strict_separator_found": False})

    right_angle = local.triangle_upper_bound(
        _batch(parallel), Q, parallel["vertices"], epsilon_rad=EPS_A, epsilon_b_rad=math.pi/2)
    if right_angle.evidence[0, 0, 0].status != "unknown":
        raise ArithmeticError("Unsupported right-angle threshold did not remain unknown")
    controls.append({"control_id": "control_b_threshold_pi_over_2",
                     "production_status": "unknown", "strict_separator_found": False})
    return controls


def evaluate(root):
    reg = _registered(root)
    cases = _read_cases(root / next(iter(reg["input_sha256"])))
    if len(cases) != 115:
        raise ValueError(f"Expected 115 frozen cases, got {len(cases)}")
    evaluated = [evaluate_case(case) for case in cases]
    controls = evaluate_controls()
    counts = {}
    for bits in MARGIN_BITS:
        rows = [row["proposal"][str(bits)] for row in evaluated]
        counts[str(bits)] = {
            "halfspace_intersections": sum(row["closed_halfspaces_intersect"] for row in rows),
            "strict_exclusions_replayed": sum(row["independent_rational_replay"] for row in rows),
            "no_proposed_normals": sum(row["normal_count"] == 0 for row in rows),
        }
    newly_excluded = sum(
        row["proposal"]["30"]["closed_halfspaces_intersect"]
        and row["proposal"]["42"]["strict_separator_found"] for row in evaluated)
    exclusions_lost = sum(
        row["proposal"]["30"]["strict_separator_found"]
        and not row["proposal"]["42"]["strict_separator_found"] for row in evaluated)
    thin = [row for row in evaluated if row["cell_kind"] == "thin_outside"]
    if len(thin) != 6 or any(
        not row["proposal"]["30"]["closed_halfspaces_intersect"]
        or not row["proposal"]["42"]["strict_separator_found"] for row in thin):
        raise ArithmeticError("The six registered thin-boundary controls did not reproduce")
    if counts["30"]["strict_exclusions_replayed"] < counts["42"]["strict_exclusions_replayed"]:
        raise ArithmeticError("The expected bounded proposal direction was reversed")
    return {
        "status": "PASS_ARTIFICIAL_PROPOSAL_COMPARISON",
        "run_id": RUN_ID,
        "scope": SCOPE,
        "registration_sha256": digest(root / REG),
        "input_sha256": reg["input_sha256"],
        "source_sha256": reg["source_sha256"],
        "case_count": len(evaluated),
        "case_family_counts": {"fixed_rotated": 18, "fixed_seed_varied_views": 96,
                                "near_zero_disparity_control": 1},
        "proposal_counts": counts,
        "new_tight_exclusions_vs_current": newly_excluded,
        "current_exclusions_not_recovered_by_tight_proposal": exclusions_lost,
        "controls": controls,
        "cases": evaluated,
        "solver_runs": 0,
        "pose_searches": 0,
        "dev_runs": 0,
        "calibration_runs": 0,
        "test_runs": 0,
        "truth_read": False,
        "production_source_modified": False,
        "formal_reference_admitted": False,
        "pilot32_eligible": False,
    }


def worker():
    analysis = evaluate(ROOT)
    write(ROOT / RUN / "analysis.json", analysis)
    print(f"cases={analysis['case_count']} new_tight_exclusions="
          f"{analysis['new_tight_exclusions_vs_current']} "
          f"replayed={analysis['proposal_counts']['42']['strict_exclusions_replayed']}", flush=True)


def run(*, compare=False):
    from dualstar.evaluation.process_supervisor import supervise

    reg = _registered(ROOT)
    manifest = {PLAN: PLAN_SHA, **PRIOR, str(REG): digest(ROOT / REG),
                **reg["source_sha256"], **reg["input_sha256"]}
    with tempfile.TemporaryDirectory(prefix="shuangxing-f16-wedge-proposal-") as tmp:
        staged = Path(tmp)
        _copy_files(ROOT / SNAPSHOT, staged, manifest)
        _registered(staged)
        bootstrap = ("import runpy,sys; sys.path[:0] = ['dualstar_assoc','reports']; "
                     f"runpy.run_path({SCRIPT!r},run_name='__main__')")
        monitor = staged / "monitor" if compare else ROOT / RUN / "monitor"
        receipt = supervise([sys.executable, "-I", "-B", "-c", bootstrap, "worker"], monitor,
                            wall_time_s=LIMITS["wall_seconds"], max_rss_mib=LIMITS["sampled_rss_mib"],
                            cwd=staged)
        if not compare:
            write(ROOT / RUN / "supervisor_receipt.json", receipt)
        if not receipt["worker_output_eligible_for_validation"]:
            raise RuntimeError(f"Frozen artificial comparison ineligible: {receipt['reason']}")
        analysis = staged / RUN / "analysis.json"
        output = read(analysis)
        if output["status"] != "PASS_ARTIFICIAL_PROPOSAL_COMPARISON":
            raise RuntimeError("Artificial proposal comparison failed its assertions")
        _check_hashes(ROOT, manifest)
        analysis_sha = digest(analysis)
        publication = {"analysis_sha256": analysis_sha,
                       "registration_sha256": manifest[str(REG)],
                       "supervisor_receipt_sha256": digest(ROOT / RUN / "supervisor_receipt.json")}
        if compare:
            if (read(ROOT / RUN / "artifact_manifest.json") != publication
                    or digest(ROOT / RUN / "analysis.json") != analysis_sha):
                raise ValueError("Clean frozen replay differs from the registered result")
            final = {"status": "PASS", "clean_frozen_snapshot": True,
                     "byte_for_byte_clean_replay": True, **publication}
            path = ROOT / RUN / "verification.json"
            if path.exists():
                if read(path) != final:
                    raise ValueError("Existing verification differs from clean replay")
            else:
                write(path, final)
            print("clean frozen replay byte-for-byte PASS", flush=True)
        else:
            _copy_files(staged, ROOT, {str(RUN / "analysis.json"): analysis_sha})
            write(ROOT / RUN / "artifact_manifest.json", publication)
            print(f"bounded artificial F16 comparison PASS ({receipt['elapsed_s']:.2f}s)", flush=True)


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "worker", "run", "verify"))
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "worker":
        worker()
    elif args.action == "run":
        run()
    else:
        run(compare=True)


if __name__ == "__main__":
    main()
