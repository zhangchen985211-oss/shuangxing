"""Artificial-only replay: local pose quality is not a mapping uniqueness test."""

from datetime import datetime
from fractions import Fraction as F
from hashlib import sha256
from itertools import permutations
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "20261121_quality_ambiguity_v2"
RUN = Path("runs")/RUN_ID
REG = Path("reports")/f"{RUN_ID}_registration.json"
SNAPSHOT = Path("reports/reproducibility")/RUN_ID
SCRIPT = "reports/audit_quality_ambiguity_20261121_v2.py"
PLAN = "技术实施方案_从零实现_完整版_20261117.md"
PLAN_SHA = "1145dad6b5d8f3333e97de6f1d0d1595bacb794cbda6c3652be2aa5e724f2da2"
QUALITY = "dualstar_assoc/dualstar/evaluation/quality_replay.py"
QUALITY_SHA = "dbf73fafa7f096e14da4f9837d60e44cb6821c833df6a6b118a29ee4a9752a7b"
PRIOR = "20261121_quality_ambiguity_v1"
PRIOR_FAILURE = {
    f"reports/{PRIOR}_registration.json": "f7465f1dc4951c3ef9ada74122e721d939e22ed1daf042a823030046244aae09",
    f"runs/{PRIOR}/supervisor_receipt.json": "69afac95bc3ea1cdb3eab18d8b81ed270a1e6f9c0ea0d55ce1ad281c6ee621fc",
    f"runs/{PRIOR}/monitor/stderr.log": "fdfb9b473ddcebb98566b06021bb32fcb4e60e7da0a91af9d0e142b0d846d687",
}
SOURCES = (SCRIPT, "reports/test_quality_ambiguity_20261121_v2.py",
           "reports/run_quality_ambiguity_20261121_v2_screen.sh", "reports/局部质量与映射歧义人工对照规格_20261121.md",
           "dualstar_assoc/tests/test_quality_replay.py",
           "dualstar_assoc/dualstar/__init__.py", "dualstar_assoc/dualstar/evaluation/__init__.py", QUALITY,
           *(f"dualstar_assoc/dualstar/evaluation/{module}.py" for module in
             ("exact_candidate_replay", "exact_bound_replay", "assignment_verifier", "process_supervisor")))
LIMITS = {"wall_seconds": 60, "sampled_rss_mib": 2048, "blas_openmp_threads": 1}
SCOPE = "One analytic symmetry counterexample and one paired control; no threshold fitting, solver, or held-out evaluation."
AXES = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
IDENTITY = (0, 1, 2, 3, 4)
HALF_TURN = (1, 0, 3, 2, 4)
CASES = {
    "symmetric": {"identity": IDENTITY, "half_turn": HALF_TURN},
    "broken_symmetry": {"identity": IDENTITY},
}


def digest(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular file: {path}")
    return sha256(path.read_bytes()).hexdigest()


def write(path, value):
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(text+"\n")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_hashes(root, files):
    for name, expected in files.items():
        if digest(root/name) != expected:
            raise ValueError(f"Frozen digest differs: {name}")


def fixture_bytes(case):
    if case not in CASES:
        raise ValueError("Unknown artificial case")
    rows = []
    for epoch, (p, q, z) in enumerate((
            ((1., .75, 4.), (.5, -1.25, 5.5), 6.),
            ((1.375, .375, 5.), (.25, -1.125, 5.), 4.75),
            ((1.125, 1.125, 4.5), (.625, -.875, 6.), 5.))):
        def turned(v):
            return -v[0], -v[1], v[2]

        points_b = [p, turned(p), q, turned(q), (0., 0., z)]
        if case == "broken_symmetry":
            points_b[0] = (p[0], p[1]+.125, p[2])
        for camera, offset, base in (("A", -1., 10), ("B", 0., 100)):
            for i, (x, y, depth) in enumerate(points_b):
                coords = (x+offset, y, depth)
                # Dyadic common factor leaves the direction exactly unchanged.
                scale = round((1 << 40)/math.sqrt(sum(c*c for c in coords)))/(1 << 40)
                rows.append({"epoch": epoch, "camera": camera, "tracklet": base+i,
                             "bearing": [c*scale for c in coords], "sigma_rad": .001,
                             "frame_time_s": float(epoch)})
    return "".join(json.dumps(row, sort_keys=True)+"\n" for row in rows).encode("utf-8")


def _input(case):
    return RUN/"public"/f"{case}.jsonl"


def _pose(witness):
    if witness == "identity":
        return [1., 0., 0., 0.], [1., 0., 0.]
    if witness == "half_turn":
        return [0., 0., 0., 1.], [-1., 0., 0.]
    raise ValueError("Unknown registered witness")


def _contract():
    return {"run_id": RUN_ID, "plan_sha256": PLAN_SHA, "scope": SCOPE, "limits": LIMITS,
            "witnesses": {case: {name: {"mapping_columns": list(mapping), "q_bar": _pose(name)[0],
                                          "t_bar": _pose(name)[1]} for name, mapping in witnesses.items()}
                          for case, witnesses in CASES.items()},
            "inputs_sha256": {str(_input(case)): sha256(fixture_bytes(case)).hexdigest() for case in CASES},
            "prior_failure_sha256": PRIOR_FAILURE,
            "revision": "Parse only the exact lower/upper endpoints, not float display fields. Inputs and witnesses unchanged.",
            "prior_observations": ("V1 failed before publishing analysis; a read-only debugging call to the existing "
                                   "quality replay displayed zero objective and rank five for both symmetric witnesses. "
                                   "No competitor counts or paired control results were used to choose this revision."),
            "quality_thresholds_frozen": False}


def _registered(root):
    reg = read(root/REG)
    if (any(reg.get(key) != value for key, value in _contract().items())
            or set(reg["source_sha256"]) != set(SOURCES) or reg["source_sha256"][QUALITY] != QUALITY_SHA):
        raise ValueError("Registration differs from the artificial quality contract")
    check_hashes(root, {PLAN: PLAN_SHA, **PRIOR_FAILURE, **reg["inputs_sha256"], **reg["source_sha256"]})
    prior = read(root/f"reports/{PRIOR}_registration.json")
    if (prior["witnesses"] != reg["witnesses"]
            or {name.replace(RUN_ID, PRIOR): value for name, value in reg["inputs_sha256"].items()}
            != prior["inputs_sha256"]):
        raise ValueError("The revised run did not retain the exact v1 inputs and witnesses")
    return reg


def _copy_files(source, target, manifest):
    check_hashes(source, manifest)
    for name in manifest:
        destination = target/name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        shutil.copyfile(source/name, destination)
    check_hashes(target, manifest)


def prepare():
    import numpy as np

    if any((ROOT/p).exists() or (ROOT/p).is_symlink() for p in (RUN, REG, SNAPSHOT)):
        raise FileExistsError("The artificial quality run was already registered")
    check_hashes(ROOT, {PLAN: PLAN_SHA, QUALITY: QUALITY_SHA, **PRIOR_FAILURE})
    reg = {**_contract(), "registered_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
           "source_sha256": {name: digest(ROOT/name) for name in SOURCES},
           "environment": {"python": sys.version, "executable": sys.executable, "numpy": np.__version__}}
    (ROOT/RUN/"public").mkdir(parents=True)
    for case in CASES:
        with (ROOT/_input(case)).open("xb") as handle:
            handle.write(fixture_bytes(case))
    write(ROOT/REG, reg)
    _copy_files(ROOT, ROOT/SNAPSHOT, {PLAN: PLAN_SHA, str(REG): digest(ROOT/REG), **PRIOR_FAILURE,
                                       **reg["source_sha256"], **reg["inputs_sha256"]})
    _registered(ROOT/SNAPSHOT)
    print(f"registered {RUN_ID}: 2 fixed N5/K3 fixtures; no quality thresholds", flush=True)


def _rational_rank(rows):
    """Row echelon rank of exact observed values; no singular-value tolerance."""
    basis = {}
    for row in rows:
        vector = [F(value) for value in row]
        for pivot, direction in sorted(basis.items()):
            scale = vector[pivot]
            if scale:
                vector = [x-scale*y for x, y in zip(vector, direction, strict=True)]
        for pivot, value in enumerate(vector):
            if value:
                basis[pivot] = [x/value for x in vector]
                break
    return len(basis)


def _raw_table(path):
    rows = [json.loads(line, parse_float=lambda x: F.from_float(float(x)))
            for line in path.read_text(encoding="utf-8").splitlines()]
    raw = {(row["epoch"], row["camera"], row["tracklet"]): tuple(row["bearing"]) for row in rows}
    expected = {(epoch, camera, base+i) for epoch in range(3) for camera, base in (("A", 10), ("B", 100))
                for i in range(5)}
    if len(rows) != len(raw) or set(raw) != expected:
        raise ValueError("Unexpected observation roster")
    return raw


def _ray_pairs(raw, mapping):
    return [(raw[epoch, "A", 10+i], raw[epoch, "B", 100+j])
            for epoch in range(3) for i, j in enumerate(mapping)]


def _cross(a, b):
    return tuple(a[i]*b[j]-a[j]*b[i] for i, j in ((1, 2), (2, 0), (0, 1)))


def _dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def _jacobian_at_zero(raw, mapping, witness):
    sign = 1 if witness == "identity" else -1
    t = (sign, 0, 0)
    pairs = _ray_pairs(raw, mapping)
    rows = []
    for a, b in pairs:
        u = (sign*a[0], sign*a[1], a[2])
        if _dot(b, _cross(t, u)) != 0:
            raise ArithmeticError("The independent unnormalized residual is nonzero")
        rows.append([*(_dot(b, _cross(t, _cross(axis, u))) for axis in AXES),
                     _dot(b, _cross(AXES[1], u)), _dot(b, _cross(_cross(t, AXES[1]), u))])
    return rows


def _rank_competitors(raw):
    return [{"mapping_columns": list(mapping),
             "epipolar_design_rank": _rational_rank([[v*u for v in b for u in a]
                                                       for a, b in _ray_pairs(raw, mapping)])}
            for mapping in permutations(IDENTITY) if mapping != IDENTITY]


def _fraction(item):
    return F(int(item["numerator"]), int(item["denominator"]))


def _has_zero_objective(interval):
    return all(_fraction(interval[side]) == 0 for side in ("lower", "upper"))


def _quality_case(path, input_sha, raw, name, mapping):
    from dualstar.evaluation.quality_replay import replay_quality

    mapping_ids = [[10+i, 100+j] for i, j in enumerate(mapping)]
    q, t = _pose(name)
    result = replay_quality(path, mapping_ids, q, t, expected_input_sha256=input_sha)
    candidate, spectrum = result["candidate_replay"], result["pose_spectrum"]
    rank = _rational_rank(_jacobian_at_zero(raw, mapping, name))
    if (rank != 5 or not spectrum or spectrum["rank_five_proved"] is not True
            or candidate["feasible_upper_bound_proved"] is not True
            or not _has_zero_objective(candidate["J_interval"])
            or result["quality_policy"]["status"] != "QUALITY_THRESHOLDS_UNFROZEN"
            or result["quality_policy"]["passed"] is not False
            or any(result[key] is not False for key in ("calibrated_quality_gates_applied", "confirmed_match",
                                                       "pruning", "coverage_closed", "interval_certified"))):
        raise ArithmeticError(f"The frozen witness did not satisfy its quality-only contract: {name}")
    depth_min = min(_fraction(row[side]["lower"]) for row in candidate["depths"] for side in ("depth_a", "depth_b"))
    return {"mapping_columns": list(mapping), "exact_raw_jacobian_rank": rank,
            "min_depth_lower_exact": str(depth_min), "quality_replay": result}


def worker():
    reg = _registered(ROOT)
    summaries = {}
    for case, witnesses in CASES.items():
        rel = _input(case)
        path = ROOT/rel
        raw = _raw_table(path)
        reports = {name: _quality_case(path, reg["inputs_sha256"][str(rel)], raw, name, mapping)
                   for name, mapping in witnesses.items()}
        if case == "symmetric":
            # A proper half-turn conjugates the residual; the orthonormal
            # perturbation coordinates differ only by these column signs.
            for epoch in range(3):
                for i, j in enumerate(HALF_TURN):
                    x, y, z = raw[epoch, "B", 100+i]
                    if raw[epoch, "B", 100+j] != (-x, -y, z):
                        raise ArithmeticError("The B ray permutation is not an exact half-turn")
            base = _jacobian_at_zero(raw, IDENTITY, "identity")
            rotated = _jacobian_at_zero(raw, HALF_TURN, "half_turn")
            if [[v*s for v, s in zip(row, (-1, -1, 1, -1, -1), strict=True)] for row in base] != rotated:
                raise ArithmeticError("Half-turn Jacobian differs beyond the registered column signs")
        candidates = _rank_competitors(raw)
        excluded = sum(row["epipolar_design_rank"] == 9 for row in candidates)
        symmetric_rival = next(row for row in candidates if row["mapping_columns"] == list(HALF_TURN))
        if len(candidates) != 119 or (case == "symmetric" and symmetric_rival["epipolar_design_rank"] == 9):
            raise ArithmeticError("The rank comparison disagrees with the witness roster")
        summaries[case] = {"input_sha256": reg["inputs_sha256"][str(rel)], "witnesses": reports,
                           "competitor_count": len(candidates), "strict_exclusions_at_zero": excluded,
                           "unresolved_count": len(candidates)-excluded, "competitors": candidates,
                           "unique_mapping_proved_at_zero": excluded == len(candidates),
                           "two_feasible_zero_cost_mappings": case == "symmetric"}
        print(f"{case}: {len(reports)} exact rank-5 witnesses; {excluded}/119 competitors excluded", flush=True)
    write(ROOT/RUN/"analysis.json", {"status": "PASS", "run_id": RUN_ID, "scope": SCOPE,
                                    "half_turn_jacobian_sign_relation_exact": True,
                                    "quality_thresholds_frozen": False, "confirmed_match": False,
                                    "pilot32_eligible": False, "cases": summaries})


def run(*, compare=False):
    from dualstar.evaluation.process_supervisor import supervise

    reg = _registered(ROOT)
    manifest = {PLAN: PLAN_SHA, str(REG): digest(ROOT/REG), **PRIOR_FAILURE,
                **reg["source_sha256"], **reg["inputs_sha256"]}
    with tempfile.TemporaryDirectory(prefix="shuangxing-quality-ambiguity-") as tmp:
        staged = Path(tmp)
        _copy_files(ROOT/SNAPSHOT, staged, manifest)
        _registered(staged)
        bootstrap = ("import runpy,sys; sys.path[:0] = ['dualstar_assoc','reports']; "
                     f"runpy.run_path({SCRIPT!r},run_name='__main__')")
        monitor = staged/"monitor" if compare else ROOT/RUN/"monitor"
        receipt = supervise([sys.executable, "-I", "-B", "-c", bootstrap, "worker"], monitor,
                            wall_time_s=LIMITS["wall_seconds"], max_rss_mib=LIMITS["sampled_rss_mib"], cwd=staged)
        if not compare:
            write(ROOT/RUN/"supervisor_receipt.json", receipt)
        if not receipt["worker_output_eligible_for_validation"]:
            raise RuntimeError(f"Artificial replay ineligible: {receipt['reason']}")
        analysis = staged/RUN/"analysis.json"
        if read(analysis)["status"] != "PASS":
            raise RuntimeError("Artificial quality diagnostics did not pass")
        check_hashes(ROOT, manifest)
        analysis_sha = digest(analysis)
        publication = {"analysis_sha256": analysis_sha, "registration_sha256": manifest[str(REG)],
                       "supervisor_receipt_sha256": digest(ROOT/RUN/"supervisor_receipt.json")}
        if compare:
            if (read(ROOT/RUN/"artifact_manifest.json") != publication
                    or digest(ROOT/RUN/"analysis.json") != analysis_sha):
                raise ValueError("Clean replay differs from the recorded analysis")
            final = {"status": "PASS", "clean_frozen_snapshot": True,
                     "byte_for_byte_clean_replay": True, **publication}
            path = ROOT/RUN/"verification.json"
            if path.exists():
                if read(path) != final:
                    raise ValueError("Existing verification record differs from the clean replay")
            else:
                write(path, final)
            print("clean replay byte-for-byte PASS", flush=True)
        else:
            _copy_files(staged, ROOT, {str(RUN/"analysis.json"): analysis_sha})
            write(ROOT/RUN/"artifact_manifest.json", publication)
            print(f"artificial local-quality comparison PASS ({receipt['elapsed_s']:.2f}s)", flush=True)


if __name__ == "__main__":
    {"prepare": prepare, "worker": worker, "run": run, "verify": lambda: run(compare=True)}[sys.argv[1]]()
