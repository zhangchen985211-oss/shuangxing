"""Artificial bridge from fixed-pose F16 wedges to product-cell replay."""

import argparse
from datetime import datetime
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
from zoneinfo import ZoneInfo

import audit_f16_original_wedge_20261121_v2 as original
import audit_f16_wedge_proposal_20261121_v2 as proposal
from f16_wedge_bracket_20261121 import bracket_wedge

from dualstar.baselines.f16_coverage import _ledger
from dualstar.baselines.f16_search import batch_from_case, propose_cell
from dualstar.evaluation.f16_cell_replay import rotation_margin, verify_cell_exclusion
from dualstar.evaluation.f16_local_replay import verify_witness
from dualstar.f16_search_contract import SearchCase, read_vector

ROOT = Path(__file__).resolve().parents[1]
RUN = Path("runs/20261121_f16_wedge_rotation_bridge_v1")
REG = Path("reports") / f"{RUN.name}_registration.json"
SNAPSHOT = Path("reports/reproducibility") / RUN.name
INPUT = RUN / "public/cases.jsonl"
SCRIPT = "reports/audit_f16_wedge_rotation_bridge_20261121.py"
TEST = "reports/test_f16_wedge_rotation_bridge_20261121.py"
RUNNER = "reports/run_f16_wedge_rotation_bridge_20261121_screen.sh"
SPEC = "reports/F16楔形旋转盒桥接人工预检规格_20261121.md"
SOURCE_PATH = tuple(
    path.relative_to(ROOT).as_posix()
    for path in sorted((ROOT / "dualstar_assoc/dualstar").rglob("*.py"))
    if "__pycache__" not in path.parts
)
ORIGINAL_REG = str(original.REG)
ORIGINAL_ANALYSIS = str(original.RUN / "analysis.json")
ORIGINAL_VERIFICATION = str(original.RUN / "verification.json")
ORIGINAL_MANIFEST = str(original.RUN / "artifact_manifest.json")
ORIGINAL_REG_SHA = "56ab61b3bde85cdd0ff6c129b64dffd8140d2e15ea75143623d6d7f454ed1b4c"
ORIGINAL_ANALYSIS_SHA = "41e00c17f78019efdd1ffb75979bd1981ecece20d113371977914924e6eca010"
ORIGINAL_VERIFICATION_SHA = "225a1b8109cd10d320dfce04cd3e4590dc23998bdf16beee0f1504829ffa97b1"
ORIGINAL_MANIFEST_SHA = "dbf9ea2c2bda134ece4d469ad0e94f29e9c7d377882c99c93ea378fe7ffffdeb"
PAIRINGS = (
    ((0, 0, 1), (-3, 0, 4)),
    ((0, 0, -1), (3, 0, -4)),
    ((1, 2, 5), (-2, 3, 5)),
    ((2, -1, 4), (1, 3, -2)),
)
EPSILONS = (0.01, 0.03)
WIDTHS = (F(1, 16), F(1, 64), F(1, 256), F(1, 1024))
LIMITS = {"wall_seconds": 120, "sampled_rss_mib": 2048, "blas_openmp_threads": 1}

PARENTS = {
    **original.PARENTS,
    ORIGINAL_REG: ORIGINAL_REG_SHA,
    ORIGINAL_ANALYSIS: ORIGINAL_ANALYSIS_SHA,
    ORIGINAL_VERIFICATION: ORIGINAL_VERIFICATION_SHA,
    ORIGINAL_MANIFEST: ORIGINAL_MANIFEST_SHA,
}
SOURCES = tuple(dict.fromkeys((
    SCRIPT, TEST, RUNNER, SPEC,
    original.SCRIPT, original.TEST, original.RUNNER, original.SPEC,
    "reports/f16_wedge_bracket_20261121.py",
    proposal.SCRIPT, proposal.TEST,
    "reports/run_f16_wedge_proposal_20261121_v2_screen.sh",
    "reports/F16楔形提议裕量人工对照修正规格_20261121.md",
    proposal.base.SCRIPT, proposal.base.TEST, proposal.base.RUNNER, proposal.base.SPEC,
    "dualstar_assoc/pyproject.toml",
    "dualstar_assoc/tests/test_f16_local.py", "dualstar_assoc/tests/test_f16_coverage.py",
    "dualstar_assoc/tests/test_f16_search.py", "dualstar_assoc/tests/test_f16_search_checkpoint.py",
    "dualstar_assoc/tests/test_f16_public.py", "dualstar_assoc/tests/test_f16_public_adaptation.py",
    "reports/test_f16_wedge_boundary_20261121.py",
    "reports/test_f16_wedge_proposal_20261121.py",
    "reports/test_f16_wedge_proposal_20261121_v2.py",
    "docs/f16_spec.md",
    *SOURCE_PATH,
)))
CONTRACT = {
    "run_id": RUN.name,
    "scope": (
        "Fixed artificial one-edge product cells only. Checks search-proposed separators "
        "against the independent full rotation-box and spherical-triangle replay. No dataset, "
        "multi-edge search, association solver, training, Dev, calibration, test, or truth."
    ),
    "case_counts": {"ray_pairs": 4, "angle_thresholds": 2, "rotation_widths": 4,
                     "translation_root_cells": 8, "product_cells": 256,
                     "finite_witness_control_cells": 4},
    "ray_pair_seed": "fixed_integer_control_roster_v1",
    "epsilon_rad": list(EPSILONS),
    "rotation_halfwidth_normalized_axis_angle": [[w.numerator, w.denominator] for w in WIDTHS],
    "translation_domain": "eight exact S2 octant root triangles from f16_coverage._ledger",
    "limits": LIMITS,
    "input_sha256": {},
    "parent_sha256": PARENTS,
    "fixed_pose_reference": "Fredriksson equal-threshold equations (2)-(4), frozen analytic v2",
    "acceptance": (
        "Every search proposal accepted only if verify_cell_exclusion independently proves "
        "the whole product cell; uncertain cells remain retained. A center-pose finite witness "
        "must survive all four translation root cells containing its -x direction."
    ),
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


def check_hashes(root, files):
    for name, expected in files.items():
        if digest(root / name) != expected:
            raise ValueError(f"Frozen digest differs: {name}")


def _fixture_rows():
    rows = []
    for pair_index, (u, v) in enumerate(PAIRINGS):
        for epsilon_index, epsilon in enumerate(EPSILONS):
            for width_index, width in enumerate(WIDTHS):
                for root_index in range(8):
                    rows.append({
                        "case_id": f"p{pair_index}_e{epsilon_index}_w{width_index}_r{root_index:02}",
                        "pair_index": pair_index,
                        "u": list(u),
                        "v": list(v),
                        "epsilon_rad": epsilon,
                        "rotation_halfwidth": [width.numerator, width.denominator],
                        "translation_root": f"R{root_index:02}",
                    })
    return rows


def fixture_bytes():
    return "".join(json.dumps(row, sort_keys=True) + "\n" for row in _fixture_rows()).encode()


def _cell(row, ledger):
    cell = dict(ledger["nodes"][row["translation_root"]])
    width = F(*row["rotation_halfwidth"])
    cell["rotation_lower"] = [[-width.numerator, width.denominator]] * 3
    cell["rotation_upper"] = [[width.numerator, width.denominator]] * 3
    return cell


def _case(row):
    return SearchCase(
        name=row["case_id"],
        bearing_a=((tuple(row["u"]),),),
        bearing_b=((tuple(row["v"]),),),
        epsilon_rad=row["epsilon_rad"],
        mode="first_epoch",
        split_budget=0,
        pose_budget=0,
        cell_budget=0,
    )


def _center_wedge_status(row, cell):
    vertices_by_key = {
        key: tuple((1 if key[1] == "+" else -1) if axis == key[0] else 0 for axis in "xyz")
        for key in cell["translation_vertices"]
    }
    vertices = tuple(vertices_by_key[key] for key in cell["translation_vertices"])
    case = {
        "u": tuple(row["u"]),
        "v": tuple(row["v"]),
        "epsilon_a_rad": row["epsilon_rad"],
        "epsilon_b_rad": row["epsilon_rad"],
    }
    normals = original._paper_equal_normals(case)
    if normals["status"] != "supported":
        return normals["status"]
    return original.classify(normals["normals"], vertices)["status"]


def evaluate_case(row, ledger):
    from dualstar.baselines.f16_coverage import _ledger as make_ledger

    if set(row) != {"case_id", "pair_index", "u", "v", "epsilon_rad",
                    "rotation_halfwidth", "translation_root"}:
        raise ValueError("Unexpected bridge fixture fields")
    if tuple(row["u"]) != PAIRINGS[row["pair_index"]][0] or tuple(row["v"]) != PAIRINGS[row["pair_index"]][1]:
        raise ValueError("Fixture rays differ from the registered roster")
    # Rebuild the partition in the worker instead of trusting supplied root geometry.
    root_ledger = make_ledger({})
    if root_ledger["nodes"][row["translation_root"]] != ledger["nodes"][row["translation_root"]]:
        raise ValueError("Root translation cell differs from the frozen coverage producer")
    cell = _cell(row, root_ledger)
    case = _case(row)
    batch = batch_from_case(case)
    evidence = propose_cell(case, batch, row["translation_root"], cell, root_ledger["midpoints"])
    quaternion = read_vector(evidence["quaternion_wxyz"], 4)
    statuses = []
    accepted = []
    for proposal_row in evidence["exclusions"]:
        if proposal_row["key"] != [0, 0, 0]:
            raise ValueError("One-edge proposal has an unexpected evidence key")
        normal = read_vector(proposal_row["normal_a"], 3)
        valid = verify_cell_exclusion(
            row["u"], row["v"], quaternion, cell, root_ledger["midpoints"], row["epsilon_rad"], normal
        )
        statuses.append(valid)
        accepted.append(proposal_row)
    if not all(statuses):
        raise ArithmeticError(f"Independent whole-cell replay rejected {row['case_id']}")
    bracket = bracket_wedge(
        row["u"], row["v"],
        tuple(tuple((1 if key[1] == "+" else -1) if axis == key[0] else 0
                    for axis in "xyz") for key in cell["translation_vertices"]),
        row["epsilon_rad"], row["epsilon_rad"],
    )
    center_status = _center_wedge_status(row, cell)
    if bracket["status"] != center_status:
        raise ArithmeticError(f"Interval bracket disagrees with paper replay: {row['case_id']}")
    return {
        **row,
        "center_pose_paper_wedge_status": center_status,
        "center_pose_interval_bracket_status": bracket["status"],
        "proposal_count": len(evidence["exclusions"]),
        "whole_product_cell_replay_count": sum(statuses),
        "all_proposals_independently_accepted": all(statuses),
        "certificates": accepted,
        "rotation_margin_rad_upper": str(rotation_margin(cell, quaternion).halfwidth_upper_rad),
    }


def evaluate_witness_control():
    u, v = PAIRINGS[0]
    epsilon = EPSILONS[0]
    quaternion = (1, 0, 0, 0)
    baseline = (-1, 0, 0)
    point = (0, 0, F(4, 3))
    if not verify_witness(u, v, quaternion, baseline, epsilon, point):
        raise ArithmeticError("The registered finite-point control did not replay")
    ledger = _ledger({})
    width = WIDTHS[-1]
    retained_roots = []
    for root_id in ("R00", "R01", "R02", "R03"):
        cell = dict(ledger["nodes"][root_id])
        cell["rotation_lower"] = [[-width.numerator, width.denominator]] * 3
        cell["rotation_upper"] = [[width.numerator, width.denominator]] * 3
        case = SearchCase(
            name=f"witness_{root_id.lower()}",
            bearing_a=((u,),), bearing_b=((v,),), epsilon_rad=epsilon,
            mode="first_epoch", split_budget=0, pose_budget=0, cell_budget=0,
        )
        evidence = propose_cell(case, batch_from_case(case), root_id, cell, ledger["midpoints"])
        statuses = [
            verify_cell_exclusion(
                u, v, read_vector(evidence["quaternion_wxyz"], 4), cell, ledger["midpoints"], epsilon,
                read_vector(item["normal_a"], 3),
            )
            for item in evidence["exclusions"]
        ]
        if any(statuses):
            raise ArithmeticError(f"A known feasible boundary witness was excluded in {root_id}")
        retained_roots.append({"translation_root": root_id, "proposal_count": len(statuses),
                               "accepted_exclusions": sum(statuses)})
    return {
        "control_id": "finite_witness_shared_translation_root_boundary",
        "finite_witness_independently_replayed": True,
        "quaternion_wxyz": [[1, 1], [0, 1], [0, 1], [0, 1]],
        "baseline_a": [str(value) for value in baseline],
        "point_a": [str(value) for value in point],
        "rotation_halfwidth": [width.numerator, width.denominator],
        "adjacent_translation_roots": retained_roots,
        "all_witness_cells_retained": True,
    }


def evaluate_fixed_bracket_crosscheck(root):
    reference = read(root / ORIGINAL_ANALYSIS)
    reference_rows = {row["case_id"]: row for row in reference["cases"]}
    cases = proposal.base._read_cases(root / original.PROPOSAL_INPUT)
    if len(cases) != 115 or set(reference_rows) != {case["case_id"] for case in cases}:
        raise ValueError("Fixed-pose paper reference roster differs")
    counts = {name: 0 for name in ("intersect", "disjoint", "unsupported", "unresolved")}
    for case in cases:
        outcome = bracket_wedge(
            case["u"], case["v"], case["vertices"],
            case["epsilon_a_rad"], case["epsilon_b_rad"],
        )
        expected = reference_rows[case["case_id"]]["original_wedge"]["intersection"]["status"]
        if outcome["status"] != expected:
            raise ArithmeticError(
                f"Rational interval and frozen fixed-pose reference differ: {case['case_id']} "
                f"{expected} != {outcome['status']}"
            )
        counts[outcome["status"]] += 1
    return {
        "case_count": len(cases),
        "status_counts": counts,
        "all_cases_match_frozen_high_precision_reference": True,
        "scope_note": "Halfspace intersection only; not finite-point feasibility or a search certificate.",
    }


def prepare(root=ROOT):
    if any((root / path).exists() or (root / path).is_symlink() for path in (RUN, REG, SNAPSHOT)):
        raise FileExistsError("The rotation bridge run already exists")
    check_hashes(root, PARENTS)
    sources = {name: digest(root / name) for name in SOURCES}
    cases = fixture_bytes()
    input_sha = sha256(cases).hexdigest()
    contract = {**CONTRACT, "input_sha256": {str(INPUT): input_sha}}
    (root / INPUT).parent.mkdir(parents=True)
    with (root / INPUT).open("xb") as handle:
        handle.write(cases)
    write(root / REG, {
        **contract,
        "registered_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "source_sha256": sources,
        "environment": {"python": sys.version, "executable": sys.executable},
    })
    manifest = {**PARENTS, str(REG): digest(root / REG), **sources, str(INPUT): input_sha}
    check_hashes(root, manifest)
    proposal.base._copy_files(root, root / SNAPSHOT, manifest)
    registered(root / SNAPSHOT)
    print(f"registered {RUN.name}: 256 artificial product cells and one finite-witness control", flush=True)


def registered(root):
    registration = read(root / REG)
    if any(registration.get(key) != value for key, value in CONTRACT.items() if key != "input_sha256"):
        raise ValueError("Bridge registration contract differs")
    if set(registration["source_sha256"]) != set(SOURCES):
        raise ValueError("Bridge source roster differs")
    expected_input = {str(INPUT): sha256(fixture_bytes()).hexdigest()}
    if registration.get("input_sha256") != expected_input:
        raise ValueError("Bridge fixture hash differs from the deterministic registered roster")
    manifest = {
        **PARENTS,
        str(REG): digest(root / REG),
        **registration["source_sha256"],
        **registration["input_sha256"],
    }
    check_hashes(root, manifest)
    return manifest


def evaluate(root=ROOT):
    manifest = registered(root)
    cases = [json.loads(line) for line in (root / INPUT).read_text(encoding="utf-8").splitlines()]
    if len(cases) != 256 or len({row["case_id"] for row in cases}) != len(cases):
        raise ValueError("Unexpected product-cell roster")
    ledger = _ledger({})
    rows = [evaluate_case(row, ledger) for row in cases]
    witness = evaluate_witness_control()
    certified = [row for row in rows if row["proposal_count"]]
    retained = [row for row in rows if not row["proposal_count"]]
    if (not certified or not retained
            or any(row["proposal_count"] != row["whole_product_cell_replay_count"] for row in rows)
            or not witness["all_witness_cells_retained"]):
        raise ArithmeticError("Bridge acceptance or retention control failed")
    fixed_bracket = evaluate_fixed_bracket_crosscheck(root)
    return {
        "status": "PASS_F16_WEDGE_ROTATION_CELL_BRIDGE",
        "run_id": RUN.name,
        "scope": CONTRACT["scope"],
        "registration_sha256": manifest[str(REG)],
        "input_sha256": read(root / REG)["input_sha256"][str(INPUT)],
        "product_cell_count": len(rows),
        "cells_with_verified_exclusion": len(certified),
        "cells_retained_without_exclusion": len(retained),
        "proposed_exclusion_count": sum(row["proposal_count"] for row in rows),
        "whole_product_cell_replay_count": sum(row["whole_product_cell_replay_count"] for row in rows),
        "fixed_pose_wedge_status_counts": {
            status: sum(row["center_pose_paper_wedge_status"] == status for row in rows)
            for status in ("intersect", "disjoint", "unsupported")
        },
        "finite_witness_control": witness,
        "fixed_pose_interval_bracket_crosscheck": fixed_bracket,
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
    with tempfile.TemporaryDirectory(prefix="shuangxing-f16-wedge-bridge-") as tmp:
        staged = Path(tmp)
        proposal.base._copy_files(root / SNAPSHOT, staged, manifest)
        if registered(staged) != manifest:
            raise ValueError("Staged bridge snapshot differs")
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
            raise RuntimeError(f"Bridge worker ineligible: {receipt['reason']}")
        analysis = RUN / "analysis.json"
        result = read(staged / analysis)
        if result["status"] != "PASS_F16_WEDGE_ROTATION_CELL_BRIDGE":
            raise ValueError("Bridge worker status differs")
        check_hashes(root, manifest)
        record = {"analysis_sha256": digest(staged / analysis),
                  "registration_sha256": manifest[str(REG)],
                  "supervisor_receipt_sha256": digest(receipt_file)}
        publication = root / RUN / "artifact_manifest.json"
        if compare:
            if read(publication) != record or digest(root / analysis) != record["analysis_sha256"]:
                raise ValueError("Clean bridge replay differs")
            verification = {
                **record,
                "status": "PASS",
                "clean_frozen_snapshot": True,
                "byte_for_byte_clean_replay": True,
            }
            path = root / RUN / "verification.json"
            if not path.exists():
                write(path, verification)
            elif read(path) != verification:
                raise ValueError("Existing bridge verification differs")
            print("clean bridge replay byte-for-byte PASS", flush=True)
        else:
            proposal.base._copy_files(staged, root, {str(analysis): record["analysis_sha256"]})
            write(publication, record)
            print(
                f"rotation-cell bridge PASS ({receipt['elapsed_s']:.2f}s): "
                f"verified={result['cells_with_verified_exclusion']}/{result['product_cell_count']} "
                f"retained={result['cells_retained_without_exclusion']}",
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
