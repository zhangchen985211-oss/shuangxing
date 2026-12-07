"""Frozen artificial-only pose-refinement comparison contract."""

from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "20261121_essential_structure_pose_refit_v2"
RUN_REL = Path("runs")/RUN_ID
SNAPSHOT_REL = Path("reports/reproducibility")/RUN_ID
REG_REL = Path("reports")/f"{RUN_ID}_registration.json"
PLAN = "技术实施方案_从零实现_完整版_20261117.md"
PLAN_SHA = "1145dad6b5d8f3333e97de6f1d0d1595bacb794cbda6c3652be2aa5e724f2da2"
SWEEP = "runs/20261121_geometry_noise_sweep_v1"
STRESS = "runs/20261121_essential_structure_stress_v1"
STRESS_REG = "reports/20261121_essential_structure_stress_v1_registration.json"
FAILED_REG = "reports/20261121_essential_structure_pose_refit_v1_registration.json"
FAILED_RECEIPT = "runs/20261121_essential_structure_pose_refit_v1/producer_supervisor_receipt.json"
PUBLIC = f"{SWEEP}/public/perturb_07.jsonl"
INPUTS = {
    PLAN: PLAN_SHA,
    "reports/20261121_geometry_noise_sweep_v1_registration.json": "2e90cec87d5cbd7c4cd432ecb7b7334734832424701c62b8bc12f9ca0e4fdd0d",
    f"{SWEEP}/analysis.json": "30f048f12e5acdef82428dcd7e501a9408f1c6802394859da60ac09dfed32a50",
    f"{SWEEP}/independent_verification.json": "2786fd132ddf2aa3a64a4e1cdbc995e405c4c44e830138c96b5369f2bae02375",
    STRESS_REG: "decd455c5bd154d902977281ad38fb77af9f4791b84cd70ca359ebcb13ea3533",
    f"{STRESS}/analysis.json": "52c3455e424a1fcb56dbb8db1a96d5e696bcfeeed268db27583c00e0df558cd0",
    f"{STRESS}/independent_verification.json": "152cd593b93d5fd8b55e345a3fb4a01e996a994bf3edafd62455205c998b9016",
    f"{STRESS}/verification.json": "3be9160a8105c3623234b1f7d4745db64a7e570da32de24f2d973eddf10c65f6",
    FAILED_REG: "426d7c64b6e8bc49be73ce92910024ef3ebb75a4f17f07d47d824ee6102d6fa3",
    FAILED_RECEIPT: "9cdadfb0d190bfbea30c5e0650548c19855e3ad3ed8c8b639ccc7743f5864917",
    PUBLIC: "1769c0ee48449f49a69441e779dcf2f424d9d0d202b3560b48421ec0c65649cb",
}
DEPENDENCIES = (
    "reports/audit_essential_structure_20261121.py",
    "reports/essential_structure_bound_20261121.py",
    "reports/essential_structure_protocol_20261121.py",
    "reports/replay_essential_structure_20261121.py",
    "reports/replay_geometry_identifiability_20261121.py",
    "reports/exact_mapping_gap_20261121.py",
    "dualstar_assoc/dualstar/__init__.py",
    "dualstar_assoc/dualstar/geometry/__init__.py",
    "dualstar_assoc/dualstar/geometry/essential.py",
    "dualstar_assoc/dualstar/geometry/objective.py",
    "dualstar_assoc/dualstar/geometry/refinement.py",
    "dualstar_assoc/dualstar/evaluation/__init__.py",
    "dualstar_assoc/dualstar/evaluation/assignment_verifier.py",
    "dualstar_assoc/dualstar/evaluation/exact_bound_replay.py",
    "dualstar_assoc/dualstar/evaluation/exact_candidate_replay.py",
    "dualstar_assoc/dualstar/evaluation/process_supervisor.py",
)
SOURCES = (
    *DEPENDENCIES,
    "reports/essential_structure_pose_protocol_20261121_v2.py",
    "reports/audit_essential_structure_pose_20261121_v2.py",
    "reports/replay_essential_structure_pose_20261121_v2.py",
    "reports/test_essential_structure_pose_20261121_v2.py",
    "reports/run_essential_structure_pose_20261121_v2_screen.sh",
    "reports/本质矩阵结构界人工候选位姿精化对照规格_20261121_v2.md",
)
Q_BAR = [1., 0., 0., 0.]
T_BAR = [1., 0., 0.]
V_FLOOR = 1e-24
IDENTITY = list(range(5))
ROSTER = [list(p) for p in permutations(range(5)) if list(p) != IDENTITY]
LIMITS = {"producer_wall_seconds": 180., "verifier_wall_seconds": 120.,
          "sampled_rss_mib": 2048., "blas_openmp_threads": 1, "max_nfev": 300}
CLAIM_BOUNDARY = "One artificial fixed-mapping candidate-refinement comparison; no Dev, calibration, test, or Pilot32 claim."


def digest(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected regular file: {path}")
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, payload):
    def native(value):
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, dict):
            return {str(key): native(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [native(item) for item in value]
        if hasattr(value, "tolist"):
            return native(value.tolist())
        if hasattr(value, "item"):
            return native(value.item())
        raise TypeError(f"Unsupported JSON value: {type(value).__name__}")

    serialized = json.dumps(native(payload), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(serialized + "\n")


def verify_hashes(root, manifest):
    for name, expected in manifest.items():
        if digest(root/name) != expected:
            raise ValueError(f"Frozen file hash mismatch: {name}")


def mapping_ids(columns):
    return [[10+i,100+j] for i,j in enumerate(columns)]


def case_contract(root):
    verify_hashes(root, INPUTS)
    stress = read(root/f"{STRESS}/independent_verification.json")
    stress_analysis = read(root/f"{STRESS}/analysis.json")
    old = read(root/f"{SWEEP}/analysis.json")
    old_independent = read(root/f"{SWEEP}/independent_verification.json")
    stress_case, = (row for row in old["cases"] if row["case_id"] == "perturb_07")
    old_case, = (row for row in old_independent["cases"] if row["case_id"] == "perturb_07")
    case = stress["case"]
    if (stress["status"] != "PASS" or stress_case["input_sha256"] != INPUTS[PUBLIC]
            or case["case_id"] != "perturb_07" or case["input_sha256"] != INPUTS[PUBLIC]
            or case["amplitude_exact"] != "1/16" or case["gram_excluded"] != 0
            or case["structure_excluded"] != 71 or case["unresolved_count"] != 48
            or len(case["unresolved_mappings"]) != 48 or len(case["mappings"]) != 119
            or [r["mapping_columns"] for r in case["mappings"]] != ROSTER
            or stress_analysis["case"]["candidate"] != stress_case["candidate"]
            or stress_case["candidate"]["mapping_columns"] != IDENTITY
            or stress_case["candidate"]["pose_raw_binary64"] != {"q_bar": Q_BAR, "t_bar": T_BAR}
            or old_case["threshold_pass_count"] != 0 or stress_case["threshold_pass_count"] != 0):
        raise ValueError("Prior stress result is not intact")
    certs = {tuple(row["mapping_columns"]): row for row in stress_analysis["case"]["residual_mappings"]}
    if (set(certs) != {tuple(p) for p in ROSTER}
            or [p for p in ROSTER if certs[tuple(p)]["certificate"] is None] != case["unresolved_mappings"]):
        raise ValueError("Prior certificate set differs")
    return {"case_id": "perturb_07", "input": PUBLIC, "input_sha256": INPUTS[PUBLIC],
            "amplitude_exact": "1/16", "k": 3, "n": 5, "mapping_columns": IDENTITY,
            "initial_q_bar": Q_BAR, "initial_t_bar": T_BAR,
            "initial_upper_exact": case["candidate_upper_exact"],
            "initial_half_threshold_exact": case["half_threshold_exact"],
            "variance_upper_exact": case["variance_upper_exact"],
            "previous_structure_excluded": 71,
            "previous_unresolved_mappings": case["unresolved_mappings"],
            "roster": ROSTER,
            "pose_refinement": {"method": "existing dualstar.geometry.refinement.refine_pose",
                                "start": "registered fixed pose q=(1,0,0,0), t=(1,0,0)",
                                "max_nfev": LIMITS["max_nfev"], "mapping_frozen": True}}


def verify_registration(root):
    reg = read(root/RUN_REL/"registration.json")
    if (reg["run_id"] != RUN_ID
            or reg["plan_snapshot"] != {"version": "v1.32", "path": PLAN, "sha256": PLAN_SHA}
            or reg["input_sha256"] != INPUTS or reg["limits"] != LIMITS
            or set(reg["source_sha256"]) != set(SOURCES) or reg["case"] != case_contract(root)):
        raise ValueError("Pose refinement registration differs from fixed contract")
    verify_hashes(root, reg["source_sha256"])
    return reg
