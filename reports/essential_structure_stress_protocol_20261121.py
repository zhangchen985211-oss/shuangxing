"""Separate frozen contract for the strongest artificial perturbation stress case."""

from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "20261121_essential_structure_stress_v1"
RUN_REL = Path("runs")/RUN_ID
SNAPSHOT_REL = Path("reports/reproducibility")/RUN_ID
REG_REL = Path("reports")/f"{RUN_ID}_registration.json"
PLAN = "技术实施方案_从零实现_完整版_20261117.md"
PLAN_SHA = "1145dad6b5d8f3333e97de6f1d0d1595bacb794cbda6c3652be2aa5e724f2da2"
SWEEP = "runs/20261121_geometry_noise_sweep_v1"
V1 = "runs/20261121_essential_structure_artificial_v1"
V1_REG = "reports/20261121_essential_structure_artificial_v1_registration.json"
NOISE_REG = "reports/20261121_geometry_noise_sweep_v1_registration.json"
PUBLIC = f"{SWEEP}/public/perturb_07.jsonl"
INPUTS = {
    PLAN: PLAN_SHA,
    NOISE_REG: "2e90cec87d5cbd7c4cd432ecb7b7334734832424701c62b8bc12f9ca0e4fdd0d",
    f"{SWEEP}/analysis.json": "30f048f12e5acdef82428dcd7e501a9408f1c6802394859da60ac09dfed32a50",
    f"{SWEEP}/independent_verification.json": "2786fd132ddf2aa3a64a4e1cdbc995e405c4c44e830138c96b5369f2bae02375",
    V1_REG: "58039af22689cd01ac085856fd4de80b3b1d757707ca57bc66512d68c39d02aa",
    f"{V1}/analysis.json": "def323156e93228fcb142d090e85778a298d57b8b9e854283d55ed4bb437b5c1",
    f"{V1}/independent_verification.json": "ec7b34c93ed1ffba395e09dae105cda5337e5f3b0d8fd778020d93d721b6a36d",
    f"{V1}/verification.json": "c12a20443e48a6630522223aa8f7a85e8c87e065c5edbc88ae5e1b3cfa472a26",
    PUBLIC: "1769c0ee48449f49a69441e779dcf2f424d9d0d202b3560b48421ec0c65649cb",
}
DEPENDENCIES = (
    "reports/audit_essential_structure_20261121.py",
    "reports/essential_structure_bound_20261121.py",
    "reports/essential_structure_protocol_20261121.py",
    "reports/replay_essential_structure_20261121.py",
    "reports/exact_mapping_gap_20261121.py",
    "reports/replay_geometry_identifiability_20261121.py",
    "dualstar_assoc/dualstar/__init__.py",
    "dualstar_assoc/dualstar/evaluation/__init__.py",
    "dualstar_assoc/dualstar/evaluation/assignment_verifier.py",
    "dualstar_assoc/dualstar/evaluation/exact_bound_replay.py",
    "dualstar_assoc/dualstar/evaluation/exact_candidate_replay.py",
    "dualstar_assoc/dualstar/evaluation/process_supervisor.py",
)
SOURCES = (
    *DEPENDENCIES,
    "reports/essential_structure_stress_protocol_20261121.py",
    "reports/audit_essential_structure_stress_20261121.py",
    "reports/replay_essential_structure_stress_20261121.py",
    "reports/test_essential_structure_stress_20261121.py",
    "reports/run_essential_structure_stress_20261121_screen.sh",
    "reports/本质矩阵结构界强扰动人工压力测试规格_20261121.md",
)
Q_BAR = [1., 0., 0., 0.]
T_BAR = [1., 0., 0.]
V_FLOOR = 1e-24
IDENTITY = list(range(5))
ROSTER = [list(p) for p in permutations(range(5)) if list(p) != IDENTITY]
LIMITS = {"producer_wall_seconds": 300., "verifier_wall_seconds": 120.,
          "sampled_rss_mib": 2048., "blas_openmp_threads": 1}
CLAIM_BOUNDARY = "Artificial 1/16 stress result only; unresolved competitors are inconclusive and this is not Dev evidence."


def digest(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected regular file: {path}")
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, payload):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")


def verify_hashes(root, manifest):
    for name, expected in manifest.items():
        if digest(root/name) != expected:
            raise ValueError(f"Frozen file hash mismatch: {name}")


def parent_case(root):
    verify_hashes(root, INPUTS)
    prior = read(root/f"{SWEEP}/analysis.json")
    old_independent = read(root/f"{SWEEP}/independent_verification.json")
    previous = read(root/f"{V1}/independent_verification.json")
    v1_final = read(root/f"{V1}/verification.json")
    noise_reg = read(root/NOISE_REG)
    case, = (row for row in prior["cases"] if row["case_id"] == "perturb_07")
    verified, = (row for row in old_independent["cases"] if row["case_id"] == "perturb_07")
    if (prior["status"] != "PASS" or old_independent["status"] != "PASS" or previous["status"] != "PASS"
            or v1_final["status"] != "PASS" or case["input_sha256"] != INPUTS[PUBLIC]
            or verified["input_sha256"] != INPUTS[PUBLIC] or case["amplitude_exact"] != "1/16"
            or verified["amplitude_exact"] != "1/16" or case["threshold_pass_count"] != 0
            or verified["threshold_pass_count"] != 0 or case["threshold_pass_by_mapping_order"] != [False]*119
            or [item["mapping_columns"] for item in case["competition_certificate"]["competitors"]] != ROSTER
            or case["candidate"]["mapping_columns"] != IDENTITY
            or case["candidate"]["pose_raw_binary64"] != {"q_bar": Q_BAR, "t_bar": T_BAR}
            or not case["candidate"]["feasible_upper_bound_proved"]
            or noise_reg["fixed_pose"] != {"q_bar": Q_BAR, "t_bar": T_BAR}
            or noise_reg["input_sha256"][PUBLIC] != INPUTS[PUBLIC]
            or previous["target"]["structure_excluded"] != 36
            or previous["target"]["gram_excluded"] != 83
            or previous["ambiguity_control"]["two_positive_depth_zero_cost_witnesses"] is not True):
        raise ValueError("Required 1/16 anchor or prior controls did not verify")
    return {"case_id": "perturb_07", "input": PUBLIC, "input_sha256": INPUTS[PUBLIC],
            "amplitude_exact": "1/16", "k": 3, "n": 5,
            "mapping_columns": IDENTITY, "q_bar": Q_BAR, "t_bar": T_BAR,
            "v_floor": V_FLOOR, "upper_exact": case["candidate_upper_exact"],
            "variance_upper_exact": case["competition_certificate"]["variance_upper_exact"],
            "gram_excluded": 0, "gram_unexcluded_mappings": ROSTER,
            "prior_1_over_64_certificates": 36, "prior_ambiguity_control_passed": True}


def verify_registration(root):
    reg = read(root/RUN_REL/"registration.json")
    if (reg["run_id"] != RUN_ID or reg["plan_snapshot"] != {"version": "v1.32", "path": PLAN, "sha256": PLAN_SHA}
            or reg["input_sha256"] != INPUTS or reg["limits"] != LIMITS
            or set(reg["source_sha256"]) != set(SOURCES) or reg["case"] != parent_case(root)):
        raise ValueError("Stress registration differs from fixed contract")
    verify_hashes(root, reg["source_sha256"])
    return reg
