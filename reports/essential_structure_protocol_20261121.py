"""Frozen inputs and file contract for the artificial essential-bound comparison."""

from fractions import Fraction
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "20261121_essential_structure_artificial_v1"
RUN_REL = Path("runs")/RUN_ID
SNAPSHOT_REL = Path("reports/reproducibility")/RUN_ID
REG_REL = Path("reports")/f"{RUN_ID}_registration.json"
SPEC = "reports/本质矩阵结构界人工对照规格_20261121.md"
PLAN = "技术实施方案_从零实现_完整版_20261117.md"
PLAN_SHA = "1145dad6b5d8f3333e97de6f1d0d1595bacb794cbda6c3652be2aa5e724f2da2"
SWEEP = "runs/20261121_geometry_noise_sweep_v1"
IDENT = "runs/20261121_geometry_identifiability_v1"
SWEEP_REG = "reports/20261121_geometry_noise_sweep_v1_registration.json"
IDENT_REG = "reports/20261121_geometry_identifiability_v1_registration.json"
HARD_INPUT = f"{SWEEP}/public/perturb_06.jsonl"
EASY_INPUT = f"{SWEEP}/public/perturb_00.jsonl"
AMBIGUOUS_INPUT = f"{IDENT}/public/coplanar_k2.jsonl"
INPUTS = {
    SWEEP_REG: "2e90cec87d5cbd7c4cd432ecb7b7334734832424701c62b8bc12f9ca0e4fdd0d",
    IDENT_REG: "9ab90c845c0e7515d5238878fb4d81af165720e8b19ce4aee1110fd9bba0cadd",
    f"{SWEEP}/analysis.json": "30f048f12e5acdef82428dcd7e501a9408f1c6802394859da60ac09dfed32a50",
    f"{SWEEP}/independent_verification.json": "2786fd132ddf2aa3a64a4e1cdbc995e405c4c44e830138c96b5369f2bae02375",
    f"{IDENT}/independent_verification.json": "7c8edd9838622753f9cefca253142f69fd4bff816fc09bbc56507cf2c0e4d20e",
    HARD_INPUT: "5e4054a21cbada8a201400bafde9789659c0a5f30b1045e241d7ef29bac32719",
    EASY_INPUT: "3a80594dcc1cef36d0b68c3bab6e8aa254174b326a9e5093c8ceca80bdc58a4b",
    AMBIGUOUS_INPUT: "83bf9851bcca69be41228b7dc8094665c3af920c817bcfc0c7abed397ad5c287",
}
DEPENDENCIES = (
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
    "reports/essential_structure_protocol_20261121.py",
    "reports/essential_structure_bound_20261121.py",
    "reports/audit_essential_structure_20261121.py",
    "reports/replay_essential_structure_20261121.py",
    "reports/test_essential_structure_20261121.py",
    "reports/run_essential_structure_20261121_screen.sh",
    SPEC,
)
Q_BAR = [1., 0., 0., 0.]
T_BAR = [1., 0., 0.]
V_FLOOR = 1e-24
IDENTITY = list(range(5))
SWAP_01 = [1, 0, 2, 3, 4]
COMPETITORS = [list(mapping) for mapping in permutations(range(5)) if list(mapping) != IDENTITY]
HARD_UPPER = Fraction(19005903243040572194524969081949152676609138090728429936483,
                      6277101735386680763835789423207666416102355444464034512896)
LIMITS = {"producer_wall_seconds": 120., "verifier_wall_seconds": 120., "sampled_rss_mib": 2048.,
          "blas_openmp_threads": 1}
CLAIM_BOUNDARY = "Unexcluded mappings remain unresolved; a missed certificate is not proof of a tie."


def digest(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular frozen file: {path}")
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
            raise ValueError(f"Frozen digest mismatch: {name}")


def candidate_upper(replay):
    upper = replay["J_interval"]["upper"]
    if not replay["feasible_upper_bound_proved"]:
        raise ValueError("No exact feasible candidate upper bound")
    return Fraction(int(upper["numerator"]), int(upper["denominator"]))


def mapping_ids(columns):
    return [[10+i, 100+j] for i, j in enumerate(columns)]


def by_case(payload, case_id):
    if payload["status"] != "PASS":
        raise ValueError("The parent audit has not passed")
    result, = (case for case in payload["cases"] if case["case_id"] == case_id)
    return result


def anchor_contract(root):
    """Bind both old threshold arms and the known-zero competitors before proposing."""
    verify_hashes(root, {**INPUTS, PLAN: PLAN_SHA})
    prior = read(root/f"{SWEEP}/analysis.json")
    prior_verified = read(root/f"{SWEEP}/independent_verification.json")
    reg = read(root/SWEEP_REG)
    if reg["fixed_pose"] != {"q_bar": Q_BAR, "t_bar": T_BAR} or reg["v_floor"] != V_FLOOR:
        raise ValueError("Prior candidate definition changed")
    cases = {}
    for key, cid, public, amplitude, upper, count in (
        ("target", "perturb_06", HARD_INPUT, "1/64", HARD_UPPER, 83),
        ("unique_control", "perturb_00", EASY_INPUT, "0", Fraction(0), 119),
    ):
        row, verified = by_case(prior, cid), by_case(prior_verified, cid)
        gram = row["competition_certificate"]
        ordered = [r["mapping_columns"] for r in gram["competitors"]]
        passes = row["threshold_pass_by_mapping_order"]
        input_sha = INPUTS[public]
        if (ordered != COMPETITORS or len(passes) != 119 or any(type(x) is not bool for x in passes)
                or sum(passes) != count or count != verified["threshold_pass_count"]
                or count != row["threshold_pass_count"] or verified["competitor_count"] != 119
                or gram["incumbent_columns"] != IDENTITY or gram["permutation_count"] != 119
                or row["amplitude_exact"] != amplitude or verified["amplitude_exact"] != amplitude
                or input_sha != row["input_sha256"] or input_sha != verified["input_sha256"]
                or input_sha != reg["input_sha256"][public] or not verified["positive_depth_proved"]
                or candidate_upper(row["candidate"]) != upper
                or Fraction(verified["candidate_upper_exact"]) != upper):
            raise ValueError(f"Invalid parent case or mapping roster: {cid}")
        cases[key] = {"case_id": cid, "input": public, "input_sha256": input_sha, "k": 3,
                      "amplitude_exact": amplitude, "upper_exact": str(upper),
                      "variance_upper_exact": gram["variance_upper_exact"],
                      "gram_excluded": count,
                      "gram_unexcluded_mappings": [m for m, ok in zip(ordered, passes, strict=True) if not ok]}
    ambiguous = by_case(read(root/f"{IDENT}/independent_verification.json"),
                        "coplanar_multi_feasible_k2")
    input_sha = INPUTS[AMBIGUOUS_INPUT]
    if (input_sha != ambiguous["input_sha256"]
            or input_sha != read(root/IDENT_REG)["input_sha256"][AMBIGUOUS_INPUT]
            or not ambiguous["two_feasible_zero_cost_mappings"] or ambiguous["unique_mapping_by_global_bound"]):
        raise ValueError("Missing known-ambiguity control")
    cases["ambiguity_control"] = {"case_id": ambiguous["case_id"], "input": AMBIGUOUS_INPUT,
                                  "input_sha256": input_sha, "k": 2, "upper_exact": "0",
                                  "witness_columns": [IDENTITY, SWAP_01]}
    return cases


def verify_registration(root):
    """Validate a self-contained copy before either numerical or exact replay."""
    registration = read(root/RUN_REL/"registration.json")
    if (registration["run_id"] != RUN_ID or registration["input_sha256"] != INPUTS
            or registration["plan_snapshot"] != {"version": "v1.32", "path": PLAN, "sha256": PLAN_SHA}
            or set(registration["source_sha256"]) != set(SOURCES) or registration["limits"] != LIMITS):
        raise ValueError("Registration declarations differ from the frozen contract")
    verify_hashes(root, registration["source_sha256"])
    if registration["cases"] != anchor_contract(root):
        raise ValueError("Registered case catalogue differs from fixed parent anchors")
    return registration
