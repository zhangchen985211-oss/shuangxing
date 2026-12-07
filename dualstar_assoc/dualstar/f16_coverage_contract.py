"""Shared artifact schema for producing and replaying artificial F16 coverage."""

from pathlib import Path
import re

from dualstar.utils import sha256_file


SCHEMA = "f16-artificial-product-coverage-v1"
SOURCE_PATHS = (
    "baselines/f16_coverage.py",
    "f16_coverage_contract.py",
    "verify/f16_coverage_session.py",
    "evaluation/f16_coverage_replay.py",
    "evaluation/f16_cell_replay.py",
    "evaluation/f16_local_replay.py",
    "evaluation/exact_bound_replay.py",
    "evaluation/assignment_verifier.py",
    "utils.py",
)


def make_contract(input_sha256: str, operation_budget: int, node_budget: int) -> dict:
    if not isinstance(input_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", input_sha256):
        raise ValueError("Expected the SHA-256 of the registered artificial fixture")
    if type(operation_budget) is not int or operation_budget < 0:
        raise ValueError("Expected a nonnegative cumulative split budget")
    if type(node_budget) is not int or node_budget < 8:
        raise ValueError("The cumulative node budget must fit all eight roots")
    package = Path(__file__).resolve().parent
    return {
        "schema": SCHEMA,
        "input_sha256": input_sha256,
        "sources": {name: sha256_file(package / name) for name in SOURCE_PATHS},
        "rotation": "r=pi*x; closed cube [-1,1]^3; bisect longest side, first axis on ties",
        "sphere": "closed octahedron octants; four children using normalized unit endpoint sums",
        "schedule": "breadth-first by root and path, rotation at even depth, sphere at odd depth",
        "scope": "structure_and_recovery_only_no_pose_search_or_pruning",
        "operation_budget": operation_budget,
        "node_budget": node_budget,
    }
