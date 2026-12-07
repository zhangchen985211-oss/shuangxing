"""Policy for artificial F16 pose and joint matching comparisons."""

from itertools import permutations

from dualstar.f16_search_contract import load_cases, make_contract


ARMS = ("centers", "proposals", "joint_bound")
SCHEMA = "f16-artificial-adaptation-v1"
CASE_NAMES = ("rotated_full", "partial_only", "ambiguous_full")
EPSILON_RAD = 3e-5
POLICY = {"split_budget": 24, "pose_budget": 14, "cell_budget": 16,
          "mapping_budget": 120, "cutoff_prefix": 12, "wall_seconds": 60,
          "replay_reserve_seconds": 12, "memory_bytes": 2**31, "tasks_max": 1}


def load_comparison(fixture):
    cases = load_cases(fixture)
    if set(cases) != set(CASE_NAMES):
        raise ValueError("Unexpected F16 artificial comparison roster")
    for case in cases.values():
        if (case.shape != (5, 5) or len(case.epochs) not in (2, 3)
                or case.mode != "all_epochs" or case.epsilon_rad != EPSILON_RAD
                or any(getattr(case, key) != POLICY[key]
                       for key in ("split_budget", "pose_budget", "cell_budget"))):
            raise ValueError("Unexpected F16 artificial comparison case or budget")
    return cases


def comparison_contract(case, arm, *, cutoff=False):
    if arm not in ARMS or (cutoff and arm != "joint_bound"):
        raise ValueError("Unexpected F16 comparison arm or cutoff")
    if cutoff and case.name != "partial_only":
        raise ValueError("Only the registered partial case has a cutoff arm")
    mapping_budget = 0
    if arm == "joint_bound":
        mapping_budget = POLICY["cutoff_prefix" if cutoff else "mapping_budget"]
    return {"schema": SCHEMA, "input": make_contract(case), "arm": arm, "cutoff": cutoff,
            "fit_hypothesis_budget": 0 if arm == "centers" else POLICY["mapping_budget"],
            "obstruction_budget": mapping_budget,
            "pose_policy": "first 14 centers" if arm == "centers" else "first 10 centers + 4 fitted branches",
            "cell_policy": "deepest active cells first, then cell ID",
            "obstruction_policy": "lexicographic full-mapping prefix; unproved or not visited stays possible"}


def schedules(case, coverage, arm):
    if arm not in ARMS:
        raise ValueError("Unknown F16 comparison arm")
    centers = sorted(coverage["nodes"], key=lambda key: (key.count("/"), key))[:case.pose_budget]
    poses = centers if arm == "centers" else centers[:-4] + [f"fit-{i}" for i in range(4)]
    cells = sorted(coverage["frontier_ids"], key=lambda key: (-key.count("/"), key))[:case.cell_budget]
    return poses, cells


def full_mappings(case):
    # A development-only enumeration for equal sides of size at most five.
    n, m = case.shape
    if n != m or not 1 <= n <= 5:
        raise ValueError("Joint matching comparison requires 1 to 5 tracks per side")
    return tuple(permutations(range(n)))
