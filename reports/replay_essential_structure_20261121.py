"""Independently verify the structured Gram test in a column-major basis."""

from fractions import Fraction as F
from itertools import permutations
from math import lcm

from essential_structure_protocol_20261121 import (
    CLAIM_BOUNDARY, IDENTITY, Q_BAR, ROOT, RUN_ID, RUN_REL, SWAP_01, SWEEP, T_BAR, V_FLOOR,
    by_case, candidate_upper, mapping_ids, read, verify_registration, write,
)
from replay_geometry_identifiability_20261121 import _raw_scene


def _column_gram(observed, epochs, columns):
    g = [[F(0) for _ in range(9)] for _ in range(9)]
    for epoch in epochs:
        for i, j in enumerate(columns):
            a, b = observed[epoch, "A", 10+i], observed[epoch, "B", 100+j]
            length_product = sum(x*x for x in a)*sum(x*x for x in b)
            # Independent of producer row-major layout: each block is one column of E.
            design = [x*y for x in a for y in b]
            for r, x in enumerate(design):
                for c in range(r+1):
                    term = x*design[c]/length_product
                    g[r][c] += term
                    if r != c:
                        g[c][r] += term
    return g


def _gram_minus_threshold(g, h):
    return [[entry-(h if r == c else 0) for c, entry in enumerate(row)] for r, row in enumerate(g)]


def _certificate_multipliers(record):
    if not isinstance(record, dict) or set(record) != {"multiplier_bits", "multiplier_numerators"}:
        raise ValueError("Malformed certificate")
    bits, nums = record["multiplier_bits"], record["multiplier_numerators"]
    if (type(bits) is not int or bits not in (32, 48, 64) or not isinstance(nums, list) or len(nums) != 7
            or any(type(value) is not int or abs(value) > (2048 << bits) for value in nums)):
        raise ValueError("Invalid dyadic multiplier encoding")
    return tuple(F(n, 1 << bits) for n in nums)


def _structured_matrix(g, h, multipliers):
    # For 2*alpha*(t't-c²) and trace(W*(EE'-c²I+tt')), W diagonal
    # doubles the corresponding scalar multipliers, and W off-diagonals do not.
    alpha, w00, w01, w02, w11, w12, w22 = multipliers
    w = ((2*w00, w01, w02), (w01, 2*w11, w12), (w02, w12, 2*w22))
    shifted = _gram_minus_threshold(g, h)
    out = [row+[F(0)]*4 for row in shifted]+[[F(0)]*13 for _ in range(4)]
    for r in range(3):
        for c in range(3):
            for col in range(3):
                out[3*col+r][3*col+c] += w[r][c]
            out[9+r][9+c] = w[r][c]+(2*alpha if r == c else F(0))
    out[12][12] = -2*alpha-sum(w[i][i] for i in range(3))
    return out


def _positive_leading_minors(matrix):
    """Strict Sylvester check using fraction-free elimination after positive scaling."""
    n = len(matrix)
    scale = lcm(*(v.denominator for row in matrix for v in row))
    a = [[v.numerator*(scale//v.denominator) for v in row] for row in matrix]
    prev = 1
    for k in range(n):
        pivot = a[k][k]
        if pivot <= 0:
            return False
        for r in range(k+1, n):
            for c in range(r, n):
                quotient, remainder = divmod(pivot*a[r][c]-a[r][k]*a[k][c], prev)
                if remainder:
                    raise ArithmeticError("Non-exact Bareiss division")
                a[r][c] = a[c][r] = quotient
        prev = pivot
    return True


def _candidate(case, columns):
    from dualstar.evaluation.exact_candidate_replay import replay_candidate

    return replay_candidate(ROOT/case["input"], mapping_ids(columns), Q_BAR, T_BAR, v_floor=V_FLOOR,
                            expected_input_sha256=case["input_sha256"])


def _read_scene(case):
    observed, epochs, _, sigma = _raw_scene(ROOT/case["input"], case["input_sha256"])
    if len(epochs) != case["k"] or sigma <= 0:
        raise ValueError("Unexpected registered epoch count or sigma")
    return observed, epochs, max(2*sigma*sigma, F.from_float(V_FLOOR))


def _verify_sweep(case, fresh, previous):
    candidate = _candidate(case, IDENTITY)
    upper = candidate_upper(candidate)
    if (upper != F(case["upper_exact"]) or candidate != fresh["candidate"]
            or candidate != by_case(previous, case["case_id"])["candidate"]):
        raise ValueError("Producer candidate or parent candidate replay mismatch")
    observed, epochs, vmax = _read_scene(case)
    if vmax != F(case["variance_upper_exact"]):
        raise ValueError("Prior variance bound differs from independent reconstruction")
    half_threshold = vmax*upper/2
    roster = [p for p in permutations(range(5)) if p != tuple(IDENTITY)]
    residual = {tuple(p) for p in case["gram_unexcluded_mappings"]}
    new_rows = fresh.get("residual_mappings", [])
    if ([row["mapping_columns"] for row in new_rows] != [list(p) for p in roster if p in residual]
            or any(type(x) is not int for row in new_rows for x in row["mapping_columns"])
            or len(new_rows) != len(residual)):
        raise ValueError("Incomplete or altered residual mapping roster")
    if residual and F(fresh["half_threshold_exact"]) != half_threshold:
        raise ValueError("Producer threshold differs from frozen upper bound")
    proposals = {tuple(row["mapping_columns"]): row for row in new_rows}
    exact_rows = []
    for mapping in roster:
        gram = _column_gram(observed, epochs, mapping)
        baseline = _positive_leading_minors(_gram_minus_threshold(gram, half_threshold))
        if baseline == (mapping in residual):
            raise ValueError(f"Old direct Gram result differs for {case['case_id']} {mapping}")
        accepted = False
        if mapping in proposals:
            row = proposals[mapping]
            proof = row["certificate"]
            if proof is not None:
                multipliers = _certificate_multipliers(proof)
                if not _positive_leading_minors(_structured_matrix(gram, half_threshold, multipliers)):
                    raise ArithmeticError(f"Invalid structured certificate for {mapping}")
                accepted = True
            if accepted != (row["status"] == "exact_pd"):
                raise ValueError("Producer status is not consistent with the exact certificate")
        exact_rows.append({"mapping_columns": list(mapping), "gram_excluded": baseline,
                           "structure_excluded": accepted})
    old_count = sum(row["gram_excluded"] for row in exact_rows)
    new_count = sum(row["structure_excluded"] for row in exact_rows)
    unresolved = [row["mapping_columns"] for row in exact_rows
                  if not row["gram_excluded"] and not row["structure_excluded"]]
    if (old_count != case["gram_excluded"] or old_count != fresh["gram_excluded"]
            or new_count != fresh.get("additional_excluded", 0) or old_count+new_count+len(unresolved) != 119):
        raise ValueError("Producer count differs from independent exact enumeration")
    print(f"exact replay {case['case_id']}: Gram {old_count}/119, added {new_count}, unresolved {len(unresolved)}",
          flush=True)
    return {"case_id": case["case_id"], "input_sha256": case["input_sha256"], "candidate_upper_exact": str(upper),
            "variance_upper_exact": str(vmax), "half_threshold_exact": str(half_threshold),
            "positive_depth_proved": True, "competitor_count": len(roster), "gram_excluded": old_count,
            "structure_excluded": new_count, "combined_excluded": old_count+new_count,
            "unique_optimal_mapping_if_minimum_attained": not unresolved,
            "unresolved_mappings": unresolved, "mappings": exact_rows}


def _verify_ambiguity(case, fresh):
    witnesses = [_candidate(case, columns) for columns in (IDENTITY, SWAP_01)]
    if any(candidate_upper(w) != 0 for w in witnesses) or witnesses != fresh["witnesses"]:
        raise ValueError("Two positive-depth zero-cost witnesses did not replay")
    row = fresh["competing_mapping"]
    if row["mapping_columns"] != SWAP_01 or row["certificate"] is not None or row["status"] == "exact_pd":
        raise ValueError("The known zero-cost competitor must not be excluded")
    observed, epochs, _ = _read_scene(case)
    g = _column_gram(observed, epochs, SWAP_01)
    # At q=identity, t=(1,0,0), c=1, E=[t]_x. Its nonzero vec entries are in
    # columns one and two (zero-indexed), so the exact Gram product must vanish.
    e = (0, 0, 0, 0, 0, 1, 0, -1, 0)
    if any(sum(x*y for x, y in zip(r, e, strict=True)) != 0 for r in g):
        raise ArithmeticError("The zero-cost essential witness is not in the independent Gram nullspace")
    print("exact coplanar replay: identity and swap_01 both feasible at J=0; swap_01 retained", flush=True)
    return {"case_id": case["case_id"], "input_sha256": case["input_sha256"],
            "witness_columns": [IDENTITY, SWAP_01], "witness_objective_upper_exact": "0",
            "two_positive_depth_zero_cost_witnesses": True, "zero_essential_gram_product": True,
            "swap_01_excluded": False}


def verify_worker():
    registration = verify_registration(ROOT)
    analysis = read(ROOT/RUN_REL/"analysis.json")
    if (analysis["status"] != "COMPLETE" or analysis["run_id"] != RUN_ID
            or analysis["claim_boundary"] != CLAIM_BOUNDARY):
        raise ValueError("Ineligible analysis file")
    cases = registration["cases"]
    previous = read(ROOT/f"{SWEEP}/analysis.json")
    target = _verify_sweep(cases["target"], analysis["target"], previous)
    unique = _verify_sweep(cases["unique_control"], analysis["unique_control"], previous)
    ambiguous = _verify_ambiguity(cases["ambiguity_control"], analysis["ambiguity_control"])
    checks = {
        "all_source_input_and_plan_hashes_match": True,
        "both_119_mapping_gram_threshold_rosters_match": target["gram_excluded"] == 83 and unique["gram_excluded"] == 119,
        "all_proposed_exclusions_replayed_exactly": True,
        "clean_unique_control_retained": unique["combined_excluded"] == 119,
        "exact_ambiguity_witnesses_retained": ambiguous["two_positive_depth_zero_cost_witnesses"] and not ambiguous["swap_01_excluded"],
        "unexcluded_is_inconclusive": True,
    }
    write(ROOT/RUN_REL/"independent_verification.json", {
        "status": "PASS" if all(checks.values()) else "HOLD", "run_id": RUN_ID, "checks": checks,
        "method": "Column-major rational Gram and block-assembled essential constraints; integer Bareiss strict Sylvester test.",
        "claim_boundary": CLAIM_BOUNDARY,
        "target": target, "unique_control": unique, "ambiguity_control": ambiguous,
    })


if __name__ == "__main__":
    verify_worker()
