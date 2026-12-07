"""Independent Dev proof replay: integer rays and fraction-free Bareiss minors."""

from fractions import Fraction
import hashlib
from itertools import permutations
import json
import math
from pathlib import Path

from geometry_dev_gap_protocol_20261121 import FLAGS, SETTINGS, SHIFT_BITS, capsule, fraction, read, replay_fixed, sha, write


def _integer_ray(bearing):
    ratios = [float(x).as_integer_ratio() for x in bearing]
    scale = math.lcm(*(den for _, den in ratios))
    values = tuple(num*(scale//den) for num, den in ratios)
    gcd = math.gcd(*values)
    if gcd == 0:
        raise ValueError("Zero ray")
    return tuple(value//gcd for value in values)


_TRIANGLE = [(i, j) for i in range(9) for j in range(i+1)]


def _rank_one(a, b):
    # Column major, deliberately independent of the producer's row major basis.
    design = [ax*bx for ax in a for bx in b]
    denominator = sum(x*x for x in a)*sum(x*x for x in b)
    return denominator, [design[i]*design[j] for i, j in _TRIANGLE]


def _integer_gram(terms):
    common = math.lcm(*(term[0] for term in terms))
    acc = [0]*len(_TRIANGLE)
    for denominator, entries in terms:
        weight = common//denominator
        for index, value in enumerate(entries):
            acc[index] += value*weight
    return [acc[i*(i+1)//2:(i+1)*(i+2)//2] for i in range(9)], common


def _positive_by_minors(numerators, denominator, shift):
    """Test all leading minors after scaling the rational matrix by a positive integer."""
    scale = math.lcm(denominator, shift.denominator)
    weight = scale//denominator
    lower = [[entry*weight for entry in row] for row in numerators]
    diagonal_shift = shift.numerator*(scale//shift.denominator)
    for i, row in enumerate(lower):
        row[i] -= diagonal_shift
    prior_minor = 1
    for s, row in enumerate(lower):
        minor = row[s]
        if minor <= 0:
            return False
        for i in range(s+1, len(lower)):
            for j in range(s+1, i+1):
                result, remainder = divmod(lower[i][j]*minor - lower[i][s]*lower[j][s], prior_minor)
                if remainder:
                    raise ArithmeticError("Non-exact division in symmetric Bareiss replay")
                lower[i][j] = result
        prior_minor = minor
    return True


def _independent_terms(public, case):
    raw = public.read_bytes()
    if hashlib.sha256(raw).hexdigest() != case["input_sha256"]:
        raise ValueError("Verifier saw unexpected public bytes")
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
    rays = {(row["epoch"], row["camera"], row["tracklet"]): _integer_ray(row["bearing"]) for row in rows}
    n, k = case["n"], case["k"]
    ids = {c: sorted({row["tracklet"] for row in rows if row["camera"] == c}) for c in ("A", "B")}
    if (len(rows) != n*k*2 or len(ids["A"]) != n or len(ids["B"]) != n
            or set(rays) != {(e, c, t) for e in range(k) for c, tracks in ids.items() for t in tracks}):
        raise ValueError("Invalid complete-core observation roster")
    sigmas = {Fraction(float(row["sigma_rad"])) for row in rows}
    if len(sigmas) != 1:
        raise ValueError("Verifier requires common sigma")
    sigma, = sigmas
    if sigma <= 0:
        raise ValueError("Invalid sigma")
    v_max = max(Fraction(SETTINGS["v_floor"]), 2*sigma*sigma)
    terms = [[[_rank_one(rays[e, "A", a], rays[e, "B", b]) for b in ids["B"]]
              for a in ids["A"]] for e in range(k)]
    return v_max, terms


def _mapping_roster(records, incumbent, n, k):
    if sorted(incumbent) != list(range(n)) or any(type(col) is not int for col in incumbent):
        raise ValueError("Malformed incumbent permutation")
    expected = (p for p in permutations(range(n)) if p != tuple(incumbent))
    if not isinstance(records, list) or len(records) != math.factorial(n)-1:
        raise ValueError("Incomplete proof roster")
    scale = 1 << SHIFT_BITS
    for mapping, row in zip(expected, records, strict=True):
        if (set(row) != {"mapping_columns", "shift_numerator", "quarter_pd", "lower_exact", "threshold_pd"}
                or any(type(value) is not int for value in row["mapping_columns"])
                or list(mapping) != row["mapping_columns"] or type(row["shift_numerator"]) is not int
                or not 0 <= row["shift_numerator"] <= n*k*scale
                or any(type(row[key]) is not bool for key in ("quarter_pd", "threshold_pd"))):
            raise ValueError("Malformed or out-of-order competitor row")
        yield mapping, row


def _verify_case(root, case, result):
    candidate = replay_fixed(root, case)
    if result["candidate"] != candidate:
        raise ValueError("Independently replayed fixed candidate does not match producer")
    upper = fraction(candidate["J_interval"]["upper"])
    n, k, scene_id = case["n"], case["k"], case["scene_id"]
    v_max, terms = _independent_terms(root / case["public"], case)
    quarter_excluded = threshold_excluded = count = 0
    min_pair = None
    for mapping, row in _mapping_roster(result["roster"], candidate["mapping_columns"], n, k):
        matrix, denominator = _integer_gram([terms[e][i][j] for i, j in enumerate(mapping) for e in range(k)])
        shift = Fraction(row["shift_numerator"], 1 << SHIFT_BITS)
        quarter_pd = shift > 0 and _positive_by_minors(matrix, denominator, shift)
        threshold_pd = _positive_by_minors(matrix, denominator, v_max*upper/2)
        lower = 2*shift/v_max if quarter_pd else Fraction(0)
        if (row["quarter_pd"] is not quarter_pd or row["threshold_pd"] is not threshold_pd
                or row["lower_exact"] != str(lower) or (lower > upper and not threshold_pd)):
            raise ValueError(f"Gram decision mismatch in {scene_id}: {mapping}")
        pair = (lower, mapping)
        min_pair = pair if min_pair is None else min(min_pair, pair)
        quarter_excluded += lower > upper
        threshold_excluded += threshold_pd
        count += 1
        if count % 1000 == 0:
            print(f"{scene_id} verifier {count}/{math.factorial(n)-1}", flush=True)
    min_lower, weakest = min_pair
    min_depth = min(fraction(depth[f"depth_{camera}"]["lower"])
                    for camera in ("a", "b") for depth in candidate["depths"])
    passed = threshold_excluded == count == math.factorial(n)-1
    expected = {"scene_id": scene_id, "input_sha256": case["input_sha256"], "n": n, "k": k,
                "candidate_upper_exact": str(upper), "min_depth_lower_exact": str(min_depth),
                "old_lowers_exact": case["old_lowers_exact"], "variance_upper_exact": str(v_max),
                "quarter_min_lower_exact": str(min_lower), "quarter_gap_lower_exact": str(min_lower-upper),
                "weakest_quarter_mapping": list(weakest), "quarter_excluded": quarter_excluded,
                "threshold_excluded": threshold_excluded, "competitors": count, "strict_global_exclusion": passed}
    if json.dumps(expected, sort_keys=True) != json.dumps(result["summary"], sort_keys=True):
        raise ValueError(f"Derived scene summary mismatch: {scene_id}")
    print(f"{scene_id} independent PASS, strict exclusions {threshold_excluded}/{count}", flush=True)
    return expected


def verify():
    root = Path.cwd()
    registration = capsule(root)
    analysis_path = Path("/produced/analysis.json")
    analysis = read(analysis_path)
    reg_sha = sha(root / "registration.json")
    if (analysis["status"] != "PASS" or analysis["registration_sha256"] != reg_sha or analysis["flags"] != FLAGS):
        raise ValueError("Producer flags or registration differ from the capsule")
    cases = [_verify_case(root, case, row)
             for case, row in zip(registration["cases"], analysis["cases"], strict=True)]
    total = sum(item["competitors"] for item in cases)
    if total != 5877:
        raise ValueError("Unexpected total competitor count")
    write(Path("/out/verification.json"), {"status": "PASS", "registration_sha256": reg_sha,
          "analysis_sha256": sha(analysis_path), "flags": FLAGS, "cases": cases, "competitors_replayed": total,
          "replay": "independent column-major integer Gram + exact fraction-free leading minors; "
                    "shared fixed-candidate evaluator in a separate isolated process",
          "strict_exclusion_scene_ids": [item["scene_id"] for item in cases if item["strict_global_exclusion"]]})


if __name__ == "__main__":
    verify()
