"""Independent exact replay for the registered geometry diagnostic."""

from __future__ import annotations

from fractions import Fraction
import hashlib
import itertools
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "20261121_geometry_identifiability_v1"
RUN = ROOT / "runs" / RUN_ID
REG = ROOT / "reports" / f"{RUN_ID}_registration.json"
SNAPSHOT = ROOT / "reports/reproducibility" / RUN_ID


def _fraction_from_record(value):
    return Fraction(int(value["numerator"]), int(value["denominator"]))


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        file.write("\n")


def _raw_scene(path, expected_hash):
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected_hash:
        raise ValueError("Public bytes differ from registered input")
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
    if not rows or any(set(row) != {"epoch", "camera", "tracklet", "bearing", "sigma_rad", "frame_time_s"}
                       for row in rows):
        raise ValueError("Malformed public JSONL")
    ids = {camera: sorted({row["tracklet"] for row in rows if row["camera"] == camera})
           for camera in ("A", "B")}
    epochs = sorted({row["epoch"] for row in rows})
    if (epochs != list(range(len(epochs))) or len(ids["A"]) != 5 or ids["A"] != list(range(10, 15))
            or ids["B"] != list(range(100, 105))):
        raise ValueError("Unexpected diagnostic roster")
    observed = {}
    sigmas = set()
    for row in rows:
        if (type(row["epoch"]) is not int or row["epoch"] not in epochs
                or row["camera"] not in ("A", "B") or type(row["tracklet"]) is not int
                or len(row["bearing"]) != 3):
            raise ValueError("Invalid diagnostic row")
        key = (row["epoch"], row["camera"], row["tracklet"])
        if key in observed:
            raise ValueError("Duplicate diagnostic observation")
        vector = tuple(Fraction.from_float(float(value)) for value in row["bearing"])
        if sum(value*value for value in vector) == 0:
            raise ValueError("Zero bearing")
        observed[key] = vector
        sigmas.add(Fraction.from_float(float(row["sigma_rad"])))
    expected = {(epoch, camera, tracklet) for epoch in epochs for camera in ("A", "B")
                for tracklet in ids[camera]}
    if set(observed) != expected or len(sigmas) != 1:
        raise ValueError("Incomplete observations or non-common sigma")
    return observed, epochs, ids, next(iter(sigmas))


def _gram(observed, epochs, mapping):
    matrix = [[Fraction(0) for _ in range(9)] for _ in range(9)]
    for epoch in epochs:
        for i, column in enumerate(mapping):
            a = observed[epoch, "A", 10+i]
            b = observed[epoch, "B", 100+column]
            denominator = sum(x*x for x in a) * sum(x*x for x in b)
            design = [b_component*a_component for b_component in b for a_component in a]
            for r in range(9):
                for c in range(9):
                    matrix[r][c] += design[r]*design[c]/denominator
    return matrix


def _bareiss_positive_definite(matrix, shift):
    shifted = [[matrix[r][c] - (shift if r == c else 0) for c in range(9)] for r in range(9)]
    common_denominator = math.lcm(*(value.denominator for row in shifted for value in row))
    integer = [[int(value*common_denominator) for value in row] for row in shifted]
    previous = 1
    leading_determinants = []
    for k in range(8):
        pivot = integer[k][k]
        leading_determinants.append(pivot)
        if pivot <= 0:
            return False, leading_determinants
        for r in range(k+1, 9):
            for c in range(k+1, 9):
                numerator = integer[r][c]*pivot - integer[r][k]*integer[k][c]
                if numerator % previous:
                    raise ArithmeticError("Bareiss division was not exact")
                integer[r][c] = numerator // previous
        for r in range(k+1, 9):
            integer[r][k] = 0
        previous = pivot
    leading_determinants.append(integer[8][8])
    return integer[8][8] > 0, leading_determinants


def _replay_competitors(case, input_hash, row, v_floor, shift_bits):
    certificate = row["competition_certificate"]
    incumbent = tuple(case["known_mapping_columns"])
    expected_roster = set(itertools.permutations(range(5))) - {incumbent}
    stored = certificate["competitors"]
    by_mapping = {tuple(item["mapping_columns"]): item for item in stored}
    if len(stored) != 119 or set(by_mapping) != expected_roster:
        raise ValueError("The competitor roster is incomplete or duplicated")
    observed, epochs, _, sigma = _raw_scene(ROOT/case["input"], input_hash)
    floor = Fraction.from_float(v_floor)
    variance_upper = max(2*sigma*sigma, floor)
    if (certificate["input_sha256"] != input_hash or certificate["shift_bits"] != shift_bits
            or certificate["incumbent_columns"] != list(incumbent) or len(epochs) != case["k"]
            or certificate["n"] != 5 or certificate["k"] != len(epochs)
            or Fraction(certificate["variance_upper_exact"]) != variance_upper
            or Fraction(certificate["v_floor_exact"]) != floor or certificate["permutation_count"] != 119):
        raise ValueError("Gram certificate context differs")
    computed = []
    for mapping in sorted(expected_roster):
        item = by_mapping[mapping]
        numerator = item["shift_numerator"]
        if type(numerator) is not int or not 0 <= numerator <= 5*case["k"]*(1 << shift_bits):
            raise ValueError("Invalid shift numerator")
        shift = Fraction(numerator, 1 << shift_bits)
        gram = _gram(observed, epochs, mapping)
        positive, determinants = _bareiss_positive_definite(gram, shift) if shift > 0 else (False, [])
        lower = 2*shift/variance_upper if positive else Fraction(0)
        if bool(item["positive_shift_proved"]) != positive or Fraction(item["lower_exact"]) != lower:
            raise ValueError(f"Independent Gram replay disagrees for mapping {mapping}")
        computed.append({"mapping_columns": list(mapping), "shift": str(shift),
                         "positive_definite": positive, "lower_exact": str(lower),
                         "leading_minor_signs_positive": len(determinants) == 9 and all(v > 0 for v in determinants)})
    if int(certificate["positive_count"]) != sum(row["positive_definite"] for row in computed):
        raise ValueError("Positive count differs from exact Sylvester replay")
    minimum = min(Fraction(item["lower_exact"]) for item in computed)
    if Fraction(certificate["minimum_lower_exact"]) != minimum:
        raise ValueError("Minimum global bound differs from exact replay")
    return computed, minimum


def _replay_candidates(case, input_hash, row, catalogue):
    from dualstar.evaluation.exact_candidate_replay import replay_candidate

    public_path = ROOT/case["input"]
    expected = []
    for item in case["candidate_mappings"]:
        mapping_ids = [[10+i, 100+column] for i, column in enumerate(item["columns"])]
        replay = replay_candidate(public_path, mapping_ids, catalogue["pose_q_bar"], catalogue["pose_t_bar"],
                                  v_floor=catalogue["v_floor"],
                                  expected_input_sha256=input_hash)
        expected.append({"name": item["name"], "mapping_columns": item["columns"], "replay": replay})
    if expected != row["candidate_replays"]:
        raise ValueError("Fresh exact candidate replay differs from producer output")
    return expected


def _replay_roots(case, row, input_hash, v_floor):
    from dualstar.evaluation.exact_joint_bound import replay_joint_cell
    from dualstar.search.pose_charts import root_cells

    mappings = [p for p in itertools.permutations(range(5)) if list(p) != case["known_mapping_columns"]]
    roots = {"baseline": [], "joint": []}
    for root in root_cells():
        cell = {"rotation_chart": root.rotation_chart, "translation_axis": root.translation_axis,
                "translation_sign": root.translation_sign, "lower": root.lower.tolist(),
                "upper": root.upper.tolist()}
        exact = replay_joint_cell(ROOT/case["input"], cell, v_floor=v_floor, sqrt_bits=192,
                                  expected_input_sha256=input_hash)
        for method, matrix in (("baseline", exact.baseline_edge_lower), ("joint", exact.edge_lower)):
            cost, mapping = min((sum(matrix[i][j] for i, j in enumerate(p)), p) for p in mappings)
            roots[method].append({"root_id": root.cell_id,
                                  "competition_lower_exact": str(cost),
                                  "competition_mapping_columns": list(mapping)})
    minima = {}
    for method in roots:
        roots[method].sort(key=lambda item: item["root_id"])
        arm = row["root_bound_comparison"][method]
        values = [Fraction(item["competition_lower_exact"]) for item in roots[method]]
        if (roots[method] != arm["roots"] or len(values) != 24 or arm["root_count"] != 24
                or Fraction(arm["global_min_exact"]) != min(values) or arm["zero_root_count"] != values.count(0)):
            raise ValueError(f"Fresh exact {method} root replay differs")
        minima[method] = str(min(values))
    return minima


def verify_worker():
    registration = _read(RUN/"registration.json")
    catalogue = _read(RUN/"cases.json")
    analysis = _read(RUN/"analysis.json")
    if len(analysis["cases"]) != len(catalogue["cases"]):
        raise ValueError("Case count differs")
    case_results = []
    for case, row in zip(catalogue["cases"], analysis["cases"], strict=True):
        if case["case_id"] != row["case_id"]:
            raise ValueError("Case ordering differs")
        input_hash = registration["input_sha256"][case["input"]]
        if row["input_sha256"] != input_hash:
            raise ValueError("Analysis input identity differs")
        candidate = _replay_candidates(case, input_hash, row, catalogue)
        competitors, minimum = _replay_competitors(case, input_hash, row, catalogue["v_floor"],
                                                   registration["proposal"]["shift_bits"])
        upper = max(_fraction_from_record(item["replay"]["J_interval"]["upper"])
                    for item in candidate if item["mapping_columns"] == case["known_mapping_columns"])
        feasible = any(item["mapping_columns"] == case["known_mapping_columns"]
                       and item["replay"]["feasible_upper_bound_proved"] for item in candidate)
        unique = feasible and all(item["positive_definite"] for item in competitors) and minimum > upper
        ambiguous = len({tuple(item["mapping_columns"]) for item in candidate}) >= 2 and all(
            item["replay"]["feasible_upper_bound_proved"]
            and _fraction_from_record(item["replay"]["J_interval"]["upper"]) == 0 for item in candidate)
        if (unique != row["unique_mapping_by_global_bound"] or feasible != row["candidate_feasible"]
                or upper != Fraction(row["candidate_upper_exact"])
                or ambiguous != row["two_feasible_zero_cost_mappings"]):
            raise ValueError("Candidate or mapping-gap verdict differs")
        root_minima = _replay_roots(case, row, input_hash, catalogue["v_floor"])
        case_results.append({"case_id": case["case_id"], "input_sha256": input_hash,
                             "candidate_upper_exact": str(upper), "candidate_feasible": feasible,
                             "minimum_wrong_mapping_lower_exact": str(minimum),
                             "positive_definite_competitors": sum(x["positive_definite"] for x in competitors),
                             "competitors": competitors,
                             "unique_mapping_by_global_bound": unique,
                             "two_feasible_zero_cost_mappings": ambiguous,
                             "gap_lower_exact": str(minimum - upper) if feasible else None,
                             "root_minima_exact": root_minima,
                             "root_replay_count_each_method": 24})
        print(f"independent replay {case['case_id']}: {len(competitors)} competitors, 24 roots/method",
              flush=True)
    checks = {
        "all_fixed_input_hashes_match": all(
            _sha(ROOT/name) == digest for name, digest in registration["input_sha256"].items()),
        "registered_outcomes": all(item[{"ambiguity_witnesses": "two_feasible_zero_cost_mappings",
                                         "strict_gap": "unique_mapping_by_global_bound"}[case["expect"]]]
                                   for case, item in zip(catalogue["cases"], case_results, strict=True)),
        "generic_bound_improves_on_both_unsplit_root_comparisons": all(
            Fraction(item["minimum_wrong_mapping_lower_exact"]) >
            max(map(Fraction, item["root_minima_exact"].values()))
            for case, item in zip(catalogue["cases"], case_results, strict=True) if case["expect"] == "strict_gap"),
        "independent_bareiss_and_root_replays_complete": all(row["root_replay_count_each_method"] == 24
                                                             for row in case_results),
        "claims_remain_diagnostic_only": registration["flags"] == {
            "interval_certified": False, "coverage_closed": False,
            "confirmed_match": False, "pruning": False},
    }
    payload = {"status": "PASS" if all(checks.values()) else "HOLD", "checks": checks,
               "cases": case_results,
               "verification_methods": {"gram_positive_definite": "independent exact integer Bareiss leading principal minors",
                                         "root_bounds": "fresh exact rational replay over 24 registered roots",
                                         "candidate_upper_depth": "fresh exact candidate replay"}}
    _write(RUN/"independent_verification.json", payload)
    print(f"independent verification={payload['status']}", flush=True)


def verify():
    registration = _read(REG)
    for name, digest in registration["source_sha256"].items():
        if _sha(SNAPSHOT/name) != digest:
            raise ValueError(f"Frozen source mismatch: {name}")
    for name, digest in registration["input_sha256"].items():
        if _sha(ROOT/name) != digest or _sha(SNAPSHOT/name) != digest:
            raise ValueError(f"Frozen input mismatch: {name}")
    if _sha(REG) != _sha(SNAPSHOT/"registration.json"):
        raise ValueError("Frozen registration mismatch")
    plan = registration["plan_snapshot"]
    if _sha(SNAPSHOT/plan["path"]) != plan["sha256"] or _sha(RUN/"registration.json") != _sha(REG):
        raise ValueError("Plan or run registration mismatch")
    manifest = _read(RUN/"artifact_manifest.json")["files"]
    for name, digest in manifest.items():
        if _sha(RUN/name) != digest:
            raise ValueError(f"Producer artifact hash mismatch: {name}")
    from dualstar.evaluation.process_supervisor import supervise

    monitor = RUN/"verifier_monitor"
    limits = registration["limits"]
    with tempfile.TemporaryDirectory(prefix="shuangxing-geometry-replay-") as temp:
        staged = Path(temp)/"root"
        shutil.copytree(SNAPSHOT, staged)
        staged_run = staged/RUN.relative_to(ROOT)
        shutil.copyfile(RUN/"registration.json", staged_run/"registration.json")
        shutil.copyfile(RUN/"analysis.json", staged_run/"analysis.json")
        # -I ignores the editable package and inherited PYTHONPATH as a source
        # preference: put the frozen source tree ahead of site packages.
        bootstrap = ("import runpy,sys; sys.path[:0] = ['dualstar_assoc']; "
                     "sys.argv = ['replay_geometry_identifiability_20261121.py','verify_worker']; "
                     "runpy.run_path('reports/replay_geometry_identifiability_20261121.py',run_name='__main__')")
        receipt = supervise([sys.executable, "-I", "-B", "-c", bootstrap], monitor,
                            wall_time_s=limits["wall_seconds"], max_rss_mib=limits["sampled_rss_mib"], cwd=staged)
        _write(RUN/"verifier_supervisor_receipt.json", receipt)
        if not receipt["worker_output_eligible_for_validation"]:
            raise RuntimeError(f"Independent verifier ineligible: {receipt['reason']}")
        verification_path = staged_run/"independent_verification.json"
        verification = _read(verification_path)
        with (RUN/"independent_verification.json").open("xb") as file:
            file.write(verification_path.read_bytes())
    _write(RUN/"verification.json", {
        "status": verification["status"], "checks": verification["checks"],
        "independent_verification_sha256": _sha(RUN/"independent_verification.json"),
        "producer_manifest_sha256": _sha(RUN/"artifact_manifest.json"),
        "verifier_terminal_sha256": _sha(monitor/"terminal.json"),
        "verifier_elapsed_s": receipt["elapsed_s"],
        "sampled_peak_rss_mib": receipt["sampled_peak_rss_mib"],
        "clean_frozen_snapshot": True,
    })
    print(f"independent replay {verification['status']} in {receipt['elapsed_s']:.2f}s", flush=True)
    if verification["status"] != "PASS":
        raise RuntimeError("The registered diagnostic acceptance criteria were not met")


def main():
    command = sys.argv[1]
    if command == "verify_worker":
        verify_worker()
    elif command == "verify":
        verify()
    else:
        raise ValueError("Expected verify or verify_worker")


if __name__ == "__main__":
    main()
