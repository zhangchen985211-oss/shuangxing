"""Explain the F16 v2 rotation budget using saved metadata and exact radius bounds."""

from fractions import Fraction as F
import json
from pathlib import Path

from dualstar.evaluation.exact_bound_replay import RationalInterval, _sqrt_enclosure
from dualstar.evaluation.f16_cell_replay import _PI, rotation_margin
from dualstar.evaluation.f16_coverage_replay import read_record
from dualstar.f16_search_contract import read_vector
from dualstar.utils import sha256_file


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "20261122_f16_native_epoch_isolated_v3"
CONFIG = Path("configs/f16_public_pilot_v1.json")
SCRIPT = Path("reports/f16_native_rotation_budget_20261122.py")


def audit(root=ROOT):
    registration_path = root / "reports" / f"{RUN_ID}_registration.json"
    report_path = root / "reports" / f"{RUN_ID}_report.json"
    registration, report = map(read_record, (registration_path, report_path))
    config_hash = sha256_file(root / CONFIG)
    if config_hash != registration["files"][CONFIG.as_posix()]:
        raise ValueError("Registered logical budget configuration changed")
    config = read_record(root / CONFIG)
    policy = {key: val for key, val in config.items() if key not in {"schema", "roster"}}
    budget = policy["split_budget"]
    method = "f16-native-epoch-separator-prototype-v2"
    if (registration["method"] != method or report["method"] != method
            or set(registration["scene_ids"]) != set(report["cases"])):
        raise ValueError("Expected the frozen v2 development receipt")
    cases, input_hashes, epsilons = {}, {}, set()
    for scene, row in sorted(report["cases"].items()):
        relative = Path("runs") / RUN_ID / scene / "search/final.json"
        digest = sha256_file(root / relative)
        if digest != row["artifact_sha256"]:
            raise ValueError("Saved search artifact no longer matches the run report")
        input_hashes[relative.as_posix()] = digest
        saved = read_record(root / relative)
        summary, evidence = saved["summary"], saved["evidence"]
        if evidence["contract"]["policy"] != policy or summary != row["summary"]:
            raise ValueError("Saved search metadata does not match the registered run")
        epsilon = F(evidence["contract"]["epsilon_rad"])
        epsilons.add(epsilon)
        probes = [e for e in evidence["events"] if e["action"][0] == "probe"]
        depths, radius = set(), []
        for probe in probes:
            _, rid, _ = probe["action"]
            depths.add(len(rid) - 1)
            m = rotation_margin(summary["frontier"][rid], read_vector(probe["bound"]["quaternion_wxyz"], 4))
            radius.append(m.halfwidth_upper_rad)
            if (epsilon + m.halfwidth_upper_rad + m.center_error_upper_rad < _PI.upper / 2
                    or probe["bound"]["exclusions"]):
                raise ValueError("Saved probe did not take the expected full-graph fallback")
        cases[scene] = {"probes": len(probes), "rotation_depths": sorted(depths),
                        "halfwidth_upper_min_rad": float(min(radius)),
                        "verified_exclusions": summary["local_verified_exclusions"]}

    if len(epsilons) != 1:
        raise ValueError("Expecting one common registered development angle")
    epsilon = epsilons.pop()
    widths, radii = [F(1)] * 3, []
    for _ in range(13):
        radii.append(_PI * _sqrt_enclosure(sum(w*w for w in widths)))
        widths[widths.index(max(widths))] /= 2

    def gate(label, ceiling):
        d = next(d for d, band in enumerate(radii) if epsilon + band.upper < ceiling.lower)
        if not d or not all(epsilon + band.lower >= ceiling.upper for band in radii[:d]):
            raise ValueError("Cannot certify a minimum eligible bisection depth")
        return {"bound": label, "minimum_depth_ignoring_center_error": d,
                "minimum_rotation_splits_to_reach_depth_in_every_leaf": (1 << d) - 1}

    shallowest_upper = (1 + budget).bit_length() - 1
    return {"scope": "Saved v2 artifacts only. Longest-side bisection retaining all rotation leaves.",
            "run_id": RUN_ID, "epsilon_rad": float(epsilon), "cases": cases,
            "split_budget_including_sphere_splits": budget,
            "shallowest_rotation_leaf_depth_at_most": shallowest_upper,
            "shallow_rotation_radius_lower_rad_display": float(radii[shallowest_upper].lower),
            "necessary_depth_gates": [gate("separator/pi_over_two", _PI * F(1, 2)),
                                      gate("interval_wedge/one_radian", RationalInterval(1, 1))],
            "parent_sha256": {**input_hashes, CONFIG.as_posix(): config_hash,
                              SCRIPT.as_posix(): sha256_file(root / SCRIPT),
                              **{str(p.relative_to(root)): sha256_file(p)
                                                 for p in (registration_path, report_path)}},
            "project_observations_read": False, "solver_runs": 0}


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, sort_keys=True, allow_nan=False))
