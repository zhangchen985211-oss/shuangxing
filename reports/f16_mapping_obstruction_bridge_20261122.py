"""Bridge old mapping-level obstruction certificates into the current N5 ledger."""
from itertools import product
from pathlib import Path

from dualstar.evaluation.f16_adaptation_replay import replay_adaptation
from dualstar.evaluation.f16_coverage_replay import read_record
from dualstar.utils import canonical_hash, sha256_file
from f16_bound_matching_n5_20261122 import maximum_matching
from f16_bound_search_n5_replay_20261122 import replay_n5
from f16_rotation_upper_split_contract_20261122 import load_rotation_trial
from dualstar.f16_adaptation_contract import load_comparison


ROOT = Path(__file__).resolve().parents[1]
METHOD = "f16-artificial-mapping-obstruction-bridge-n5-v1"
SOURCE_FIXTURE = "configs/f16_artificial_adaptation_v1.json"
OLD_ROTATED_SEARCH = "runs/20261119_f16_artificial_adaptation_v1/rotated_full--joint_bound/search.json"
OLD_AMBIGUOUS_SEARCH = "runs/20261119_f16_artificial_adaptation_v1/ambiguous_full--joint_bound/search.json"
CURRENT_N5_SEARCH = "runs/20261122_f16_rotation_upper_split_v1/rotation_upper_split/worker/draft/search.json"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _mapping_from_edges(edges, n):
    _require(type(edges) is list and len(edges) == n, "Invalid incumbent edge list")
    mapping = [-1] * n
    for edge in edges:
        _require(type(edge) is list and len(edge) == 2 and all(type(x) is int for x in edge),
                 "Invalid incumbent edge")
        i, j = edge
        _require(0 <= i < n and 0 <= j < n and mapping[i] == -1, "Incumbent is not a row mapping")
        mapping[i] = j
    _require(sorted(mapping) == list(range(n)), "Incumbent is not a bijection")
    return tuple(mapping)


def _matches(graph, mapping):
    return all((i, j) in graph for i, j in enumerate(mapping))


def _bridge_competition(summary, survivors):
    n = 5
    complete = frozenset(product(range(n), range(n)))
    incumbent = _mapping_from_edges(summary["mapping"], n)
    by_edge = [0] * n
    alternative = None
    for rotation_id, rotation in sorted(summary["frontier"].items()):
        for sphere_id, leaf in sorted(rotation["sphere_frontier"].items()):
            graph = complete - {tuple(edge) for edge in leaf["deleted_edges"]}
            for index, edge in enumerate(summary["mapping"]):
                reduced = graph - {tuple(edge)}
                full_options = [mapping for mapping in survivors if _matches(reduced, mapping)]
                upper = n if full_options else len(maximum_matching((n, n), reduced))
                if upper > by_edge[index]:
                    by_edge[index] = upper
                if full_options and alternative is None:
                    alternative = {"pose_cell": f"{rotation_id}:{sphere_id}",
                                   "mapping": list(full_options[0])}
    return {"upper": max(by_edge), "forbidden_edge_upper": by_edge,
            "alternative": alternative, "survivor_count": len(survivors)}


def bridge_summary(root=ROOT):
    fixture = read_record(Path(root) / SOURCE_FIXTURE)
    cases = load_comparison(fixture)
    current_trial = load_rotation_trial(root)
    current_case = cases["ambiguous_full"]
    _require(current_case.bearing_a == current_trial.case.bearing_a
             and current_case.bearing_b == current_trial.case.bearing_b
             and current_case.epsilon_rad == current_trial.case.epsilon_rad
             and current_case.mode == current_trial.case.mode,
             "Current N5 input does not match the old ambiguous_full input")

    old_ambiguous_evidence = read_record(Path(root) / OLD_AMBIGUOUS_SEARCH)
    old_ambiguous = replay_adaptation(current_case, old_ambiguous_evidence, "joint_bound")
    _require(old_ambiguous["interval"] == [5, 5]
             and old_ambiguous["identity"] == "ambiguous"
             and old_ambiguous["competition"]["upper"] == 5
             and old_ambiguous["obstruction_attempts"] == 120
             and old_ambiguous["obstruction_exclusions"] == 118
             and len(old_ambiguous["possible_full_mappings"]) == 2
             and old_ambiguous["full_mapping_scan_complete"],
             "Old ambiguous mapping obstruction replay changed")

    current_artifact = read_record(Path(root) / CURRENT_N5_SEARCH)
    current_n5 = replay_n5(current_trial, current_artifact)
    _require(current_n5["interval"] == [5, 5]
             and current_n5["identity"] == "ambiguous"
             and current_n5["competition"]["upper"] == 5
             and sorted({row["upper"] for row in current_n5["frontier"].values()}) == [4, 5],
             "Current N5 rotation split replay changed")

    survivors = {tuple(mapping) for mapping in old_ambiguous["possible_full_mappings"]}
    incumbent = _mapping_from_edges(current_n5["mapping"], 5)
    _require(incumbent in survivors, "Global obstruction replay removed the current N5 incumbent")
    bridged = _bridge_competition(current_n5, survivors)
    _require(bridged["upper"] == 5 and bridged["forbidden_edge_upper"] == [5] * 5
             and bridged["alternative"] is not None,
             "Mapping obstruction bridge unexpectedly closed the ambiguous N5 case")

    old_rotated_evidence = read_record(Path(root) / OLD_ROTATED_SEARCH)
    old_rotated = replay_adaptation(cases["rotated_full"], old_rotated_evidence, "joint_bound")
    _require(old_rotated["interval"] == [5, 5]
             and old_rotated["identity"] == "excluded"
             and old_rotated["competition"]["upper"] == 4
             and old_rotated["obstruction_attempts"] == 120
             and old_rotated["obstruction_exclusions"] == 119
             and old_rotated["full_mapping_scan_complete"],
             "Old positive mapping obstruction control changed")

    return {
        "method": METHOD,
        "source_fixture": SOURCE_FIXTURE,
        "current_n5_search": CURRENT_N5_SEARCH,
        "old_ambiguous_search": OLD_AMBIGUOUS_SEARCH,
        "old_rotated_search": OLD_ROTATED_SEARCH,
        "source_fixture_sha256": sha256_file(Path(root) / SOURCE_FIXTURE),
        "current_n5_search_sha256": sha256_file(Path(root) / CURRENT_N5_SEARCH),
        "old_ambiguous_search_sha256": sha256_file(Path(root) / OLD_AMBIGUOUS_SEARCH),
        "old_rotated_search_sha256": sha256_file(Path(root) / OLD_ROTATED_SEARCH),
        "current_n5": {
            "interval": current_n5["interval"],
            "identity": current_n5["identity"],
            "competition": current_n5["competition"],
            "rotation_upper_levels": sorted({row["upper"] for row in current_n5["frontier"].values()}),
        },
        "old_ambiguous_mapping_obstruction": {
            "interval": old_ambiguous["interval"],
            "identity": old_ambiguous["identity"],
            "competition": old_ambiguous["competition"],
            "obstruction_attempts": old_ambiguous["obstruction_attempts"],
            "obstruction_exclusions": old_ambiguous["obstruction_exclusions"],
            "possible_full_mappings": old_ambiguous["possible_full_mappings"],
        },
        "bridge": {
            "input_match": True,
            "incumbent_in_survivors": True,
            "competition": bridged,
            "closed_below_five": False,
        },
        "old_rotated_positive_control": {
            "interval": old_rotated["interval"],
            "identity": old_rotated["identity"],
            "competition": old_rotated["competition"],
            "obstruction_attempts": old_rotated["obstruction_attempts"],
            "obstruction_exclusions": old_rotated["obstruction_exclusions"],
            "note": "separate rotated_full input; positive control for the mapping-level certificate, not the current N5 local queue",
        },
        "policy": {
            "truth_read": False,
            "formal_reference_admitted": False,
            "production_source_modified": False,
            "pilot32_eligible": False,
            "identity_confirmed": False,
        },
    }


if __name__ == "__main__":
    print(canonical_hash(bridge_summary()))
