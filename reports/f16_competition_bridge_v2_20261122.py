"""Artificial full-cover and full-bijection bound composition, proof replay only."""

from dataclasses import replace
from functools import cache
from itertools import permutations
from pathlib import Path

from dualstar.evaluation.f16_adaptation_replay import _exclusions
from dualstar.evaluation.f16_coverage_replay import read_record
from dualstar.evaluation.f16_search_replay import _records
from dualstar.f16_adaptation_contract import full_mappings, load_comparison
from dualstar.utils import canonical_hash
from f16_bound_matching_n5_20261122 import maximum_matching
from f16_bound_search_n5_contract_20261122 import ROOT, TrialN5
from f16_bound_search_n5_replay_20261122 import replay_n5_evidence


METHOD = "f16-artificial-n5-competition-bridge-v2"
FIXTURE = "configs/f16_artificial_adaptation_v1.json"
ROSTER = ("repeated_fourth", "separated_fourth")
INCUMBENT = (2, 4, 0, 3, 1)
SWAP = (4, 2, 0, 3, 1)
ARMS = {"local_only": 0, "prefix_12": 12, "full_120": 120}


def load_trials(root=ROOT):
    base = load_comparison(read_record(Path(root) / FIXTURE))["ambiguous_full"]
    a_last, b_last = base.bearing_a[-1], base.bearing_b[-1]
    if (len(base.epochs) != 3 or any(a[0] != a[1] or b[2] != b[4]
                                     for a, b in zip(base.bearing_a, base.bearing_b, strict=True))
            or any(b_last[j] != tuple(x + 1 for x in a_last[i]) for i, j in enumerate(INCUMBENT))):
        raise ValueError("The registered duplicated-track control changed")
    a_edit, b_edit = list(a_last), list(b_last)
    # Modify the same physical point in the two cameras; X_B = X_A + (1,1,1).
    # No magnitude tuning, pose fitting, or changes to the first three epochs.
    for epoch, i in ((a_edit, 1), (b_edit, 4)):
        x, y, z = epoch[i]
        epoch[i] = (x, y + 4, z)
    return {name: TrialN5(replace(base, name=name, bearing_a=base.bearing_a + (tuple(a),),
                                  bearing_b=base.bearing_b + (tuple(b),)), 10, 96, 0, 10)
            for name, a, b in zip(ROSTER, (a_last, a_edit), (b_last, b_edit), strict=True)}


def contract(trial):
    return {"method": METHOD, "local_trial": trial.contract(), "epochs": len(trial.case.epochs),
            "attempts_by_arm": ARMS.copy(),
            "obstruction_order": "lexicographic permutation prefix; null or unvisited remains possible",
            "composition": "post-search full-bijection cap per covered leaf, never delete individual edges",
            "evidence": "share local cover and same-pose witnesses across arms; not a scheduling comparison"}


def combine_bounds(shape, leaf_graphs, witness_graphs, arms):
    """Apply verified full-bijection exclusions without changing partial matches.

    A covered leaf can support a feasible full bijection only if all its edges
    remain in that *same* leaf, and the bijection is not ruled out at all poses.
    Only an exact same-pose graph, not an upper graph, can witness ambiguity.
    """
    n, m = shape
    if not 1 <= n == m <= 5 or not leaf_graphs:
        raise ValueError("Expected a nonempty full cover for a small square input")
    mapping_edges = {p: frozenset(enumerate(p)) for p in permutations(range(n))}

    @cache
    def options(graph):
        return frozenset(p for p, edges in mapping_edges.items() if edges <= graph)

    best, pose, witnessed = (), None, {}
    for key, graph in witness_graphs.items():
        candidate = maximum_matching(shape, graph)
        if (-len(candidate), candidate) < (-len(best), best):
            best, pose = candidate, key
        for p in sorted(options(graph)):
            witnessed.setdefault(p, key)

    competing = len(best) == n
    incumbent = tuple(j for _, j in best) if competing else None
    alternative = next((p for p in sorted(witnessed) if p != incumbent), None)
    witness_by_edge = [max(len(maximum_matching(shape, graph - {edge})) for graph in witness_graphs.values())
                       for edge in best] if competing else []
    # Cache local graph computations between the three comparison arms.
    leaf_bounds = [(options(graph), len(maximum_matching(shape, graph)),
                    [len(maximum_matching(shape, graph - {edge})) for edge in best] if competing else [])
                   for graph in dict.fromkeys(leaf_graphs)]
    out = {}
    for arm, excluded in arms.items():
        upper, by_edge, possible = 0, [0] * len(best), set()
        for local_options, local_upper, local_by_edge in leaf_bounds:
            surviving = local_options - excluded
            possible.update(surviving)
            upper = max(upper, min(local_upper, n if surviving else n - 1))
            if competing:
                by_edge = [max(old, min(cap, n if any(p[i] != j for p in surviving) else n - 1))
                           for (i, j), old, cap in zip(best, by_edge, local_by_edge, strict=True)]
        if (upper < len(best) or not possible.issuperset(witnessed)
                or any(lower > cap for lower, cap in zip(witness_by_edge, by_edge))):
            raise ValueError("Combined bound contradicts a verified pose witness")
        comp, identity = None, "not_applicable"
        if competing:
            arm_alternative = next((p for p in sorted(witnessed)
                                    if p != incumbent and p not in excluded), None)
            comp = {"upper": max(by_edge), "forbidden_edge_upper": by_edge,
                    "alternative_witness": None if arm_alternative is None else {
                        "pose_cell": witnessed[arm_alternative], "mapping": list(arm_alternative)}}
            identity = ("ambiguous" if arm_alternative is not None
                        else "excluded" if max(by_edge) < n else "unresolved")
        out[arm] = {"interval": [len(best), upper], "identity": identity, "competition": comp,
                    "possible_full_mappings": [list(p) for p in sorted(possible)],
                    "obstruction_exclusions": len(excluded)}
    return {"pose_cell": pose, "mapping": list(map(list, best)),
            "witnessed_full_mappings": [list(p) for p in sorted(witnessed)],
            "arms": out, "confirmed_match": False}


def replay_bridge(trial, local, evidence, local_sha256):
    case = trial.case
    _records(evidence, ("contract", "local_search_sha256", "obstructions"))
    _records(local, ("evidence", "summary"))
    if (canonical_hash(evidence["contract"]) != canonical_hash(contract(trial))
            or evidence["local_search_sha256"] != local_sha256
            or case.shape != (5, 5) or case.mode != "all_epochs" or len(case.epochs) != 4):
        raise ValueError("Changed N5 bridge input, scope or underlying search")
    state = replay_n5_evidence(trial, local["evidence"])
    prior = state.summary()
    if canonical_hash(prior) != canonical_hash(local["summary"]):
        raise ValueError("Local summary does not replay")
    leaves = [state.full_graph - leaf.deleted for r in state.active.values() for leaf in r.sphere.values()]
    mappings = full_mappings(case)
    excluded = _exclusions(case, evidence["obstructions"], mappings, ARMS["full_120"])
    result = combine_bounds(case.shape, leaves, state.graphs,
                            {arm: excluded.intersection(mappings[:stop]) for arm, stop in ARMS.items()})
    base = result["arms"]["local_only"]
    if (any(base[k] != prior[k] for k in ("interval", "identity")) or result["mapping"] != prior["mapping"]
            or (base["competition"] is not None and any(base["competition"][k] != prior["competition"][k]
                                                        for k in ("upper", "forbidden_edge_upper")))):
        raise ValueError("Local-only arm differs from the reconstructed N5 search")
    for arm, stop in ARMS.items():
        result["arms"][arm]["obstruction_attempts"] = stop
    return {**result, "local_search_sha256": local_sha256, "local_counts": prior["counts"],
            "local_stop": prior["logical_stop"], "rotation_frontier_count": prior["rotation_frontier_count"],
            "product_frontier_count": prior["product_frontier_count"],
            "unprobed_product_leaves": prior["unprobed_product_leaves"]}


def _arms_monotone(row):
    arms = [row["arms"][name] for name in ARMS]
    for earlier, later in zip(arms, arms[1:], strict=False):
        if later["interval"][1] > earlier["interval"][1]:
            return False
        if not set(map(tuple, later["possible_full_mappings"])).issubset(
                set(map(tuple, earlier["possible_full_mappings"]))):
            return False
        if later["competition"] is not None and any(
                x > y for x, y in zip(later["competition"]["forbidden_edge_upper"],
                                      earlier["competition"]["forbidden_edge_upper"], strict=True)):
            return False
    return True


def plan_gates(cases):
    """Report missed hypotheses as such, without extending or changing the pair."""
    control, changed = (cases[name] for name in ROSTER)
    baseline, prefix, full = (changed["arms"][arm] for arm in ARMS)
    return {
        "repeated_control_preserves_real_tie": (
            control["witnessed_full_mappings"] == [list(INCUMBENT), list(SWAP)]
            and all(arm["interval"] == [5, 5] and arm["identity"] == "ambiguous"
                    and arm["competition"]["upper"] == 5
                    and arm["competition"]["alternative_witness"]["pose_cell"] == control["pose_cell"]
                    for arm in control["arms"].values())),
        "edit_preserves_incumbent": changed["witnessed_full_mappings"] == [list(INCUMBENT)]
        and all(arm["interval"] == [5, 5] for arm in changed["arms"].values()),
        "local_and_prefix_do_not_prematurely_exclude": all(
            arm["identity"] == "unresolved" and arm["competition"]["upper"] == 5 for arm in (baseline, prefix)),
        "complete_bridge_excludes_other_full_bijections": (
            full["identity"] == "excluded" and full["competition"]["upper"] < 5
            and full["possible_full_mappings"] == [list(INCUMBENT)]),
        "composition_never_increases_bounds_or_adds_mappings": all(_arms_monotone(row) for row in cases.values()),
        "same_structural_budget_not_wall_cutoff": all(row["local_stop"] is not None for row in cases.values()),
    }
