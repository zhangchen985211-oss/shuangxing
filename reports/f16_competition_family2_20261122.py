"""Second constructed family for the F16 full-bijection bridge (no data inputs)."""

from dualstar.f16_search_contract import SearchCase
from f16_bound_search_n5_contract_20261122 import TrialN5
from f16_competition_bridge_v2_20261122 import ARMS, _arms_monotone


METHOD = "f16-artificial-n5-competition-family2-v1"
ROSTER = ("b_side_repeat", "b_side_split", "square_partial")
INCUMBENT = (3, 0, 4, 2, 1)
SWAP = (3, 1, 4, 2, 0)
SHIFT = (1, -1, 1)
POINT_SEEDS = (
    ((2, 1, 4), (-3, 4, 2), (5, -2, 3), (7, 3, -6)),
    ((-4, 2, 5), (3, -5, 1), (2, 4, -3), (-6, 8, 3)),
    ((-5, -4, 7), (6, 2, -3), (-7, 8, 1), (8, 5, 4)),
    ((3, -8, 5), (-4, 7, -3), (8, 1, 6), (-6, -5, 2)),
)
DISTRACTOR_B1 = ((4, 5, -2), (5, -2, -4), (-3, 9, 2), (8, -5, 1))


def _add(u, v):
    return tuple(x + y for x, y in zip(u, v, strict=True))


def load_trials():
    trials = {}
    for name in ROSTER:
        side_a, side_b = [], []
        for epoch, seeds in enumerate(POINT_SEEDS):
            # For row 4, B observes twice the ray of row 1. A sees distinct rays.
            fifth = _add(tuple(2 * x for x in seeds[1]), SHIFT)
            if name != "b_side_repeat" and epoch == 3:
                fifth = _add(fifth, (0, 0, 4))
            a, b = (*seeds, fifth), [None] * 5
            for i, j in enumerate(INCUMBENT):
                b[j] = _add(a[i], SHIFT)
            if name == "square_partial":
                b[1] = DISTRACTOR_B1[epoch]
            side_a.append(a)
            side_b.append(tuple(b))
        case = SearchCase(name, tuple(side_a), tuple(side_b), 3e-5, "all_epochs", 0, 0, 0)
        trials[name] = TrialN5(case, 10, 96, 0, 10)
    return trials


def plan_gates(cases):
    repeat, split, partial = (cases[name] for name in ROSTER)
    split_local, split_prefix, split_full = (split["arms"][arm] for arm in ARMS)
    partial_full = partial["arms"]["full_120"]
    return {
        "one_sided_tie_retained": (
            repeat["witnessed_full_mappings"] == [list(INCUMBENT), list(SWAP)]
            and all(arm["identity"] == "ambiguous" and arm["interval"] == [5, 5]
                    and arm["competition"]["upper"] == 5
                    and arm["competition"]["alternative_witness"] == {
                        "pose_cell": repeat["pose_cell"], "mapping": list(SWAP)}
                    for arm in repeat["arms"].values())
            and repeat["arms"]["full_120"]["possible_full_mappings"] == [list(INCUMBENT), list(SWAP)]),
        "split_only_closes_after_full_bridge": (
            split["witnessed_full_mappings"] == [list(INCUMBENT)]
            and all(arm["interval"] == [5, 5] for arm in split["arms"].values())
            and all(arm["identity"] == "unresolved" and arm["competition"]["upper"] == 5
                    for arm in (split_local, split_prefix))
            and split_full["identity"] == "excluded" and split_full["competition"]["upper"] == 4
            and split_full["possible_full_mappings"] == [list(INCUMBENT)]),
        "square_partial_never_reports_bijection_identity": (
            not partial["witnessed_full_mappings"]
            and all(arm["identity"] == "not_applicable" and arm["competition"] is None
                    for arm in partial["arms"].values())),
        "square_partial_closes_cardinality_only": (
            all(partial["arms"][arm]["interval"] == [4, 5] for arm in ("local_only", "prefix_12"))
            and partial_full["interval"] == [4, 4] and not partial_full["possible_full_mappings"]),
        "monotone_without_confirmation": all(_arms_monotone(row) and row["confirmed_match"] is False
                                            for row in cases.values()),
        "no_local_wall_cutoff": all(row["local_stop"] is not None for row in cases.values()),
    }
