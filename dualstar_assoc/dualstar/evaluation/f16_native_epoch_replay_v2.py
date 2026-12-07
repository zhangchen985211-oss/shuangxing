"""Independent replay for the second native first-epoch F16 prototype."""

from fractions import Fraction

from dualstar.evaluation.f16_local_replay import verify_witness
from dualstar.evaluation.f16_native_epoch_replay import NativeEpochReplay
from dualstar.evaluation.f16_search_replay import _indexed_proofs, _records
from dualstar.evaluation.f16_search_replay import _pose_graph, checked_exclusions
from dualstar.f16_native_contract import ROTATION_MAX_DEPTH
from dualstar.f16_public_contract import anchor_baseline
from dualstar.f16_search_contract import read_vector
from dualstar.utils import canonical_hash


METHOD_ID = "f16-native-epoch-separator-prototype-v2"
SCHEMA = "f16-native-epoch-evidence-v2"
ROTATION_PROBE_DEPTH_V2 = 2


def native_v2_contract(case):
    base = case.native_contract()
    return {
        **base,
        "schema": SCHEMA,
        "method": METHOD_ID,
        "search_schedule": "two_registered_identity_rotation_seeds; breadth_first_rotation_to_depth_2; sphere_split; balanced_pose_probes",
        "seed_pose_budget": min(2, case.policy.pose_budget),
        "pose_budget_semantics": "seed_and_cell_center_poses_share_pose_budget",
        "cell_budget_semantics": "cell_center_probes_only",
        "rotation_probe_depth": ROTATION_PROBE_DEPTH_V2,
        "rotation_max_depth": ROTATION_MAX_DEPTH,
        "evidence": "ordered_seed_split_and_probe_events_replayed_from_the_root_cover",
    }


def _anchor_graph(case, key, record):
    _records(record, ("cell_id", "quaternion_wxyz", "baseline_a", "witnesses"))
    index = int(key[-1])
    quaternion = read_vector(record["quaternion_wxyz"], 4)
    baseline = read_vector(record["baseline_a"], 3)
    if (key != f"anchor-{index}" or quaternion != (1, 0, 0, 0)
            or baseline != anchor_baseline(case, index)):
        raise ValueError("Native F16 seed differs from its registered identity-rotation pose")

    graphs = {epoch: set() for epoch in case.epochs}
    diagonal_witness = False
    for (epoch, i, j), point, _ in _indexed_proofs(record["witnesses"], case, "point_a"):
        if not verify_witness(case.bearing_a[epoch][i], case.bearing_b[epoch][j], quaternion,
                              baseline, case.epsilon_rad, point):
            raise ValueError("Native F16 seed witness does not replay")
        graphs[epoch].add((i, j))
        if (epoch, i, j) == (case.epochs[0], index, index):
            expected_point = tuple(Fraction(value) for value in case.bearing_a[epoch][i])
            diagonal_witness = point == expected_point
    if not diagonal_witness:
        raise ValueError("Native F16 seed omits its registered positive-depth anchor witness")
    return set.intersection(*graphs.values())


class NativeEpochReplayV2(NativeEpochReplay):
    """Reconstruct seed witnesses and a breadth-first nested-search prefix."""

    def __init__(self, case):
        super().__init__(case)
        self.contract = native_v2_contract(case)
        self.counts["seed"] = 0
        self.anchor_count = self.contract["seed_pose_budget"]

    def next_action(self):
        if self.counts["seed"] < self.anchor_count:
            return ["seed", f"anchor-{self.counts['seed']}", None], None

        probes_left = (self.counts["seed"] + self.counts["probe"] < self.case.policy.pose_budget
                       and self.counts["probe"] < self.case.policy.cell_budget)
        splits_left = self.counts["rotate"] + self.counts["sphere"] < self.case.policy.split_budget
        limit = len(self.best) - int(self._full())
        candidates, relevant = [], False

        for rid, rotation in self.active.items():
            scores = {tid: self._priority(leaf) for tid, leaf in rotation.cover.items()}
            eligible = [tid for tid, score in scores.items() if score > limit]
            if not eligible:
                continue
            relevant = True
            depth = len(rid) - 1
            pending = [tid for tid in eligible if not rotation.cover[tid].checked]
            cell_order = lambda tid: (-scores[tid], tid.count("/"), tid)

            if splits_left and depth < ROTATION_PROBE_DEPTH_V2:
                candidates.append((0, -max(scores.values()), depth, rid,
                                   ["rotate", rid, None]))
            elif splits_left and not rotation.sphere_refined:
                tid = min(eligible, key=cell_order)
                candidates.append((0, -scores[tid], depth, rid,
                                   ["sphere", rid, tid]))
            elif probes_left and pending and depth >= ROTATION_PROBE_DEPTH_V2:
                checked = sum(leaf.checked for leaf in rotation.cover.values())
                tid = min(pending, key=cell_order)
                candidates.append((1, checked, -scores[tid], depth, rid,
                                   ["probe", rid, tid]))

        if candidates:
            selected = min(candidates)
            return selected[-1], None

        if not relevant:
            return None, "bounds_closed"
        if not probes_left and self.counts["seed"] + self.counts["probe"] >= self.case.policy.pose_budget:
            return None, "pose_budget"
        if not probes_left and self.counts["probe"] >= self.case.policy.cell_budget:
            return None, "cell_budget"

        has_pending = any(
            self._priority(leaf) > limit and not leaf.checked
            for rotation in self.active.values() for leaf in rotation.cover.values()
        )
        if not has_pending and splits_left:
            refinable = [rid for rid, rotation in self.active.items()
                         if len(rid) - 1 < ROTATION_MAX_DEPTH
                         and any(self._priority(leaf) > limit for leaf in rotation.cover.values())]
            if refinable:
                shallowest = min(len(rid) - 1 for rid in refinable)
                rid = min(rid for rid in refinable if len(rid) - 1 == shallowest)
                return ["rotate", rid, None], None

        if not splits_left:
            return None, "split_budget"
        if not probes_left:
            return None, "probe_budget"
        return None, "rotation_depth_limit"

    def step(self, event):
        action, _ = self.next_action()
        if action is None or type(event) is not dict or event.get("action") != action:
            raise ValueError("Native F16 v2 event disagrees with the reconstructed queue or budget")
        if action[0] != "seed":
            return super().step(event)

        _records(event, ("action", "pose"))
        key = action[1]
        witnessed = frozenset(_anchor_graph(self.case, key, event["pose"]))
        self.graphs[key] = witnessed
        candidate = self.matching(witnessed)
        if (-len(candidate), candidate) < (-len(self.best), self.best):
            self.best, self.best_pose = candidate, key
        self.counts["seed"] += 1


def replay_native_epoch_artifact_v2(case, artifact):
    _records(artifact, ("evidence", "summary"))
    evidence = artifact["evidence"]
    _records(evidence, ("contract", "events"))
    state = NativeEpochReplayV2(case)
    maximum_events = case.policy.pose_budget + case.policy.split_budget
    if (canonical_hash(evidence["contract"]) != canonical_hash(state.contract)
            or type(evidence["events"]) is not list or len(evidence["events"]) > maximum_events):
        raise ValueError("Native F16 v2 evidence contract or budget changed")
    for event in evidence["events"]:
        state.step(event)
    summary = state.summary()
    if canonical_hash(summary) != canonical_hash(artifact["summary"]):
        raise ValueError("Native F16 v2 summary differs from independent replay")
    return summary
