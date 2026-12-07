"""Rebuild the native prototype from exact partitions and proposal-only events.

No numerical proposer is imported. The producer uses this proof state as a
consumer; a fresh verifier reconstructs it from the input and the event log.
"""

from dataclasses import dataclass, replace
from fractions import Fraction
from functools import lru_cache, partial
from itertools import product

from dualstar.evaluation.f16_search_replay import _max_matching, _pose_graph, _records, checked_exclusions
from dualstar.f16_native_contract import ROTATION_MAX_DEPTH, ROTATION_PROBE_DEPTH
from dualstar.f16_search_contract import vector_record
from dualstar.utils import canonical_hash


@dataclass(frozen=True)
class _Triangle:
    vertices: tuple[str, str, str]
    deleted: frozenset = frozenset()
    checked: bool = False


@dataclass
class _Rotation:
    box: tuple
    cover: dict[str, _Triangle]
    sphere_refined: bool = False


class NativeEpochReplay:
    def __init__(self, case):
        self.case = case
        self.contract = case.native_contract()
        self.complete = frozenset(product(*map(range, case.shape)))
        self.matching = lru_cache(maxsize=256)(partial(_max_matching, case.shape))
        octants = {f"T{i}": _Triangle(tuple(a + s for a, s in zip("xyz", signs, strict=True)))
                   for i, signs in enumerate(product("-+", repeat=3))}
        self.active = {"R": _Rotation(((Fraction(-1), Fraction(1)),) * 3, octants)}
        self.midpoints = {}
        self.graphs = {}
        self.best, self.best_pose = (), None
        self.counts = dict(probe=0, rotate=0, sphere=0)
        self.local_exclusions = 0

    def _full(self):
        return len(self.best) == self.case.shape[0] == self.case.shape[1]

    def _forbidden(self, graph):
        return [len(self.matching(graph - {edge})) for edge in self.best]

    def _priority(self, leaf):
        graph = self.complete - leaf.deleted
        return max(self._forbidden(graph)) if self._full() else len(self.matching(graph))

    def next_action(self):
        """Pick an outer rotation by its complete inner upper, then refine it."""
        probes_left = self.counts["probe"] < self.contract["combined_probe_budget"]
        splits_left = self.counts["rotate"] + self.counts["sphere"] < self.case.policy.split_budget
        limit = len(self.best) - int(self._full())
        choices, relevant = [], False
        for rid, rotation in self.active.items():
            scores = {tid: self._priority(leaf) for tid, leaf in rotation.cover.items()}
            eligible = [tid for tid in scores if scores[tid] > limit]
            if not eligible:
                continue
            relevant = True
            depth = len(rid) - 1
            order = lambda tid: (-scores[tid], tid.count("/"), tid)
            pending = [tid for tid in eligible if not rotation.cover[tid].checked]
            action = None
            if probes_left and pending and (rid == "R" or depth >= ROTATION_PROBE_DEPTH):
                action = ["probe", rid, min(pending, key=order)]
            elif probes_left and splits_left:
                if depth >= ROTATION_PROBE_DEPTH and not pending and not rotation.sphere_refined:
                    action = ["sphere", rid, min(eligible, key=order)]
                elif depth < ROTATION_MAX_DEPTH:
                    action = ["rotate", rid, None]
            if action is not None:
                choices.append(((-max(scores.values()), -depth, rid), action))
        if choices:
            return min(choices)[1], None
        if not relevant:
            return None, "bounds_closed"
        if not probes_left:
            return None, "probe_budget"
        return None, "split_budget" if not splits_left else "rotation_depth_limit"

    def node(self, rid, tid):
        rotation = self.active[rid]
        return {"rotation_lower": vector_record(lo for lo, _ in rotation.box),
                "rotation_upper": vector_record(hi for _, hi in rotation.box),
                "translation_vertices": list(rotation.cover[tid].vertices)}

    def _rotate(self, rid):
        parent = self.active.pop(rid)
        widths = [hi - lo for lo, hi in parent.box]
        axis = widths.index(max(widths))
        lo, hi = parent.box[axis]
        mid = (lo + hi) / 2
        for digit, limits in enumerate(((lo, mid), (mid, hi))):
            box = parent.box[:axis] + (limits,) + parent.box[axis + 1:]
            # All inner leaves are copied; whole-parent exclusions remain
            # valid in descendants, while new centers have not been probed.
            cover = {tid: replace(leaf, checked=False) for tid, leaf in parent.cover.items()}
            self.active[rid + str(digit)] = _Rotation(box, cover)

    def _sphere(self, rid, tid):
        rotation = self.active[rid]
        leaf = rotation.cover.pop(tid)

        def midpoint(a, b):
            endpoints = sorted((a, b))
            key = "m_" + canonical_hash(endpoints)
            self.midpoints[key] = endpoints
            return key

        a, b, c = leaf.vertices
        d, e, f = midpoint(a, b), midpoint(b, c), midpoint(c, a)
        for index, rays in enumerate(((a, d, f), (d, b, e), (f, e, c), (d, e, f))):
            rotation.cover[f"{tid}/{index}"] = _Triangle(rays, leaf.deleted)
        rotation.sphere_refined = True

    def step(self, event):
        action, _ = self.next_action()
        if action is None or type(event) is not dict or event.get("action") != action:
            raise ValueError("Native F16 event disagrees with the reconstructed queue or budget")
        op, rid, tid = action
        _records(event, ("action", "pose", "bound") if op == "probe" else ("action",))
        if op == "rotate":
            self._rotate(rid)
        elif op == "sphere":
            self._sphere(rid, tid)
        else:
            key = f"{rid}:{tid}"
            pose, bound = event["pose"], event["bound"]
            if (any(type(value) is not dict or value.get("cell_id") != key for value in (pose, bound))
                    or pose.get("quaternion_wxyz") != bound.get("quaternion_wxyz")):
                raise ValueError("Native F16 proof belongs to another cell or pose")
            node = self.node(rid, tid)
            witnessed = frozenset(_pose_graph(self.case, node, self.midpoints, pose))
            proofs = checked_exclusions(self.case, node, self.midpoints, bound)
            leaf = self.active[rid].cover[tid]
            deleted = leaf.deleted | {tuple(row["key"][1:]) for row in proofs}
            if witnessed & deleted:
                raise ValueError("Native F16 exclusion contradicts a witnessed edge")
            self.active[rid].cover[tid] = replace(leaf, deleted=deleted, checked=True)
            self.local_exclusions += len(proofs)
            self.graphs[key] = witnessed
            candidate = self.matching(witnessed)
            if (-len(candidate), candidate) < (-len(self.best), self.best):
                self.best, self.best_pose = candidate, key
        self.counts[op] += 1

    def summary(self):
        outer, unchecked = {}, 0
        forbidden = [0] * len(self.best) if self._full() else None
        for rid, rotation in sorted(self.active.items()):
            leaves = {}
            for tid, leaf in sorted(rotation.cover.items()):
                graph = self.complete - leaf.deleted
                bounds = self._forbidden(graph) if forbidden is not None else None
                if bounds is not None:
                    forbidden = list(map(max, zip(forbidden, bounds, strict=True)))
                leaves[tid] = {"upper": len(self.matching(graph)), "forbidden_upper": bounds,
                               "checked": leaf.checked, "deleted_edges": sorted(map(list, leaf.deleted)),
                               "vertices": list(leaf.vertices)}
                unchecked += not leaf.checked
            outer[rid] = {"rotation_lower": vector_record(lo for lo, _ in rotation.box),
                          "rotation_upper": vector_record(hi for _, hi in rotation.box),
                          "upper": max(row["upper"] for row in leaves.values()), "sphere_frontier": leaves}
        upper = max(row["upper"] for row in outer.values())
        if upper < len(self.best):
            raise ValueError("Native F16 upper contradicts the verified lower")
        identity, competition = "not_applicable", None
        if forbidden is not None:
            alternative = None
            for key, graph in self.graphs.items():
                for index, edge in enumerate(self.best):
                    other = self.matching(graph - {edge})
                    if len(other) > forbidden[index]:
                        raise ValueError("Native F16 competition bound contradicts a verified pose")
                    if len(other) == len(self.best) and alternative is None:
                        alternative = {"pose_id": key, "mapping": self.case.opaque_pairs(other)}
            competition = {"upper": max(forbidden), "forbidden_edge_upper": forbidden, "alternative": alternative}
            identity = "ambiguous" if alternative else "excluded" if max(forbidden) < len(self.best) else "unresolved"
        return {"interval": [len(self.best), upper], "identity": identity, "competition": competition,
                "pose_id": self.best_pose, "mapping": self.case.opaque_pairs(self.best),
                "state": "candidate_match" if self.best else "undetermined", "confirmed_match": False,
                "frontier": outer, "rotation_frontier_count": len(outer),
                "product_frontier_count": sum(len(r.cover) for r in self.active.values()),
                "unchecked_cells": unchecked, "counts": self.counts.copy(),
                "local_verified_exclusions": self.local_exclusions, "midpoints": self.midpoints.copy(),
                "logical_stop": self.next_action()[1]}


def replay_native_epoch_artifact(case, artifact):
    _records(artifact, ("evidence", "summary"))
    evidence = artifact["evidence"]
    _records(evidence, ("contract", "events"))
    state = NativeEpochReplay(case)
    if (canonical_hash(evidence["contract"]) != canonical_hash(state.contract)
            or type(evidence["events"]) is not list
            or len(evidence["events"]) > state.contract["combined_probe_budget"] + case.policy.split_budget):
        raise ValueError("Native F16 evidence contract or budget changed")
    for event in evidence["events"]:
        state.step(event)
    summary = state.summary()
    if canonical_hash(summary) != canonical_hash(artifact["summary"]):
        raise ValueError("Native F16 summary differs from independent replay")
    return summary
