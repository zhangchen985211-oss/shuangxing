"""N5 proof-only replay. Reuse the frozen N2 cover and scheduler, not its matcher."""
from dualstar.evaluation.f16_search_replay import _pose_graph, checked_exclusions
from dualstar.f16_search_contract import vector_record
from dualstar.utils import canonical_hash
from f16_bound_matching_n5_20261122 import maximum_matching
from f16_bound_search_replay_20261121 import Replay, Sphere


class ReplayN5(Replay):
    def _matching(self, graph):
        return maximum_matching(self.case.shape, frozenset(graph))

    def _objective(self, graph):
        return len(self._matching(graph))

    def _forbidden(self, graph):
        return [self._objective(graph - {edge}) for edge in self.best]

    def step(self, event):
        action, _ = self.next()
        if action is None or type(event) is not dict or event.get("action") != action:
            raise ValueError("N5 event disagrees with reconstructed queue/budget")
        op, r, t = action
        expected_fields = {"action", "selection", "bound", "pose"} if op == "probe" else {"action", "selection"}
        if set(event) != expected_fields or canonical_hash(event["selection"]) != canonical_hash(self.selection(action)):
            raise ValueError("N5 event queue view changed")
        self._note_order(action)
        if op == "rotate":
            self._bisect_rotation(r)
        elif op == "sphere":
            self._bisect_sphere(r, t)
        else:
            key = f"{r}:{t}"
            if any(type(event[name]) is not dict or event[name].get("cell_id") != key
                   for name in ("bound", "pose")):
                raise ValueError("N5 evidence is attached to the wrong product cell")
            node = self.node(r, t)
            proofs = checked_exclusions(self.case, node, self.midpoints, event["bound"])
            witnessed = frozenset(_pose_graph(self.case, node, self.midpoints, event["pose"]))
            leaf = self.active[r].sphere[t]
            deleted = self.axis | {tuple(row["key"][1:]) for row in proofs}
            if witnessed & (leaf.deleted | deleted):
                raise ValueError("N5 own-cell exclusion contradicts a witnessed edge")
            self.active[r].sphere[t] = Sphere(leaf.rays, leaf.deleted | deleted, True)
            self.local_exclusions += len(proofs)
            self.graphs[key] = witnessed
            candidate = self._matching(witnessed)
            if (-len(candidate), candidate) < (-len(self.best), self.best):
                self.best_pose, self.best = key, candidate
        self.counts[op] += 1

    def summary(self):
        outer, total, unchecked = {}, 0, 0
        full = self._full()
        by_edge = [0] * len(self.best)
        for r, rotation in sorted(self.active.items()):
            leaves = {}
            for t, leaf in sorted(rotation.sphere.items()):
                graph = self.full_graph - leaf.deleted
                forbidden = self._forbidden(graph) if full else None
                if forbidden is not None:
                    by_edge = list(map(max, zip(by_edge, forbidden, strict=True)))
                leaves[t] = {"upper": self._objective(graph), "forbidden_upper": forbidden,
                             "checked": leaf.checked, "deleted_edges": sorted(map(list, leaf.deleted)),
                             "vertices": list(leaf.rays)}
                total += 1
                unchecked += not leaf.checked
            outer[r] = {"rotation_lower": vector_record(lo for lo, _ in rotation.box),
                        "rotation_upper": vector_record(hi for _, hi in rotation.box),
                        "upper": max(cell["upper"] for cell in leaves.values()), "sphere_frontier": leaves}
        upper = max(cell["upper"] for cell in outer.values())
        if upper < len(self.best):
            raise ValueError("N5 global upper contradicts the verified lower")
        identity, competition = "not_applicable", None
        if full:
            alternative = None
            for cell, graph in self.graphs.items():
                for i, edge in enumerate(self.best):
                    other = self._matching(graph - {edge})
                    if len(other) > by_edge[i]:
                        raise ValueError("N5 competition bound contradicts a verified witness")
                    if len(other) == len(self.best) and alternative is None:
                        alternative = {"pose_cell": cell, "mapping": list(map(list, other))}
            competition = {"upper": max(by_edge), "forbidden_edge_upper": by_edge, "alternative": alternative}
            identity = "ambiguous" if alternative else "excluded" if max(by_edge) < len(self.best) else "unresolved"
        return {"interval": [len(self.best), upper], "identity": identity, "competition": competition,
                "pose_cell": self.best_pose, "mapping": list(map(list, self.best)),
                "status": "candidate_match" if self.best else "undetermined", "confirmed_match": False,
                "frontier": outer, "rotation_frontier_count": len(outer), "product_frontier_count": total,
                "unprobed_product_leaves": unchecked, "counts": self.counts.copy(),
                "local_verified_exclusions": self.local_exclusions, "queue_observations": self.bound_order.copy(),
                "midpoints": self.midpoints.copy(), "logical_stop": self.next()[1]}


def replay_n5(trial, artifact):
    if type(artifact) is not dict or set(artifact) != {"evidence", "summary"}:
        raise ValueError("Unexpected N5 artifact fields")
    summary = replay_n5_evidence(trial, artifact["evidence"]).summary()
    if canonical_hash(summary) != canonical_hash(artifact["summary"]):
        raise ValueError("N5 summary differs from replay")
    return summary


def replay_n5_evidence(trial, evidence):
    if (type(evidence) is not dict or set(evidence) != {"contract", "events"}
            or canonical_hash(evidence["contract"]) != canonical_hash(trial.contract())
            or type(evidence["events"]) is not list):
        raise ValueError("N5 evidence contract changed")
    state = ReplayN5(trial)
    for event in evidence["events"]:
        state.step(event)
    return state
