"""Reconstruct nested coverage and all bounds from a proposal-only event log.

This module does not import NumPy, SciPy or the numerical proposer. Queue
state is reconstructed, not loaded from an untrusted checkpoint.
"""
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, product

from dualstar.evaluation.f16_search_replay import _axis_exclusions, _pose_graph, checked_exclusions
from dualstar.f16_search_contract import vector_record
from dualstar.utils import canonical_hash


@lru_cache(maxsize=256)
def matching(graph):
    """Exhaustive integer oracle for at most two tracks on each side."""
    for a, b in combinations(sorted(graph), 2):
        if a[0] != b[0] and a[1] != b[1]:
            return a, b
    return (min(graph),) if graph else ()


@dataclass(frozen=True)
class Sphere:
    rays: tuple[str, str, str]
    deleted: frozenset = frozenset()
    checked: bool = False


@dataclass
class Rotation:
    box: tuple
    sphere: dict[str, Sphere]
    split_sphere: bool = False


class Replay:
    def __init__(self, trial):
        self.trial = trial
        self.case = trial.case
        a, b = self.case.shape
        self.full_graph = frozenset(product(range(a), range(b)))
        self.axis = frozenset(_axis_exclusions(self.case, self.full_graph)) if trial.axis_control else frozenset()
        octants = {f"T{i}": Sphere(tuple(x + s for x, s in zip("xyz", signs, strict=True)))
                   for i, signs in enumerate(product("-+", repeat=3))}
        self.active = {"R": Rotation(((Fraction(-1), Fraction(1)),)*3, octants)}
        self.midpoints = {}
        self.graphs = {}
        self.best = ()
        self.best_pose = None
        self.counts = dict(probe=0, rotate=0, sphere=0)
        self.local_exclusions = 0
        self.bound_order = dict(outer_nontrivial=0, inner_nontrivial=0, outer_displaced_tie=0, inner_displaced_tie=0)

    def _full(self):
        return len(self.best) == self.case.shape[0] == self.case.shape[1]

    def _objective(self, graph):
        return len(matching(graph))

    def _forbidden(self, graph):
        return [len(matching(graph - {edge})) for edge in self.best]

    def _priority(self, leaf):
        graph = self.full_graph - leaf.deleted
        return max(self._forbidden(graph)) if self._full() else self._objective(graph)

    def next(self):
        """Best eligible rotation box; its complete inner cover defines its upper."""
        if "R" in self.active:
            pending = [t for t, leaf in self.active["R"].sphere.items() if not leaf.checked]
            if pending:
                if self.counts["probe"] == self.trial.probes:
                    return None, "probe_budget"
                return ["probe", "R", max(pending)], None

        limit = len(self.best) - int(self._full())
        choices, relevant, probe_blocked = [], False, False
        for r, rotation in self.active.items():
            scores = {t: self._priority(leaf) for t, leaf in rotation.sphere.items()}
            eligible = [t for t, upper in scores.items() if upper > limit]
            if not eligible:
                continue
            relevant = True
            depth = len(r) - 1
            action = None
            # The widest three box sides still give radius > pi/2 through
            # depth 5, so a new local separator can first help at depth 6.
            if depth >= 6:
                order = lambda t: (-scores[t], len(t), t)
                pending = [t for t in eligible if not rotation.sphere[t].checked]
                if pending:
                    if self.counts["probe"] == self.trial.probes:
                        probe_blocked = True
                        continue
                    action = ["probe", r, min(pending, key=order)]
                elif not rotation.split_sphere and self.counts["sphere"] < self.trial.sphere_splits:
                    action = ["sphere", r, min(eligible, key=order)]
            if action is None and depth < self.trial.rotation_depth and self.counts["rotate"] < self.trial.rotations:
                action = ["rotate", r, None]
            if action is not None:
                choices.append(((-max(scores.values()), -depth, r), action))
        if choices:
            return min(choices)[1], None
        if not relevant:
            return None, "bounds_closed"
        return None, "probe_budget" if probe_blocked else "rotation_or_depth_budget"

    def selection(self, action):
        """Serialize the queue view that selected ``action``."""
        _, r, t = action
        inner = {k: self._priority(leaf) for k, leaf in sorted(self.active[r].sphere.items())}
        return {"metric": "competition" if self._full() else "cardinality",
                "active_rotation_upper": {rid: max(self._priority(leaf) for leaf in rotation.sphere.values())
                                          for rid, rotation in sorted(self.active.items())},
                "selected_rotation": r, "selected_inner_upper": inner,
                "selected_translation": t, "selected_upper": inner[t] if t is not None else max(inner.values())}

    def node(self, r, t):
        rotation = self.active[r]
        return {"rotation_lower": vector_record(lo for lo, _ in rotation.box),
                "rotation_upper": vector_record(hi for _, hi in rotation.box),
                "translation_vertices": rotation.sphere[t].rays}

    def _bisect_rotation(self, r):
        parent = self.active.pop(r)
        lengths = [hi-lo for lo, hi in parent.box]
        axis = lengths.index(max(lengths))
        lo, hi = parent.box[axis]
        middle = (lo+hi)/2
        for i, part in enumerate(((lo, middle), (middle, hi))):
            copied = {t: Sphere(s.rays, s.deleted) for t, s in parent.sphere.items()}
            self.active[r+str(i)] = Rotation(parent.box[:axis]+(part,)+parent.box[axis+1:], copied)

    def _bisect_sphere(self, r, t):
        rotation = self.active[r]
        parent = rotation.sphere.pop(t)
        a, b, c = parent.rays

        def mid(v, w):
            edge = sorted((v, w))
            key = "m_" + canonical_hash(edge)
            if self.midpoints.setdefault(key, edge) != edge:
                raise ValueError("Conflicting spherical midpoint")
            return key

        x, y, z = mid(a, b), mid(b, c), mid(c, a)
        for i, rays in enumerate(((a, x, z), (x, b, y), (z, y, c), (x, y, z))):
            rotation.sphere[f"{t}/{i}"] = Sphere(rays, parent.deleted)
        rotation.split_sphere = True

    def _note_order(self, action):
        op, r, t = action
        if r == "R":
            return
        alive = {rid: max(self._priority(s) for s in rotation.sphere.values())
                 for rid, rotation in self.active.items()}
        chosen = alive[r]
        if chosen > min(alive.values()):
            self.bound_order["outer_nontrivial"] += 1
        natural = min(alive, key=lambda rid: (-len(rid), rid))
        if chosen > alive[natural]:
            self.bound_order["outer_displaced_tie"] += 1
        if t is not None:
            pool = self.active[r].sphere
            options = [key for key, cell in pool.items() if not cell.checked or op == "sphere"]
            if len(options) > 1:
                chosen = self._priority(pool[t])
                if chosen > min(self._priority(pool[key]) for key in options):
                    self.bound_order["inner_nontrivial"] += 1
                natural = min(options, key=lambda key: (len(key), key))
                if chosen > self._priority(pool[natural]):
                    self.bound_order["inner_displaced_tie"] += 1

    def step(self, event):
        action, _ = self.next()
        if action is None or type(event) is not dict or event.get("action") != action:
            raise ValueError("F16 event disagrees with reconstructed queue/budget")
        op, r, t = action
        expected_fields = {"action", "selection", "bound", "pose"} if op == "probe" else {"action", "selection"}
        if set(event) != expected_fields or canonical_hash(event["selection"]) != canonical_hash(self.selection(action)):
            raise ValueError("Nested F16 event queue view changed")
        self._note_order(action)
        if op == "rotate":
            self._bisect_rotation(r)
        elif op == "sphere":
            self._bisect_sphere(r, t)
        else:
            key = f"{r}:{t}"
            if any(type(event[k]) is not dict or event[k].get("cell_id") != key for k in ("bound", "pose")):
                raise ValueError("F16 evidence bound to the wrong rotation/sphere cell")
            node = self.node(r, t)
            proofs = checked_exclusions(self.case, node, self.midpoints, event["bound"])
            witnessed = frozenset(_pose_graph(self.case, node, self.midpoints, event["pose"]))
            leaf = self.active[r].sphere[t]
            deletions = self.axis | {tuple(row["key"][1:]) for row in proofs}
            if witnessed & (leaf.deleted | deletions):
                raise ValueError("F16 own-cell exclusion contradicts a witnessed edge")
            self.active[r].sphere[t] = Sphere(leaf.rays, leaf.deleted | deletions, True)
            self.local_exclusions += len(proofs)
            self.graphs[key] = witnessed
            candidate = matching(witnessed)
            if (-len(candidate), candidate) < (-len(self.best), self.best):
                self.best_pose, self.best = key, candidate
        self.counts[op] += 1

    def summary(self):
        outer, upper, unchecked, total = {}, 0, 0, 0
        forbidden = [0]*len(self.best) if self._full() else None
        for r, rotation in sorted(self.active.items()):
            leaves = {}
            for t, leaf in sorted(rotation.sphere.items()):
                graph = self.full_graph-leaf.deleted
                by_edge = self._forbidden(graph) if forbidden is not None else None
                if by_edge is not None:
                    forbidden = list(map(max, zip(forbidden, by_edge, strict=True)))
                leaves[t] = {"upper": self._objective(graph), "forbidden_upper": by_edge,
                             "checked": leaf.checked, "deleted_edges": sorted(map(list, leaf.deleted)),
                             "vertices": list(leaf.rays)}
                unchecked += not leaf.checked
                total += 1
            inner = max(value["upper"] for value in leaves.values())
            upper = max(upper, inner)
            outer[r] = {"rotation_lower": vector_record(lo for lo, _ in rotation.box),
                        "rotation_upper": vector_record(hi for _, hi in rotation.box),
                        "upper": inner, "sphere_frontier": leaves}
        if upper < len(self.best):
            raise ValueError("Global F16 upper contradicts a replayed witness")
        identity, competition = "not_applicable", None
        if forbidden is not None:
            alternate = None
            for pose, graph in self.graphs.items():
                for index, edge in enumerate(self.best):
                    other = matching(graph - {edge})
                    if len(other) > forbidden[index]:
                        raise ValueError("F16 competition upper contradicts a replayed witness")
                    if len(other) == len(self.best) and alternate is None:
                        alternate = {"pose_cell": pose, "mapping": list(map(list, other))}
            competition = {"upper": max(forbidden), "forbidden_edge_upper": forbidden, "alternative": alternate}
            identity = "ambiguous" if alternate else "excluded" if max(forbidden) < len(self.best) else "unresolved"
        return {"interval": [len(self.best), upper], "identity": identity, "competition": competition,
                "pose_cell": self.best_pose, "mapping": list(map(list, self.best)),
                "status": "candidate_match" if self.best else "undetermined", "confirmed_match": False,
                "frontier": outer, "rotation_frontier_count": len(outer), "product_frontier_count": total,
                "unprobed_product_leaves": unchecked, "counts": self.counts.copy(),
                "local_verified_exclusions": self.local_exclusions, "queue_observations": self.bound_order.copy(),
                "axis_control_excluded_edges": sorted(map(list, self.axis)), "midpoints": self.midpoints.copy(),
                "logical_stop": self.next()[1]}


def replay_evidence(trial, evidence):
    if (type(evidence) is not dict or set(evidence) != {"contract", "events"}
            or canonical_hash(evidence["contract"]) != canonical_hash(trial.contract())
            or type(evidence["events"]) is not list):
        raise ValueError("Nested F16 evidence contract changed")
    state = Replay(trial)
    for event in evidence["events"]:
        state.step(event)
    return state


def replay_bound_artifact(trial, artifact):
    if type(artifact) is not dict or set(artifact) != {"evidence", "summary"}:
        raise ValueError("Unexpected F16 artifact fields")
    summary = replay_evidence(trial, artifact["evidence"]).summary()
    if canonical_hash(summary) != canonical_hash(artifact["summary"]):
        raise ValueError("Published F16 summary differs from replay")
    return summary
