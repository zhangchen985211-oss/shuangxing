"""Exact structural verification and zero-cost witnesses for TCA cells.

This evaluator imports no solver/search code. Binary64 public bearings and
closed chart endpoints become dyadic integers for exact residual-sign checks.
"""

from __future__ import annotations

from fractions import Fraction
from itertools import product
import hashlib
import json
import math
from pathlib import Path

from dualstar.evaluation.assignment_verifier import assignment_dp
from dualstar.evaluation.exact_bound_replay import _binary_fraction, _cell_fractions, _read_raw_scene


def canonical_hash(value) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                         separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def strict_json_bytes(raw: bytes):
    def reject_constant(value):
        raise ValueError(f"Non-finite JSON constant: {value}")
    def finite_float(value):
        result = float(value)
        if not math.isfinite(result):
            raise ValueError(f"Non-finite JSON number: {value}")
        return result
    return json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object,
                      parse_constant=reject_constant, parse_float=finite_float)


def read_json(path: Path):
    return strict_json_bytes(Path(path).read_bytes())


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    for number, line in enumerate(Path(path).read_bytes().decode("utf-8").splitlines(), 1):
        if not line.strip():
            raise ValueError(f"Blank JSONL line {number}")
        value = strict_json_bytes(line.encode("utf-8"))
        if not isinstance(value, dict):
            raise ValueError(f"Expected a JSON object on line {number}")
        rows.append(value)
    return rows


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fraction_vector(values, *, label: str) -> tuple[Fraction, ...]:
    if not isinstance(values, list) or len(values) != 5:
        raise ValueError(f"{label} must be a five-vector")
    return tuple(_binary_fraction(value, label) for value in values)


def _node_fractions(node):
    lower = _fraction_vector(node.get("lower"), label="cell lower")
    upper = _fraction_vector(node.get("upper"), label="cell upper")
    if any(a > b or a < -1 or b > 1 for a, b in zip(lower, upper)):
        raise ValueError("Cell endpoints must be ordered inside [-1,1]")
    return lower, upper


def _permutation(value, n, label):
    if (not isinstance(value, list) or len(value) != n
            or any(type(item) is not int for item in value)
            or sorted(value) != list(range(n))):
        raise ValueError(f"{label} must be a complete column permutation")
    return tuple(value)


def verify_coverage_tree(nodes: dict, *, expected_version: int,
                         incumbent_mapping: tuple[int, ...] | None,
                         expected_n: int) -> dict:
    """Reconstruct all 24 root splits using exact binary64 endpoint rationals."""
    if not isinstance(nodes, dict) or not nodes:
        raise ValueError("Coverage node map must be nonempty")
    if type(expected_version) is not int or expected_version < 0:
        raise ValueError("Invalid incumbent version")
    if (incumbent_mapping is not None
            and (len(incumbent_mapping) != expected_n
                 or any(type(item) is not int for item in incumbent_mapping)
                 or sorted(incumbent_mapping) != list(range(expected_n)))):
        raise ValueError("Invalid tree incumbent mapping")

    expected_root_ids = {
        f"r{rotation}_t{axis}_{sign:+d}"
        for rotation in range(4) for axis in range(3) for sign in (-1, 1)
    }
    root_ids = set()
    referenced = set()
    frontier = []
    for cell_id, node in nodes.items():
        if not isinstance(cell_id, str) or not isinstance(node, dict) or node.get("cell_id") != cell_id:
            raise ValueError("Cell key differs from stored cell_id")
        if (type(node.get("rotation_chart")) is not int or node["rotation_chart"] not in range(4)
                or type(node.get("translation_axis")) is not int or node["translation_axis"] not in range(3)
                or type(node.get("translation_sign")) is not int or node["translation_sign"] not in (-1, 1)
                or type(node.get("depth")) is not int or node["depth"] < 0
                or type(node.get("incumbent_version")) is not int
                or node["incumbent_version"] != expected_version):
            raise ValueError("Invalid chart/depth or stale incumbent version in cell")
        lower, upper = _node_fractions(node)
        parent_id = node.get("parent_id")
        if parent_id is None:
            root_ids.add(cell_id)
            if node["depth"] != 0:
                raise ValueError("Root depth must be zero")
            chart = node["rotation_chart"], node["translation_axis"], node["translation_sign"]
            expected_chart = next(((r, a, s) for r in range(4) for a in range(3)
                                   for s in (-1, 1) if f"r{r}_t{a}_{s:+d}" == cell_id), None)
            if chart != expected_chart or lower != (-Fraction(1),)*5 or upper != (Fraction(1),)*5:
                raise ValueError("Root chart or exact endpoints differ from the fixed domain")

        status = node.get("status")
        bound_status = node.get("bound_status")
        if status not in {"active", "unresolved", "split"}:
            raise ValueError("Tree marks a cell proven, pruned or with an unknown status")
        if node.get("precision_mode") != "prototype_float64" or node.get("interval_certified") is not False:
            raise ValueError("Historical numeric cell overstates its precision")
        if bound_status not in {"numerical_bound_only", "not_evaluated"}:
            raise ValueError("Invalid numeric lower-bound status")
        lower_all = node.get("lower_all_integer")
        if type(lower_all) is not int or lower_all < 0:
            raise ValueError("Invalid nonnegative numeric assignment value")
        if bound_status == "not_evaluated" and (status != "active" or lower_all != 0):
            raise ValueError("Unevaluated cells must remain active with the universal zero bound")
        if incumbent_mapping is None:
            if (node.get("competition_incumbent_version") is not None
                    or node.get("lower_comp_integer") is not None
                    or node.get("competing_mapping") is not None):
                raise ValueError("Incumbent-free tree contains a competition bound")
        elif bound_status == "numerical_bound_only":
            if (type(node.get("competition_incumbent_version")) is not int
                    or node["competition_incumbent_version"] != expected_version
                    or type(node.get("lower_comp_integer")) is not int
                    or node["lower_comp_integer"] < 0
                    or _permutation(node.get("competing_mapping"), expected_n, "Competing mapping")
                    == incumbent_mapping):
                raise ValueError("Evaluated cell has a stale or malformed competition assignment")
        elif (node.get("competition_incumbent_version") is not None
              or node.get("lower_comp_integer") is not None
              or node.get("competing_mapping") is not None):
            raise ValueError("Unevaluated cell must not contain a competition bound")

        children = node.get("children")
        if not isinstance(children, list):
            raise ValueError("Cell children must be a list")
        if status == "split":
            if len(children) != 2 or len(set(children)) != 2:
                raise ValueError("Split cell must reference exactly two distinct children")
            widths = tuple(b-a for a, b in zip(lower, upper))
            dimension = max(range(5), key=lambda index: widths[index])
            midpoint = lower[dimension] + widths[dimension] / 2
            if midpoint <= lower[dimension] or midpoint >= upper[dimension]:
                raise ValueError("Cell is not bisectable but was marked split")
            for side, child_id in enumerate(children):
                if child_id not in nodes or child_id in referenced:
                    raise ValueError("Split references a missing or multiply used child")
                referenced.add(child_id)
                child = nodes[child_id]
                child_lower, child_upper = _node_fractions(child)
                expected_lower, expected_upper = list(lower), list(upper)
                if side == 0:
                    expected_upper[dimension] = midpoint
                else:
                    expected_lower[dimension] = midpoint
                if (child.get("parent_id") != cell_id or child.get("depth") != node["depth"]+1
                        or child_id != f"{cell_id}d{dimension}{side}"
                        or (child["rotation_chart"], child["translation_axis"], child["translation_sign"])
                        != (node["rotation_chart"], node["translation_axis"], node["translation_sign"])
                        or child_lower != tuple(expected_lower) or child_upper != tuple(expected_upper)):
                    raise ValueError("Children do not exactly tile their parent split")
        elif children:
            raise ValueError("Leaf cell cannot retain children")
        else:
            frontier.append(cell_id)

    if root_ids != expected_root_ids:
        raise ValueError("Tree must contain exactly the registered 24 roots")
    if referenced & root_ids or set(nodes)-root_ids != referenced:
        raise ValueError("Tree contains an orphan or referenced root")
    visited, stack = set(), sorted(root_ids, reverse=True)
    while stack:
        cell_id = stack.pop()
        if cell_id in visited:
            raise ValueError("Coverage graph contains a cycle or multiply visited node")
        visited.add(cell_id)
        node = nodes[cell_id]
        if node["status"] == "split":
            stack.extend(reversed(node["children"]))
    if visited != set(nodes) or not frontier:
        raise ValueError("Tree is disconnected or has no covering leaves")
    frontier.sort()
    return {
        "coverage_tree_verified": True,
        "coverage_frontier_ids": frontier,
        "frontier_count": len(frontier),
        "active_count": sum(nodes[cell_id]["status"] == "active" for cell_id in frontier),
        "unresolved_count": sum(nodes[cell_id]["status"] == "unresolved" for cell_id in frontier),
        "split_count": sum(node["status"] == "split" for node in nodes.values()),
        "root_count": len(root_ids), "node_count": len(nodes),
        "pruned_count": 0, "proven_count": 0,
        "interval_certified": False, "precision_mode": "prototype_float64",
    }


def verify_coverage_metadata(metadata: dict, tree: dict) -> None:
    keys = ("coverage_tree_verified", "coverage_frontier_ids", "frontier_count", "active_count",
            "unresolved_count", "split_count", "root_count", "node_count", "pruned_count",
            "proven_count", "interval_certified", "precision_mode")
    if any(metadata.get(key) != tree[key] for key in keys):
        raise ValueError("Stored coverage summary differs from independently rebuilt tree")


def verify_route_checkpoint(run_dir: Path, *, expected_input_sha256: str,
                            expected_source_hash: str, expected_artifact_hashes: dict) -> dict:
    """Bind a frozen route and independently check current plus all old trees."""
    run_dir = Path(run_dir)
    required = {"checkpoint.json", "summary.json", "cells.jsonl", "candidates.json"}
    if not required <= set(expected_artifact_hashes):
        raise ValueError("Registration must bind all four route checkpoint/publication artifacts")
    for name, digest in expected_artifact_hashes.items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Registered artifact path must be relative to the scene directory")
        if sha256_file(run_dir / relative) != digest:
            raise ValueError(f"Frozen route artifact hash mismatch: {name}")
    checkpoint = read_json(run_dir / "checkpoint.json")
    summary = read_json(run_dir / "summary.json")
    state, semantic = checkpoint["state"], checkpoint["semantic"]
    if (canonical_hash(state) != checkpoint["state_hash"]
            or canonical_hash(semantic) != checkpoint["semantic_hash"]
            or canonical_hash(checkpoint["source_files"]) != expected_source_hash
            or semantic["source_hash"] != expected_source_hash
            or semantic["input_hash"] != expected_input_sha256
            or summary["input_hash"] != expected_input_sha256
            or summary["source_hash"] != expected_source_hash
            or summary["semantic_hash"] != checkpoint["semantic_hash"]):
        raise ValueError("Frozen checkpoint hash, source or input identity mismatch")
    if (semantic.get("pruning") is not False or summary.get("pruned_count") != 0
            or summary.get("proven_count") != 0 or summary.get("confirmed_match") is not False
            or summary.get("interval_certified") is not False):
        raise ValueError("Frozen numeric route overstates proof or confirmation")
    for name in ("cells.jsonl", "candidates.json", "summary.json"):
        if state["published_artifacts"].get(name) != sha256_file(run_dir / name):
            raise ValueError("Frozen publication differs from checkpoint digest")
    ledger = read_jsonl(run_dir / "cells.jsonl")
    by_id = {row["cell_id"]: row for row in ledger}
    candidates = read_json(run_dir / "candidates.json")
    if len(by_id) != len(ledger) or by_id != state["nodes"] or candidates != state["candidates"]:
        raise ValueError("Published node/candidate ledger differs from checkpoint state")
    n = state["n"]
    if type(n) is not int or not 5 <= n <= 8:
        raise ValueError("Frozen checkpoint has an invalid core track count")
    if (type(state["incumbent_version"]) is not int or state["incumbent_version"] < 1
            or state.get("incumbent") is None or state.get("pending_operation") is not None
            or summary["incumbent"] != state["incumbent"]
            or summary["incumbent_version"] != state["incumbent_version"]):
        raise ValueError("Frozen route must have a final incumbent and no pending operation")

    attempted = set()
    for attempt, candidate in enumerate(candidates):
        mapping = _permutation(candidate.get("mapping_columns"), n, "Candidate mapping")
        if (type(candidate.get("attempt_id")) is not int or candidate["attempt_id"] != attempt
                or mapping in attempted):
            raise ValueError("Candidate attempts are duplicated or not contiguous")
        attempted.add(mapping)

    def validate_incumbent(incumbent):
        if incumbent is None:
            return None
        attempt = incumbent.get("attempt_id")
        if type(attempt) is not int or not 0 <= attempt < len(candidates):
            raise ValueError("Incumbent references a missing candidate attempt")
        candidate = candidates[attempt]
        mapping = _permutation(incumbent.get("mapping_columns"), n, "Incumbent mapping")
        value = _binary_fraction(incumbent.get("upper_J"), "Incumbent numeric objective")
        if (value < 0 or candidate.get("status") != "feasible"
                or candidate["mapping_columns"] != list(mapping)
                or candidate.get("upper_J") != incumbent["upper_J"]
                or (candidate.get("fresh_input_replay") or {}).get("status") != "passed"):
            raise ValueError("Incumbent disagrees with its feasible saved candidate")
        return mapping

    incumbent = None
    version = 0
    expected_old_incumbents = []
    for event in state["events"]:
        attempt = event.get("attempt_id")
        if type(attempt) is not int or not 0 <= attempt < len(candidates):
            raise ValueError("Incumbent event references a missing attempt")
        candidate = candidates[attempt]
        changed = incumbent is None or incumbent["mapping_columns"] != candidate["mapping_columns"]
        if changed:
            expected_old_incumbents.append(incumbent)
            version += 1
        next_incumbent = {key: candidate[key] for key in ("attempt_id", "mapping_columns", "upper_J")}
        validate_incumbent(next_incumbent)
        if (event.get("kind") != "incumbent_update" or event.get("mapping_changed") is not changed
                or type(event.get("incumbent_version")) is not int
                or event.get("incumbent_version") != version
                or event.get("upper_J") != next_incumbent["upper_J"]
                or (incumbent is not None and next_incumbent["upper_J"] >= incumbent["upper_J"])):
            raise ValueError("Incumbent update chain is inconsistent or non-improving")
        incumbent = next_incumbent
    if version != state["incumbent_version"] or incumbent != state["incumbent"]:
        raise ValueError("Final incumbent differs from reconstructed event chain")

    archives = state["archives"]
    if not isinstance(archives, list) or len(archives) != version:
        raise ValueError("Incumbent version sequence has missing archived trees")
    archived_results = []
    for expected_version, (record, old_incumbent) in enumerate(zip(archives, expected_old_incumbents)):
        name = record["file"]
        path = Path(name)
        if (path.is_absolute() or ".." in path.parts or path.parts[0] != "epochs"
                or name not in expected_artifact_hashes
                or type(record.get("incumbent_version")) is not int
                or record["incumbent_version"] != expected_version
                or record["sha256"] != expected_artifact_hashes[name]):
            raise ValueError("Archive path/version or registered digest mismatch")
        archive = read_json(run_dir / path)
        if (type(archive.get("incumbent_version")) is not int
                or archive["incumbent_version"] != expected_version
                or archive["incumbent"] != old_incumbent):
            raise ValueError("Archived incumbent differs from the event chain")
        mapping = validate_incumbent(old_incumbent)
        tree = verify_coverage_tree(archive["nodes"], expected_version=expected_version,
                                    incumbent_mapping=mapping, expected_n=n)
        verify_coverage_metadata(archive["coverage"], tree)
        verify_coverage_metadata(record["coverage"], tree)
        archived_results.append({"incumbent_version": expected_version, "file": name,
                                 "sha256": record["sha256"], "tree": tree})

    current_mapping = validate_incumbent(incumbent)
    current = verify_coverage_tree(state["nodes"], expected_version=version,
                                   incumbent_mapping=current_mapping, expected_n=n)
    verify_coverage_metadata(summary, current)
    total_nodes = current["node_count"] + sum(row["tree"]["node_count"] for row in archived_results)
    if (summary["archived_epochs"] != archives or state["total_created_nodes"] != total_nodes
            or summary["total_created_nodes"] != total_nodes):
        raise ValueError("Current and archived total node count does not reconcile")
    selected_candidate = candidates[incumbent["attempt_id"]]
    if (summary["pose"] != selected_candidate["pose"]
            or summary["predicted_mapping"] != selected_candidate["mapping_ids"]):
        raise ValueError("Published final pose/IDs differ from the incumbent")
    return {"checkpoint": checkpoint, "summary": summary, "current_tree": current,
            "archived_trees": archived_results, "all_epoch_tree_count": len(archived_results)+1,
            "all_epoch_node_count": total_nodes, "incumbent_mapping": current_mapping,
            "incumbent_candidate": selected_candidate}


def _dyadic_exponent(value: Fraction) -> int:
    denominator = value.denominator
    if denominator & (denominator-1):
        raise ValueError("Exact sign replay expected a dyadic rational")
    return denominator.bit_length()-1


def _scaled_integer(value: Fraction, bits: int) -> int:
    exponent = _dyadic_exponent(value)
    if exponent > bits:
        raise ValueError("Selected integer scale is too small for a dyadic value")
    return value.numerator << (bits-exponent)


def _cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def _dot(a, b):
    return sum((x*y for x, y in zip(a, b)), 0)


def _rotation_tilde_integer(q):
    w, *v = q
    vv = _dot(v, v)
    skew = ((0, -v[2], v[1]), (v[2], 0, -v[0]), (-v[1], v[0], 0))
    return tuple(tuple((w*w-vv)*(i == j)+2*v[i]*v[j]+2*w*skew[i][j]
                       for j in range(3)) for i in range(3))


class DyadicPublicScene:
    """Validated raw public bearing components on common positive dyadic scale."""

    def __init__(self, path: Path, *, expected_input_sha256: str, sqrt_bits: int = 192):
        self.path = Path(path)
        self.scene = _read_raw_scene(self.path, sqrt_bits=sqrt_bits)
        if self.scene["input_sha256"] != expected_input_sha256:
            raise ValueError("Public input hash differs from the frozen route input")
        raw_bytes = self.path.read_bytes()
        if hashlib.sha256(raw_bytes).hexdigest() != self.scene["input_sha256"]:
            raise ValueError("Public input changed during exact coverage setup")
        rows = [strict_json_bytes(line.encode("utf-8"))
                for line in raw_bytes.decode("utf-8").splitlines()]
        raw = {}
        max_bits = 0
        for row in rows:
            vector = tuple(_binary_fraction(value, "bearing") for value in row["bearing"])
            max_bits = max(max_bits, *(_dyadic_exponent(value) for value in vector))
            raw[(row["epoch"], row["camera"], row["tracklet"])] = vector
        self.input_bits = max_bits
        self.raw = {
            (epoch, camera, tracklet): tuple(_scaled_integer(value, max_bits) for value in vector)
            for (epoch, camera, tracklet), vector in raw.items()
        }

    def _chart_integer_vectors(self, cell, point, q_bits, t_bits):
        q = [0]*4
        q[cell["rotation_chart"]] = 1 << q_bits
        for component, value in zip((index for index in range(4) if index != cell["rotation_chart"]), point[:3]):
            q[component] = _scaled_integer(value, q_bits)
        t = [0]*3
        t[cell["translation_axis"]] = cell["translation_sign"] << t_bits
        for component, value in zip((index for index in range(3) if index != cell["translation_axis"]), point[3:]):
            t[component] = _scaled_integer(value, t_bits)
        return q, t

    def zero_competition_witness(self, cell: dict, incumbent_mapping: tuple[int, ...]) -> dict:
        """Prove local L_comp=0 from exact raw-polynomial corner signs.

        Every accepted edge has a raw residual polynomial with opposite signs
        (or an exact zero) at two box vertices in every epoch. Continuity gives
        a zero residual somewhere in the cell, so both frozen B1 and its B0
        Lipschitz envelope have residual lower bound zero for that edge.
        """
        if (len(incumbent_mapping) != self.scene["n"]
                or any(type(item) is not int for item in incumbent_mapping)
                or sorted(incumbent_mapping) != list(range(self.scene["n"]))):
            raise ValueError("Incumbent mapping must be a complete permutation")
        # Use the same strict chart validation as the independent rational fallback.
        _cell_fractions(cell)
        lower, upper = _node_fractions(cell)
        q_bits = max(_dyadic_exponent(value) for value in (*lower[:3], *upper[:3]))
        t_bits = max(_dyadic_exponent(value) for value in (*lower[3:], *upper[3:]))
        n, k = self.scene["n"], self.scene["k"]
        extrema = [[[None, None, None, None] for _ in range(n)] for _ in range(k*n)]
        corners = 0
        for choices in product((0, 1), repeat=5):
            point = tuple(upper[i] if choices[i] else lower[i] for i in range(5))
            q, t = self._chart_integer_vectors(cell, point, q_bits, t_bits)
            rotation_tilde = _rotation_tilde_integer(q)
            for epoch in range(k):
                for row in range(n):
                    a = self.raw[(epoch, "A", self.scene["ids_a"][row])]
                    rotated = tuple(_dot(rotation_tilde[i], a) for i in range(3))
                    epipolar_a = _cross(t, rotated)
                    edge_extrema = extrema[epoch*n+row]
                    for column in range(n):
                        b = self.raw[(epoch, "B", self.scene["ids_b"][column])]
                        value = _dot(b, epipolar_a)
                        current = edge_extrema[column]
                        if current[0] is None or value < current[0]:
                            current[0] = value
                            current[2] = corners
                        if current[1] is None or value > current[1]:
                            current[1] = value
                            current[3] = corners
            corners += 1

        zero_edges = [[True for _ in range(n)] for _ in range(n)]
        for epoch in range(k):
            for row in range(n):
                for column in range(n):
                    minimum, maximum, _, _ = extrema[epoch*n+row][column]
                    if not (minimum <= 0 <= maximum):
                        zero_edges[row][column] = False
        costs = [[0 if zero_edges[i][j] else None for j in range(n)] for i in range(n)]
        competition = assignment_dp(costs, exclude_mapping=incumbent_mapping)
        ordinary = assignment_dp(costs)
        witnesses = []
        if competition["feasible"]:
            for epoch in range(k):
                for row, column in enumerate(competition["mapping"]):
                    minimum, maximum, min_corner, max_corner = extrema[epoch*n+row][column]
                    witnesses.append({"epoch": epoch, "row": row, "column": column,
                                      "raw_P_min_integer": str(minimum), "raw_P_max_integer": str(maximum),
                                      "min_corner_index": min_corner, "max_corner_index": max_corner})
        if hashlib.sha256(self.path.read_bytes()).hexdigest() != self.scene["input_sha256"]:
            raise ValueError("Public input changed during exact corner-sign replay")
        return {
            "cell_id": cell["cell_id"], "corner_count": corners,
            "zero_edge_count": sum(sum(row) for row in zero_edges),
            "zero_edge_mask": zero_edges,
            "ordinary_zero_graph_assignment": ordinary,
            "competition_zero_graph_assignment": competition,
            "local_competition_exact_zero": bool(competition["feasible"]
                                                  and competition["integer_cost"] == 0),
            "mapping_role": "zero_cost_witness_only",
            "canonical_mapping_verified": False,
            "zero_cost_witnesses": witnesses,
            "raw_P_binary_exponent": -(2*self.input_bits+2*q_bits+t_bits),
            "corner_index_encoding": "lexicographic (lower=0,upper=1) choices in five dimensions",
            "every_accepted_edge_has_both_corner_signs_in_every_epoch": True,
            "b0_zero_reason": "A continuous zero residual point in this chart cell and the same validated eta Lipschitz envelope force the center B0 residual lower bound to zero.",
            "b1_zero_reason": "Exact opposite/non-strict raw P corner signs place zero in the Bernstein convex hull for each epoch.",
            "normalization_signs_positive": True,
            "interval_certified": False,
        }


def replay_leaf_bound(scene: DyadicPublicScene, public_path: Path, cell: dict,
                      incumbent_mapping: tuple[int, ...], *, scale_bits: int,
                      v_floor: float, sqrt_bits: int, expected_input_sha256: str) -> dict:
    """Return one exact local bound, with a sign witness or full B0/B1 replay."""
    from dualstar.evaluation.exact_bound_replay import replay_cell_lower_bound

    if type(scale_bits) is not int or not 0 <= scale_bits <= 64:
        raise ValueError("scale_bits must be an integer in [0,64]")
    if type(sqrt_bits) is not int or sqrt_bits < 64:
        raise ValueError("sqrt_bits must be an integer of at least 64")
    if _binary_fraction(v_floor, "v_floor") <= 0:
        raise ValueError("v_floor must be positive")
    if (scene.scene["input_sha256"] != expected_input_sha256
            or Path(public_path).resolve() != scene.path.resolve()):
        raise ValueError("Leaf public input differs from the validated scene")
    witness = scene.zero_competition_witness(cell, incumbent_mapping)
    if witness["local_competition_exact_zero"]:
        method = "exact_corner_zero_witness"
        ordinary, competition = 0, 0
        evidence = {"zero_corner_witness": witness}
    else:
        method = "full_rational_bernstein_replay"
        exact = replay_cell_lower_bound(
            public_path, cell, incumbent=incumbent_mapping,
            scale_bits=scale_bits, v_floor=v_floor, sqrt_bits=sqrt_bits,
            expected_input_sha256=expected_input_sha256)
        if not exact["ordinary"]["feasible"] or not exact["competition"]["feasible"]:
            raise ValueError("Complete finite lower-bound matrix has no assignment")
        ordinary = exact["ordinary"]["integer_cost"]
        competition = exact["competition"]["integer_cost"]
        evidence = {"zero_corner_witness": witness, "exact": exact}
    if (type(ordinary) is not int or type(competition) is not int
            or not 0 <= ordinary <= competition):
        raise ValueError("Invalid exact ordinary/competition lower bound")
    return {
        "cell_id": cell["cell_id"],
        "cell_geometry_sha256": canonical_hash({key: cell[key] for key in (
            "rotation_chart", "translation_axis", "translation_sign", "lower", "upper")}),
        "incumbent_version": cell["incumbent_version"],
        "incumbent_mapping_columns": list(incumbent_mapping),
        "scale_bits": scale_bits, "sqrt_bits": sqrt_bits,
        "method": method,
        "ordinary_lower_integer": ordinary, "competition_lower_integer": competition,
        "route_numeric_competition_lower_integer": cell.get("lower_comp_integer"),
        "safe_minus_route_numeric_competition_integer": (
            None if cell.get("lower_comp_integer") is None
            else competition-cell["lower_comp_integer"]),
        **evidence,
        "interval_certified": False, "coverage_closed": False,
        "confirmed_match": False, "pruning": False,
    }


