"""Independent scoring in v3 solver numbering.

No solver, geometry, historical result, or original-row truth is imported here.
``score_mapping`` is standard-library only.  File scoring imports NumPy locally
and reads only the ``true_rows_solver`` array from each private NPZ.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import io
import json
import math
from numbers import Integral
import os
from pathlib import Path
import re
import tempfile
from typing import Any
from zipfile import BadZipFile


STATES = frozenset({"confirmed_match", "candidate_match", "unmatched", "undetermined"})
CONFIRMATION_POLICIES = frozenset({
    "candidate_only", "empirical", "interval_certified", "prototype_float64",
    "numerical_bound_only", "not_applicable",
})
CONFIRMING_POLICIES = frozenset({"empirical", "interval_certified"})
_TRUTH_FIELDS = frozenset({
    "split", "family_id", "true_mapping", "mapping_correct", "confirmed_error",
    "true_rows_solver", "true_rows_orig", "source_scene_id", "source_config_id",
    "protocol_scope", "usage_status",
})


class ScoringError(ValueError):
    """A prediction, task list, public observation, or solver-row truth is invalid."""


def _int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ScoringError(f"{label} must be an integer (not a boolean)")
    return int(value)


def _ids(values: list[int], label: str) -> list[int]:
    if not isinstance(values, (list, tuple)):
        raise ScoringError(f"{label} must be a list of integer IDs")
    result = [_int(value, label) for value in values]
    if any(value < 0 for value in result):
        raise ScoringError(f"{label} cannot contain negative IDs; -1 is only a B mapping sentinel")
    if len(result) != len(set(result)):
        raise ScoringError(f"{label} contains duplicate IDs")
    return sorted(result)


def _truth_rows(values: list[int], n_a: int, n_b: int) -> list[int]:
    if not isinstance(values, (list, tuple)) or len(values) != n_a:
        raise ScoringError("true_rows_solver must have one entry per canonical A row")
    rows = [_int(value, "true_rows_solver entry") for value in values]
    if any(value < -1 or value >= n_b for value in rows):
        raise ScoringError("true_rows_solver contains an out-of-range B row")
    matched = [value for value in rows if value != -1]
    if len(matched) != len(set(matched)):
        raise ScoringError("true_rows_solver is not one-to-one")
    return rows


def _prediction_header(prediction: dict[str, Any]) -> tuple[str, str, str, list[Any]]:
    if not isinstance(prediction, dict):
        raise ScoringError("Prediction must be an object")
    required = {"scene_id", "state", "predicted_mapping", "confirmation_policy"}
    if not required.issubset(prediction):
        raise ScoringError(f"Prediction is missing fields: {sorted(required - set(prediction))}")
    leaked = _TRUTH_FIELDS.intersection(prediction)
    if leaked:
        raise ScoringError(f"Raw prediction contains evaluator-only fields: {sorted(leaked)}")
    scene_id = prediction["scene_id"]
    if not isinstance(scene_id, str) or not scene_id or scene_id != scene_id.strip():
        raise ScoringError("scene_id must be a nonempty string")
    state = prediction["state"]
    if not isinstance(state, str) or state not in STATES:
        raise ScoringError(f"Unknown prediction state: {state!r}")
    policy = prediction["confirmation_policy"]
    if not isinstance(policy, str) or policy not in CONFIRMATION_POLICIES:
        raise ScoringError(f"Unknown confirmation_policy: {policy!r}")
    pairs = prediction["predicted_mapping"]
    if not isinstance(pairs, list):
        raise ScoringError("predicted_mapping must be a list of [A_ID, B_ID] integer pairs")
    return scene_id, state, policy, pairs


def score_mapping(
    prediction: dict[str, Any],
    tracklet_ids_a: list[int],
    tracklet_ids_b: list[int],
    true_rows_solver: list[int],
) -> dict[str, Any]:
    """Validate explicit IDs, then score whole scenes and positive match edges.

    Both ID lists are sorted numerically to canonical solver rows.  Truth B
    entries are *row indices*, whereas predicted B entries are explicit IDs.
    ``-1`` is permitted only on the predicted B side and in solver-row truth;
    it never indexes a list and does not count as a positive correspondence.

    A partial candidate is legal, but cannot be scene-exact.  Empty candidate
    and undetermined mappings never count as exact, including on H0 truth.
    A diagnostic ``unmatched`` asserts no positive correspondence; an empty
    unmatched mapping therefore correctly represents all-negative H0 truth.
    It is marked ineligible for the complete-sharing main protocol.

    ``confirmed_match`` requires a nonempty complete bijection and a confirming
    policy.  ``confirmed_error`` is one boolean per scene, not a wrong-edge
    count.  Precision or recall with a zero denominator is ``None``.
    """
    scene_id, state, policy, pairs = _prediction_header(prediction)
    ids_a = _ids(tracklet_ids_a, "tracklet_ids_a")
    ids_b = _ids(tracklet_ids_b, "tracklet_ids_b")
    truth = _truth_rows(true_rows_solver, len(ids_a), len(ids_b))
    a_to_row = {identifier: row for row, identifier in enumerate(ids_a)}
    b_to_row = {identifier: row for row, identifier in enumerate(ids_b)}
    predicted_rows: list[int | None] = [None] * len(ids_a)
    predicted_edges: set[tuple[int, int]] = set()
    seen_a: set[int] = set()
    seen_b: set[int] = set()
    normalized_pairs = []
    for pair in pairs:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ScoringError("Each predicted mapping entry must have exactly two integer IDs")
        a_id, b_id = _int(pair[0], "A ID"), _int(pair[1], "B ID")
        if a_id not in a_to_row:
            raise ScoringError(f"Unknown A ID {a_id}; -1 is not a valid A ID")
        if a_id in seen_a:
            raise ScoringError(f"Duplicate A ID {a_id} in predicted_mapping")
        if b_id != -1 and b_id not in b_to_row:
            raise ScoringError(f"Unknown B ID {b_id}; only -1 means no counterpart")
        if b_id != -1 and b_id in seen_b:
            raise ScoringError(f"Duplicate B ID {b_id} in predicted_mapping")
        seen_a.add(a_id)
        a_row = a_to_row[a_id]
        if b_id == -1:
            predicted_rows[a_row] = -1
        else:
            seen_b.add(b_id)
            b_row = b_to_row[b_id]
            predicted_rows[a_row] = b_row
            predicted_edges.add((a_row, b_row))
        normalized_pairs.append([a_id, b_id])

    mapping_complete = len(seen_a) == len(ids_a)
    confirmed = state == "confirmed_match"
    if confirmed:
        if not predicted_edges:
            raise ScoringError("confirmed_match requires a nonempty mapping of positive matches")
        if (not mapping_complete or len(ids_a) != len(ids_b)
                or len(predicted_edges) != len(ids_a) or len(seen_b) != len(ids_b)):
            raise ScoringError("confirmed_match requires a complete one-to-one A/B bijection")
        if policy not in CONFIRMING_POLICIES:
            raise ScoringError(f"confirmation_policy={policy!r} cannot produce confirmed_match")
    if state == "unmatched" and predicted_edges:
        raise ScoringError("Diagnostic unmatched state cannot contain positive matches")
    if state == "unmatched":
        # The diagnostic state asserts that the scene has no positive edge,
        # including when its compact representation is an empty pair list.
        predicted_rows = [-1] * len(ids_a)
        mapping_complete = True

    true_edges = {(row, b_row) for row, b_row in enumerate(truth) if b_row != -1}
    mapping_correct = mapping_complete and predicted_rows == truth
    if not pairs:
        mapping_correct = state == "unmatched" and not true_edges
    tp = len(predicted_edges & true_edges)
    fp = len(predicted_edges - true_edges)
    fn = len(true_edges - predicted_edges)
    return {
        "scene_id": scene_id, "state": state, "confirmation_policy": policy,
        "predicted_mapping": sorted(normalized_pairs),
        "canonical_tracklet_ids_a": ids_a, "canonical_tracklet_ids_b": ids_b,
        "predicted_rows_solver": predicted_rows, "true_rows_solver": truth,
        "true_mapping": [[a_id, -1 if truth[row] == -1 else ids_b[truth[row]]]
                         for row, a_id in enumerate(ids_a)],
        "mapping_complete": mapping_complete, "mapping_correct": bool(mapping_correct),
        "confirmed": confirmed, "confirmed_error": confirmed and not mapping_correct,
        "tp": tp, "fp": fp, "fn": fn,
        "n_true_edges": len(true_edges), "n_predicted_edges": len(predicted_edges),
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "main_protocol_eligible": state != "unmatched",
        "protocol_violations": ["UNMATCHED_DISABLED_IN_MAIN"] if state == "unmatched" else [],
    }


def _safe_id(value: Any) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ScoringError(f"Unsafe scene_id: {value!r}")
    return value


def _reject_constant(value: str) -> None:
    raise ScoringError(f"Non-finite JSON constant {value}")


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ScoringError(f"Duplicate JSON field {key!r}")
        result[key] = value
    return result


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ScoringError(f"{label} must be a finite number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ScoringError(f"{label} must be a finite number") from exc
    if not math.isfinite(result):
        raise ScoringError(f"{label} must be a finite number")
    return result


def _json_float(value: str) -> float:
    return _finite_number(float(value), "JSON float")


def _read_public_ids(path: Path) -> tuple[list[int], list[int], str]:
    data = path.read_bytes()
    cameras: dict[str, set[int]] = {"A": set(), "B": set()}
    observations: set[tuple[str, int, int]] = set()
    times: dict[tuple[str, int], list[tuple[int, float]]] = {}
    epochs: set[int] = set()
    required = {"epoch", "camera", "tracklet", "bearing", "sigma_rad", "frame_time_s"}
    try:
        lines = data.decode("utf-8").splitlines()
        for line_number, line in enumerate(lines, 1):
            if not line.strip():
                raise ScoringError(f"Blank public observation at {path}:{line_number}")
            row = json.loads(line, parse_constant=_reject_constant, parse_float=_json_float,
                             object_pairs_hook=_unique_json_object)
            if not isinstance(row, dict) or set(row) != required:
                raise ScoringError(f"Public observation has an invalid key set at {path}:{line_number}")
            camera = row["camera"]
            if not isinstance(camera, str) or camera not in cameras:
                raise ScoringError(f"Invalid public camera at {path}:{line_number}")
            identifier = _int(row["tracklet"], "public tracklet ID")
            epoch = _int(row["epoch"], "public epoch")
            if identifier < 0 or epoch < 0:
                raise ScoringError(f"Negative public tracklet ID or epoch at {path}:{line_number}")
            key = (camera, identifier, epoch)
            if key in observations:
                raise ScoringError(f"Duplicate public observation at {path}:{line_number}")
            observations.add(key)
            cameras[camera].add(identifier)
            epochs.add(epoch)
            bearing = row["bearing"]
            if not isinstance(bearing, list) or len(bearing) != 3:
                raise ScoringError(f"Public bearing must be a length-three vector at {path}:{line_number}")
            vector = [_finite_number(value, "public bearing") for value in bearing]
            norm = math.sqrt(sum(value * value for value in vector))
            if not math.isfinite(norm) or abs(norm - 1.0) > 1e-8:
                raise ScoringError(f"Public bearing is not unit length at {path}:{line_number}")
            if _finite_number(row["sigma_rad"], "public sigma_rad") <= 0:
                raise ScoringError(f"Public sigma_rad must be positive at {path}:{line_number}")
            time = _finite_number(row["frame_time_s"], "public frame_time_s")
            times.setdefault((camera, identifier), []).append((epoch, time))
        if not cameras["A"] or not cameras["B"]:
            raise ScoringError(f"Public scene must contain A and B tracklets: {path}")
        if sorted(epochs) != list(range(len(epochs))):
            raise ScoringError(f"Public epochs must be contiguous from zero: {path}")
        for observations_for_tracklet in times.values():
            ordered = sorted(observations_for_tracklet)
            if any(later[1] <= earlier[1] for earlier, later in zip(ordered, ordered[1:])):
                raise ScoringError(f"Public tracklet times must increase with epoch: {path}")
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise ScoringError(f"Invalid public JSONL at {path}: {exc}") from exc
    return sorted(cameras["A"]), sorted(cameras["B"]), hashlib.sha256(data).hexdigest()


def _load_truth(path: Path) -> tuple[list[int], str]:
    import numpy as np

    try:
        data = path.read_bytes()
        with np.load(io.BytesIO(data), allow_pickle=False) as truth:
            if "true_rows_solver" not in truth.files:
                raise ScoringError(f"Missing true_rows_solver in {path}")
            rows = truth["true_rows_solver"]
            if rows.ndim != 1 or rows.dtype.kind not in {"i", "u"}:
                raise ScoringError(f"true_rows_solver must be a 1D integer array in {path}")
            result = rows.tolist()
        return result, hashlib.sha256(data).hexdigest()
    except (OSError, ValueError, BadZipFile) as exc:
        if isinstance(exc, ScoringError):
            raise
        raise ScoringError(f"Cannot read solver-row truth {path}: {exc}") from exc


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def score_prediction_file(
    prediction_path: Path,
    public_root: Path,
    truth_root: Path,
    output_dir: Path,
    expected_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Score frozen JSONL independently, preserving the registered denominator.

    ``public_root`` and ``truth_root`` can be the solver_input/secret_truth
    directories themselves or their enclosing public/evaluator roots.
    If ``expected_ids`` is absent, every scene JSONL
    under public_root is registered (``_`` metadata files are excluded).
    Duplicate/unexpected scene IDs and invalid JSONL are file-level errors.
    Missing or schema-invalid scene predictions remain in S.  A malformed
    confirmed claim counts in both A and W rather than disappearing from risk.
    Missing predictions contribute zero positive edges and all truth edges to
    FN.  Schema-invalid predictions have unscorable edges; edge ratios are NA
    and ``edge_metrics_complete`` is false if any such scene exists.  In that
    case TP/FP/FN totals cover only scenes with scorable edges, as recorded by
    ``edge_counts_scope``; the registered scene denominator S stays complete.

    Return/write schema ``dualstar-score-v1``: ``prediction_sha256``,
    ``expected_ids``, ``summary`` (S/A/W, state/outcome counts, scene accuracy,
    edge counts and risk ratios), ``scene_scores`` (score_mapping fields plus
    scoring_status and content hashes), and ``output_paths``.  Output files
    are ``per_scene_scored.jsonl`` and ``summary.json`` in evaluator storage.
    Each scored record retains ``solver_prediction`` for provenance.  A
    supplied prediction ``input_hash`` must match the public input bytes.
    The raw prediction is hashed before any truth read and is never changed.
    """
    prediction_path = Path(prediction_path).resolve()
    public_root, truth_root = Path(public_root).resolve(), Path(truth_root).resolve()
    public_container = public_root
    if (public_root / "solver_input").is_dir():
        public_root = (public_root / "solver_input").resolve()
    if (truth_root / "secret_truth").is_dir():
        truth_root = (truth_root / "secret_truth").resolve()
    output_dir = Path(output_dir).resolve()
    output_paths = {"scene_scores": output_dir / "per_scene_scored.jsonl", "summary": output_dir / "summary.json"}
    if prediction_path in {path.resolve() for path in output_paths.values()}:
        raise ScoringError("Evaluator output would overwrite the frozen prediction")
    if (output_dir.is_relative_to(public_root) or output_dir.is_relative_to(public_container)
            or output_dir.is_relative_to(truth_root)):
        raise ScoringError("Evaluator output cannot be stored under dataset input or truth roots")

    # Freeze the exact byte snapshot first; subsequent scoring never reparses a
    # solver cache or writes fields back into these bytes.
    prediction_data = prediction_path.read_bytes()
    prediction_sha256 = hashlib.sha256(prediction_data).hexdigest()
    predictions: dict[str, dict[str, Any]] = {}
    try:
        for line_number, line in enumerate(prediction_data.decode("utf-8").splitlines(), 1):
            if not line.strip():
                raise ScoringError(f"Blank prediction JSONL line {line_number}")
            row = json.loads(line, parse_constant=_reject_constant, parse_float=_json_float,
                             object_pairs_hook=_unique_json_object)
            if not isinstance(row, dict) or "scene_id" not in row:
                raise ScoringError(f"Prediction record has no scene_id at line {line_number}")
            scene_id = _safe_id(row["scene_id"])
            if scene_id in predictions:
                raise ScoringError(f"Duplicate prediction for scene_id {scene_id!r}")
            predictions[scene_id] = row
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise ScoringError(f"Cannot parse frozen prediction JSONL: {exc}") from exc

    if expected_ids is None:
        if not public_root.is_dir():
            raise ScoringError(f"Public input root is not a directory: {public_root}")
        expected_ids = sorted(path.stem for path in public_root.glob("*.jsonl") if not path.name.startswith("_"))
    if not isinstance(expected_ids, list):
        raise ScoringError("expected_ids must be a list of scene IDs")
    expected = [_safe_id(value) for value in expected_ids]
    if len(expected) != len(set(expected)):
        raise ScoringError("expected_ids contains duplicate scenes")
    extras = set(predictions) - set(expected)
    if extras:
        raise ScoringError(f"Predictions outside the registered task: {sorted(extras)[:5]}")

    scene_scores: list[dict[str, Any]] = []
    for scene_id in expected:
        raw = predictions.get(scene_id)
        truth, truth_sha256 = _load_truth(truth_root / f"{scene_id}.npz")
        try:
            ids_a, ids_b, public_sha256 = _read_public_ids(public_root / f"{scene_id}.jsonl")
        except (OSError, ScoringError) as exc:
            confirmed = raw is not None and raw.get("state") == "confirmed_match"
            scene_scores.append({
                "scene_id": scene_id,
                "solver_prediction": raw,
                "state": (raw.get("state") if isinstance(raw.get("state"), str) else "invalid") if raw else "undetermined",
                "scoring_status": "input_invalid", "scoring_error": str(exc),
                "prediction_present": raw is not None, "mapping_correct": False,
                "confirmed": confirmed, "confirmed_error": confirmed,
                "main_protocol_eligible": False, "protocol_violations": ["INPUT_INVALID"],
                "tp": None, "fp": None, "fn": None, "edge_metrics_available": False,
                "input_sha256": None, "truth_sha256": truth_sha256,
            })
            continue
        # An invalid truth array is an evaluator failure, not a solver failure.
        # Abort instead of quietly changing the registered evaluation target.
        _truth_rows(truth, len(ids_a), len(ids_b))
        empty_prediction = {"scene_id": scene_id, "state": "undetermined",
                            "predicted_mapping": [], "confirmation_policy": "not_applicable"}
        if raw is None:
            scored = score_mapping(empty_prediction, ids_a, ids_b, truth)
            scored.update({"scoring_status": "missing_prediction", "edge_metrics_available": True})
        else:
            try:
                if "input_hash" in raw and raw["input_hash"] != public_sha256:
                    raise ScoringError("Prediction input_hash does not match the public input bytes")
                scored = score_mapping(raw, ids_a, ids_b, truth)
                scored.update({"scoring_status": "scored", "edge_metrics_available": True})
            except ScoringError as exc:
                scored = score_mapping(empty_prediction, ids_a, ids_b, truth)
                confirmed = raw.get("state") == "confirmed_match"
                scored.update({
                    "state": raw.get("state") if isinstance(raw.get("state"), str) else "invalid",
                    "confirmation_policy": raw.get("confirmation_policy") if isinstance(raw.get("confirmation_policy"), str) else None,
                    "scoring_status": "invalid_prediction", "scoring_error": str(exc),
                    "confirmed": confirmed, "confirmed_error": confirmed,
                    "main_protocol_eligible": False, "protocol_violations": ["PREDICTION_INVALID"],
                    "tp": None, "fp": None, "fn": None, "edge_metrics_available": False,
                })
        scored.update({"prediction_present": raw is not None,
                       "solver_prediction": raw,
                       "input_sha256": public_sha256, "truth_sha256": truth_sha256})
        scene_scores.append(scored)

    s = len(expected)
    a = sum(bool(row["confirmed"]) for row in scene_scores)
    w = sum(bool(row["confirmed_error"]) for row in scene_scores)
    correct = sum(bool(row["mapping_correct"]) for row in scene_scores)
    outcomes = Counter(row["state"] if row["scoring_status"] == "scored" else row["scoring_status"]
                       for row in scene_scores)
    statuses = Counter(row["scoring_status"] for row in scene_scores)
    edge_complete = all(row["edge_metrics_available"] for row in scene_scores)
    tp, fp, fn = (sum(row[key] for row in scene_scores if row["edge_metrics_available"])
                  for key in ("tp", "fp", "fn"))
    summary = {
        "S": s, "A": a, "W": w, "exact_correct": correct,
        "mapping_exact_accuracy": correct / s if s else None,
        "risk_confirmed_W_over_A": w / a if a else None,
        "error_frequency_W_over_S": w / s if s else None,
        "confirmed_coverage_A_over_S": a / s if s else None,
        "outcome_counts": dict(sorted(outcomes.items())),
        "state_counts": dict(sorted(Counter(str(row["state"]) for row in scene_scores).items())),
        "scoring_status_counts": dict(sorted(statuses.items())),
        "valid_inputs": s - statuses.get("input_invalid", 0),
        "missing_predictions": statuses.get("missing_prediction", 0),
        "invalid_predictions": statuses.get("invalid_prediction", 0),
        "main_protocol_violations": sum(not row["main_protocol_eligible"] for row in scene_scores),
        "tp": tp, "fp": fp, "fn": fn, "edge_metrics_complete": edge_complete,
        "edge_counts_scope": "all_registered_scenes" if edge_complete else "scorable_scenes_only",
        "edge_precision": tp / (tp + fp) if edge_complete and tp + fp else None,
        "edge_recall": tp / (tp + fn) if edge_complete and tp + fn else None,
        "edge_scored_scenes": sum(row["edge_metrics_available"] for row in scene_scores),
    }
    if sum(outcomes.values()) != s:
        raise AssertionError("Evaluation outcome counts do not conserve the task denominator")
    if hashlib.sha256(prediction_path.read_bytes()).hexdigest() != prediction_sha256:
        raise ScoringError("Frozen prediction changed while scoring; no score was published")
    metadata = {
        "schema_version": "dualstar-score-v1", "prediction_sha256": prediction_sha256,
        "prediction_path": str(prediction_path), "expected_ids": expected,
        "prediction_records": len(predictions), "summary": summary,
        "output_paths": {key: str(path) for key, path in output_paths.items()},
    }
    _atomic_text(output_paths["scene_scores"], "".join(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
                                                     for row in scene_scores))
    _atomic_text(output_paths["summary"], json.dumps(metadata, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n")
    return {**metadata, "scene_scores": scene_scores}
