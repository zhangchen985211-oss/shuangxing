from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from dualstar.evaluation.manifests import (
    HASH_TABLE_PATH,
    INDEX_PATH,
    PILOT_STRATA,
    PROTOCOL_PATH,
    SPLIT_PATH,
    ManifestError,
    build_manifests,
)
from dualstar.evaluation.metrics import ScoringError, score_mapping, score_prediction_file


def _write_csv(path: Path, fields, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _refresh_recorded_hashes(root: Path) -> None:
    protocol_path = root / PROTOCOL_PATH
    protocol = json.loads(protocol_path.read_text())
    protocol["provenance"]["input_sha256"] = {
        relative: hashlib.sha256((root / relative).read_bytes()).hexdigest()
        for relative in protocol["provenance"]["input_sha256"]
    }
    protocol_path.write_text(json.dumps(protocol), encoding="utf-8")


def _project(root: Path, *, dev_per_stratum: int = 4) -> Path:
    """Small independent design fixture; no observations or truth are required."""
    index, split_rows = [], []

    def scene(config, split, family="nominal"):
        number = len(index)
        source = f"{config}_s{number:04d}"
        index.append({"opaque_id": f"opaque{number:04d}", "source_scene_id": source,
                      "source_config_id": config, "n_lines": "24"})
        split_rows.append({"scene_id": source, "config_id": config, "parent_scene_id": source,
                           "split": split, "scene_family": family, "seed": f"fixture:{number}"})

    for config, _ in PILOT_STRATA:
        for _ in range(dev_per_stratum):
            scene(config, "dev")
    config = PILOT_STRATA[0][0]
    for _ in range(12):
        scene(config, "calibration")
    for _ in range(2):
        scene(config, "test_id")
    for split in ("dev", "calibration", "test_id"):
        scene("N6_K1_s2_B100_R800_d480_static", split, "correspondence_boundary")
    scene("N6_K2_s1_B100_R800_d480_static", "test_ood", "information_diversity")
    scene("N6_K2_s2_B100_R800_d480_static_dt5", "challenge", "timing_error")
    scene("N0_K2_s2_B100_R800_d480_static_pa6pb6", "challenge", "null_correspondence")
    scene("N6_K2_s2_B2.4_R800_d480_static", "pressure", "parallax_sweep")
    _write_csv(root / INDEX_PATH, tuple(index[0]), index)
    _write_csv(root / SPLIT_PATH, tuple(split_rows[0]), split_rows)
    hash_rows = []
    for row in index:
        for kind, suffix in (("solver_input", ".jsonl"), ("secret_truth", ".npz")):
            opaque = row["opaque_id"]
            hash_rows.append({"opaque_id": opaque, "kind": kind, "path": f"{kind}/{opaque}{suffix}",
                              "bytes": "256", "sha256": hashlib.sha256(f"{opaque}/{kind}".encode()).hexdigest()})
    _write_csv(root / HASH_TABLE_PATH, tuple(hash_rows[0]), hash_rows)
    (root / "recorded_other.txt").write_text("another frozen protocol input\n", encoding="utf-8")
    configs = [config for config, _ in PILOT_STRATA]
    core = [row for row in split_rows if row["config_id"] in configs]
    cal_counts = Counter("select" if int(hashlib.sha256(("cal-v1/" + row["parent_scene_id"]).encode()).hexdigest(), 16) & 1 == 0 else "check"
                         for row in core if row["split"] == "calibration")
    protocol = {
        "protocol_version": "fixture-v1", "s_all_total": len(index),
        "s_core_v1": {"config_ids": configs, "total": len(core),
                      "counts_by_split": dict(Counter(row["split"] for row in core))},
        "calibration_select_check": {"nominal_counts": dict(cal_counts)},
        "excluded_strata_counts": {"k1": 3, "test_ood_noise_s1_s5": 1, "timing": 1,
                                   "null_correspondence": 1, "pressure_low_parallax": 1},
        "provenance": {"input_sha256": {INDEX_PATH: "", SPLIT_PATH: "", "recorded_other.txt": ""}},
    }
    path = root / PROTOCOL_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(protocol), encoding="utf-8")
    _refresh_recorded_hashes(root)
    return root


def _prediction(mapping, *, state="candidate_match", policy="candidate_only", scene="s"):
    return {"scene_id": scene, "state": state, "predicted_mapping": mapping, "confirmation_policy": policy}


def test_manifests_design_join_pilot_and_calibration_are_frozen(tmp_path):
    root = _project(tmp_path / "project")
    output = tmp_path / "audit"
    result = build_manifests(root, output)
    assert result["counts"]["all"] == 65
    assert result["counts"]["core"] == 58
    assert result["counts"]["core_by_split"] == {"dev": 44, "calibration": 12, "test_id": 2}
    assert result["counts"]["pilot"] == 32
    assert result["counts"]["unknown_usage"] == 65
    assert result["count_status"] == "nominal"
    assert result["usage_history_verified"] is False
    assert result["file_content_hashes_verified"] is False
    json.dumps(result)  # Audit return objects may be serialized without a custom encoder.
    assert result["source_hashes"]["recorded_other.txt"] == hashlib.sha256((root / "recorded_other.txt").read_bytes()).hexdigest()

    core = _csv(output / "eval/core_manifest_v1.csv")
    all_rows = _csv(output / "eval/all_manifest.csv")
    consumption = _csv(output / "eval/consumption_manifest.csv")
    pilot = _csv(output / "eval/pilot_selection.csv")
    assert len(core) == 58 and len(all_rows) == len(consumption) == 65
    assert {row["usage_status"] for row in consumption} == {"unknown"}
    assert {row["count_status"] for row in all_rows} == {"nominal"}
    assert all(row["permitted_role"] == "exploratory_only_pending_usage_audit"
               for row in consumption if row["declared_split"] == "test_id")
    assert all(row["evidence_path"] == row["decision_date"] == "" for row in consumption)
    assert all(row["solver_input_sha256"] and row["secret_truth_sha256"] for row in all_rows)
    assert len({row["parent_scene_id"] for row in pilot}) == 32
    assert result["pilot_ids"] == [row["opaque_id"] for row in pilot]
    for config, count in PILOT_STRATA:
        eligible = [row for row in core if row["split"] == "dev" and row["source_config_id"] == config]
        ranked = sorted(eligible, key=lambda row: hashlib.sha256(("pilot-v1/" + row["parent_scene_id"]).encode()).hexdigest())
        chosen = [row for row in pilot if row["pilot_stratum"] == config]
        assert [row["opaque_id"] for row in chosen] == [row["opaque_id"] for row in ranked[:count]]
        assert [row["diagnostic_300s"] for row in chosen] == ["True"] + ["False"] * (count - 1)
    select, check = set(), set()
    for row in core:
        if row["split"] == "calibration":
            bit = int(hashlib.sha256(("cal-v1/" + row["parent_scene_id"]).encode()).hexdigest(), 16) & 1
            assert row["calibration_role"] == ("select" if bit == 0 else "check")
            (select if bit == 0 else check).add(row["opaque_id"])
    assert not select.intersection(check) and len(select | check) == 12
    for name, count in result["counts"]["tasks"].items():
        rows = _csv(output / f"tasks/{name}.csv")
        assert len(rows) == count
        assert all(set(row) == {"opaque_id"} for row in rows)
    assert result["counts"]["tasks"]["dev_opaque"] == 44  # The extra K1 dev stays out of main tasks.
    assert result["counts"]["tasks"]["all_opaque"] == 65
    for relative, digest in result["output_hashes"].items():
        assert digest == hashlib.sha256((output / relative).read_bytes()).hexdigest()
    assert build_manifests(root, tmp_path / "again")["output_hashes"] == result["output_hashes"]


@pytest.mark.parametrize("which", [INDEX_PATH, SPLIT_PATH, "recorded_other.txt"])
def test_manifest_rejects_any_recorded_input_hash_change_before_output(tmp_path, which):
    root = _project(tmp_path / "project")
    with (root / which).open("a", encoding="utf-8") as handle:
        handle.write("\n")
    output = tmp_path / "audit"
    with pytest.raises(ManifestError, match="hash mismatch"):
        build_manifests(root, output)
    assert not output.exists()


@pytest.mark.parametrize("mutation, message", [
    ("opaque_duplicate", "Duplicate opaque_id"),
    ("source_duplicate", "Duplicate source_scene_id"),
    ("split_duplicate", "Duplicate scene_id"),
    ("split_missing", "join is not one-to-one"),
    ("config_conflict", "Configuration conflict"),
    ("parent_cross_split", "crosses splits"),
    ("unknown_split", "Unknown split"),
    ("hash_missing", "Missing v3 hash-table"),
    ("hash_duplicate", "Duplicate hash-table"),
    ("hash_unknown", "unknown opaque_id"),
    ("hash_bad_path", "Unexpected or duplicate"),
    ("bad_n_lines", "n_lines"),
])
def test_manifest_rejects_broken_csv_relations(tmp_path, mutation, message):
    root = _project(tmp_path / "project")
    index, split_rows, hashes = (_csv(root / relative) for relative in (INDEX_PATH, SPLIT_PATH, HASH_TABLE_PATH))
    index_fields, split_fields, hash_fields = tuple(index[0]), tuple(split_rows[0]), tuple(hashes[0])
    if mutation == "opaque_duplicate":
        index.append(index[0].copy())
    elif mutation == "source_duplicate":
        index.append({**index[0], "opaque_id": "different"})
    elif mutation == "split_duplicate":
        split_rows.append(split_rows[0].copy())
    elif mutation == "split_missing":
        split_rows.pop()
    elif mutation == "config_conflict":
        split_rows[0]["config_id"] = "conflict"
    elif mutation == "parent_cross_split":
        next(row for row in split_rows if row["split"] == "test_id")["parent_scene_id"] = split_rows[0]["parent_scene_id"]
    elif mutation == "unknown_split":
        split_rows[0]["split"] = "fresh_test"
    elif mutation == "hash_missing":
        hashes.pop()
    elif mutation == "hash_duplicate":
        hashes.append(hashes[0].copy())
    elif mutation == "hash_unknown":
        hashes[0]["opaque_id"] = "not-in-index"
    elif mutation == "hash_bad_path":
        hashes[0]["path"] = "../secret_truth/opaque.npz"
    elif mutation == "bad_n_lines":
        index[0]["n_lines"] = "-1"
    _write_csv(root / INDEX_PATH, index_fields, index)
    _write_csv(root / SPLIT_PATH, split_fields, split_rows)
    _write_csv(root / HASH_TABLE_PATH, hash_fields, hashes)
    _refresh_recorded_hashes(root)
    with pytest.raises(ManifestError, match=message):
        build_manifests(root, tmp_path / "audit")
    assert not (tmp_path / "audit").exists()


def test_manifest_stops_on_missing_pilot_stratum_instead_of_borrowing_test(tmp_path):
    root = _project(tmp_path / "project", dev_per_stratum=2)
    with pytest.raises(ManifestError, match="needs 3 distinct dev parents, found 2"):
        build_manifests(root, tmp_path / "audit")
    assert not (tmp_path / "audit").exists()


def test_manifest_does_not_reuse_a_parent_across_pilot_strata(tmp_path):
    root = _project(tmp_path / "project")
    rows = _csv(root / SPLIT_PATH)
    for i in range(4):
        rows[4 + i]["parent_scene_id"] = rows[i]["parent_scene_id"]
    _write_csv(root / SPLIT_PATH, tuple(rows[0]), rows)
    _refresh_recorded_hashes(root)
    with pytest.raises(ManifestError, match="Pilot strata reuse parent"):
        build_manifests(root, tmp_path / "audit")


def test_manifest_rejects_nominal_count_drift(tmp_path):
    root = _project(tmp_path / "project")
    protocol = json.loads((root / PROTOCOL_PATH).read_text())
    protocol["s_all_total"] += 1
    (root / PROTOCOL_PATH).write_text(json.dumps(protocol), encoding="utf-8")
    with pytest.raises(ManifestError, match="s_all_total count mismatch"):
        build_manifests(root, tmp_path / "audit")


def test_manifest_csv_parser_rejects_duplicate_headers_and_extra_values(tmp_path):
    root = _project(tmp_path / "project")
    path = root / INDEX_PATH
    original = path.read_text()
    path.write_text(original.replace("opaque_id,source_scene_id", "opaque_id,opaque_id", 1), encoding="utf-8")
    _refresh_recorded_hashes(root)
    with pytest.raises(ManifestError, match="duplicate CSV header"):
        build_manifests(root, tmp_path / "audit")
    lines = original.splitlines()
    lines[1] += ",unexpected"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _refresh_recorded_hashes(root)
    with pytest.raises(ManifestError, match="Wrong CSV field count"):
        build_manifests(root, tmp_path / "audit")


def test_manifest_calibration_derived_scenes_follow_the_same_parent_role(tmp_path):
    root = _project(tmp_path / "project")
    rows = _csv(root / SPLIT_PATH)
    cal = [row for row in rows if row["split"] == "calibration" and "_K1_" not in row["config_id"]]
    cal[1]["parent_scene_id"] = cal[0]["parent_scene_id"]
    _write_csv(root / SPLIT_PATH, tuple(rows[0]), rows)
    protocol = json.loads((root / PROTOCOL_PATH).read_text())
    protocol["calibration_select_check"]["nominal_counts"] = dict(Counter(
        "select" if int(hashlib.sha256(("cal-v1/" + row["parent_scene_id"]).encode()).hexdigest(), 16) & 1 == 0 else "check"
        for row in cal
    ))
    (root / PROTOCOL_PATH).write_text(json.dumps(protocol), encoding="utf-8")
    _refresh_recorded_hashes(root)
    build_manifests(root, tmp_path / "audit")
    result = _csv(tmp_path / "audit/eval/core_manifest_v1.csv")
    siblings = [row for row in result if row["parent_scene_id"] == cal[0]["parent_scene_id"]]
    assert len(siblings) == 2 and len({row["calibration_role"] for row in siblings}) == 1


@pytest.mark.parametrize("a_ids,b_ids,truth,mapping", [
    ([7, 2], [1009, 1004], [1, 0], [[7, 1004], [2, 1009]]),
    ([0, 1, 2], [1000, 1001, 1002], [0, 1, 2], [[0, 1000], [2, 1002], [1, 1001]]),
])
def test_score_canonical_ids_and_identity_fixture(a_ids, b_ids, truth, mapping):
    result = score_mapping(_prediction(mapping, state="confirmed_match", policy="empirical"), a_ids, b_ids, truth)
    assert result["mapping_complete"] and result["mapping_correct"]
    assert result["confirmed"] and not result["confirmed_error"]
    assert result["tp"] == len(a_ids) and result["fp"] == result["fn"] == 0
    assert result["predicted_rows_solver"] == truth


def test_score_confirmed_error_counts_whole_scene_and_partial_candidate_keeps_edges():
    wrong = score_mapping(_prediction([[2, 1004], [7, 1009]], state="confirmed_match", policy="empirical"),
                          [2, 7], [1004, 1009], [1, 0])
    assert wrong["confirmed_error"] is True
    assert (wrong["tp"], wrong["fp"], wrong["fn"]) == (0, 2, 2)
    partial = score_mapping(_prediction([[2, 1009]]), [7, 2], [1009, 1004], [1, 0])
    assert not partial["mapping_correct"] and not partial["mapping_complete"]
    assert (partial["tp"], partial["fp"], partial["fn"]) == (1, 0, 1)


def test_score_minus_one_is_only_a_sentinel_and_no_edge_is_not_failure():
    correct = score_mapping(_prediction([[5, -1], [2, 1009]]), [5, 2], [1009, 1004], [1, -1])
    assert correct["mapping_correct"]
    assert (correct["tp"], correct["fp"], correct["fn"]) == (1, 0, 0)
    false_edge = score_mapping(_prediction([[2, 1009], [5, 1004]]), [2, 5], [1004, 1009], [1, -1])
    assert (false_edge["tp"], false_edge["fp"], false_edge["fn"]) == (1, 1, 0)
    explicit_null = score_mapping(_prediction([[2, -1], [5, -1]]), [2, 5], [1004, 1009], [-1, -1])
    assert explicit_null["mapping_correct"]
    assert explicit_null["precision"] is None and explicit_null["recall"] is None
    for state in ("candidate_match", "undetermined"):
        empty = score_mapping(_prediction([], state=state), [2, 5], [1004, 1009], [-1, -1])
        assert not empty["mapping_correct"] and not empty["confirmed"]
    unmatched = score_mapping(_prediction([], state="unmatched", policy="not_applicable"),
                              [2, 5], [1004, 1009], [-1, -1])
    assert unmatched["mapping_correct"] and not unmatched["confirmed"]
    assert not unmatched["main_protocol_eligible"]
    assert unmatched["protocol_violations"] == ["UNMATCHED_DISABLED_IN_MAIN"]


@pytest.mark.parametrize("mapping,message", [
    ([[9, 1004]], "Unknown A ID"),
    ([[-1, 1004]], "Unknown A ID"),
    ([[2, 0]], "Unknown B ID"),
    ([[2, -2]], "Unknown B ID"),
    ([[2, 1004], [2, -1]], "Duplicate A ID"),
    ([[2, 1004], [7, 1004]], "Duplicate B ID"),
    ([[True, 1004]], "integer"),
    ([[2, 1004.0]], "integer"),
    ([[2, 1004, 7]], "exactly two"),
])
def test_score_rejects_invalid_or_ambiguous_mapping_ids(mapping, message):
    with pytest.raises(ScoringError, match=message):
        score_mapping(_prediction(mapping), [2, 7], [1004, 1009], [1, 0])


@pytest.mark.parametrize("mapping,policy,message", [
    ([], "empirical", "nonempty"),
    ([[2, 1009]], "empirical", "complete one-to-one"),
    ([[2, 1009], [7, -1]], "empirical", "complete one-to-one"),
    ([[2, 1009], [7, 1004]], "candidate_only", "cannot produce"),
    ([[2, 1009], [7, 1004]], "prototype_float64", "cannot produce"),
    ([[2, 1009], [7, 1004]], "made_up_policy", "Unknown confirmation_policy"),
])
def test_score_requires_complete_confirmed_bijection_and_confirming_policy(mapping, policy, message):
    with pytest.raises(ScoringError, match=message):
        score_mapping(_prediction(mapping, state="confirmed_match", policy=policy), [2, 7], [1004, 1009], [1, 0])


@pytest.mark.parametrize("a,b,truth,message", [
    ([2, 2], [1004, 1009], [1, 0], "duplicate IDs"),
    ([2, 7], [1004, 1004], [1, 0], "duplicate IDs"),
    ([2, 7], [1004, 1009], [0], "one entry"),
    ([2, 7], [1004, 1009], [-2, 0], "out-of-range"),
    ([2, 7], [1004, 1009], [2, 0], "out-of-range"),
    ([2, 7], [1004, 1009], [0, 0], "one-to-one"),
])
def test_score_rejects_invalid_public_ids_and_truth_rows(a, b, truth, message):
    with pytest.raises(ScoringError, match=message):
        score_mapping(_prediction([]), a, b, truth)


def test_score_mapping_performs_no_io_or_geometry(monkeypatch):
    def no_io(*args, **kwargs):
        raise AssertionError("Pure mapping scoring must not open any dataset or legacy result")

    monkeypatch.setattr(Path, "open", no_io)
    result = score_mapping(_prediction([[2, 1009], [7, 1004]]), [2, 7], [1004, 1009], [1, 0])
    assert result["mapping_correct"]


def test_score_rejects_unmatched_positive_edges_and_raw_evaluator_fields():
    with pytest.raises(ScoringError, match="cannot contain positive"):
        score_mapping(_prediction([[2, 1004]], state="unmatched", policy="not_applicable"),
                      [2, 7], [1004, 1009], [-1, -1])
    prediction = _prediction([[2, 1009], [7, 1004]])
    prediction["mapping_correct"] = True
    with pytest.raises(ScoringError, match="evaluator-only fields"):
        score_mapping(prediction, [2, 7], [1004, 1009], [1, 0])


def _write_scoring_scene(public: Path, truth: Path, scene: str, rows: list[int]):
    public.mkdir(parents=True, exist_ok=True)
    truth.mkdir(parents=True, exist_ok=True)
    observations = []
    for epoch in (1, 0):
        for camera, ids in (("B", [1009, 1004]), ("A", [7, 2])):
            for identifier in ids:
                observations.append({"epoch": epoch, "camera": camera, "tracklet": identifier,
                                     "bearing": [0.0, 0.0, 1.0], "sigma_rad": 1e-5,
                                     "frame_time_s": float(epoch)})
    (public / f"{scene}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in observations), encoding="utf-8")
    # Accessing the original-order field would fail under allow_pickle=False.
    np.savez(truth / f"{scene}.npz", true_rows_solver=np.array(rows, dtype=np.int64),
             true_rows_orig=np.array([{"forbidden": "original row order"}], dtype=object))


def _write_predictions(path: Path, predictions) -> bytes:
    path.write_text("".join(json.dumps(row) + "\n" for row in predictions), encoding="utf-8")
    return path.read_bytes()


def test_file_scoring_reads_only_solver_truth_and_keeps_registered_denominator(tmp_path, monkeypatch):
    public_root, truth_root = tmp_path / "public", tmp_path / "private"
    public, truth = public_root / "solver_input", truth_root / "secret_truth"
    for scene, rows in (("a", [1, 0]), ("b", [1, 0]), ("c", [-1, -1]), ("d", [0, 1])):
        _write_scoring_scene(public, truth, scene, rows)
    (public / "_meta.jsonl").write_text("not a scene", encoding="utf-8")
    path = tmp_path / "prediction.jsonl"
    before = _write_predictions(path, [
        _prediction([[7, 1004], [2, 1009]], state="confirmed_match", policy="empirical", scene="a"),
        _prediction([], state="undetermined", policy="not_applicable", scene="c"),
        _prediction([[2, 1009], [7, 1004]], state="confirmed_match", policy="empirical", scene="d"),
    ])
    accessed = []
    original = np.lib.npyio.NpzFile.__getitem__

    def record_truth_key(self, key):
        accessed.append(key)
        assert key == "true_rows_solver"
        return original(self, key)

    monkeypatch.setattr(np.lib.npyio.NpzFile, "__getitem__", record_truth_key)
    result = score_prediction_file(path, public_root, truth_root, tmp_path / "scores")
    summary = result["summary"]
    assert result["schema_version"] == "dualstar-score-v1"
    assert result["expected_ids"] == ["a", "b", "c", "d"]
    assert accessed == ["true_rows_solver"] * 4
    assert summary["S"] == 4 and summary["A"] == 2 and summary["W"] == 1
    assert summary["mapping_exact_accuracy"] == 0.25
    assert summary["risk_confirmed_W_over_A"] == 0.5
    assert summary["error_frequency_W_over_S"] == 0.25
    assert summary["confirmed_coverage_A_over_S"] == 0.5
    assert summary["missing_predictions"] == 1
    assert (summary["tp"], summary["fp"], summary["fn"]) == (2, 2, 4)
    assert summary["edge_precision"] == 0.5
    assert summary["edge_recall"] == pytest.approx(1 / 3)
    assert sum(summary["outcome_counts"].values()) == summary["S"]
    assert path.read_bytes() == before
    assert result["prediction_sha256"] == hashlib.sha256(before).hexdigest()
    assert json.loads(Path(result["output_paths"]["summary"]).read_text())["summary"] == summary
    assert len(Path(result["output_paths"]["scene_scores"]).read_text().splitlines()) == 4
    assert result["scene_scores"][1]["scoring_status"] == "missing_prediction"
    assert not result["scene_scores"][2]["mapping_correct"]
    assert result["scene_scores"][0]["solver_prediction"]["predicted_mapping"] == [[7, 1004], [2, 1009]]
    json.dumps(result)


def test_file_scoring_invalid_confirmation_keeps_failure_and_risk_denominators(tmp_path):
    public, truth = tmp_path / "public", tmp_path / "truth"
    _write_scoring_scene(public, truth, "a", [1, 0])
    path = tmp_path / "prediction.jsonl"
    _write_predictions(path, [_prediction([[2, 12345]], state="confirmed_match", policy="empirical", scene="a")])
    result = score_prediction_file(path, public, truth, tmp_path / "scores", ["a"])
    summary = result["summary"]
    assert summary["S"] == summary["A"] == summary["W"] == 1
    assert summary["invalid_predictions"] == 1
    assert summary["mapping_exact_accuracy"] == 0
    assert not summary["edge_metrics_complete"]
    assert summary["edge_precision"] is None and summary["edge_recall"] is None
    assert result["scene_scores"][0]["scoring_status"] == "invalid_prediction"
    assert result["scene_scores"][0]["tp"] is None
    assert summary["edge_counts_scope"] == "scorable_scenes_only"


def test_file_scoring_checks_the_prediction_input_hash(tmp_path):
    public, truth = tmp_path / "public", tmp_path / "truth"
    _write_scoring_scene(public, truth, "a", [1, 0])
    path = tmp_path / "prediction.jsonl"
    prediction = _prediction([[2, 1009], [7, 1004]], scene="a")
    prediction["input_hash"] = "0" * 64
    _write_predictions(path, [prediction])
    result = score_prediction_file(path, public, truth, tmp_path / "mismatch", ["a"])
    assert result["summary"]["invalid_predictions"] == 1
    assert "input_hash does not match" in result["scene_scores"][0]["scoring_error"]
    prediction["input_hash"] = hashlib.sha256((public / "a.jsonl").read_bytes()).hexdigest()
    prediction["method"] = "fixture-candidate"
    _write_predictions(path, [prediction])
    result = score_prediction_file(path, public, truth, tmp_path / "matching", ["a"])
    assert result["scene_scores"][0]["mapping_correct"]
    assert result["scene_scores"][0]["solver_prediction"]["method"] == "fixture-candidate"


def test_file_scoring_no_confirmations_has_na_risk_and_failure_not_h0_success(tmp_path):
    public, truth = tmp_path / "public", tmp_path / "truth"
    _write_scoring_scene(public, truth, "a", [-1, -1])
    path = tmp_path / "prediction.jsonl"
    path.write_text("", encoding="utf-8")
    result = score_prediction_file(path, public, truth, tmp_path / "scores", ["a"])
    assert result["summary"]["risk_confirmed_W_over_A"] is None
    assert result["summary"]["mapping_exact_accuracy"] == 0
    assert result["summary"]["missing_predictions"] == 1


def test_file_scoring_h0_unmatched_is_diagnostic_and_missing_main_edges_still_count(tmp_path):
    public, truth = tmp_path / "public", tmp_path / "truth"
    _write_scoring_scene(public, truth, "a", [-1, -1])
    _write_scoring_scene(public, truth, "b", [0, 1])
    path = tmp_path / "prediction.jsonl"
    _write_predictions(path, [_prediction([], state="unmatched", policy="not_applicable", scene="a")])
    result = score_prediction_file(path, public, truth, tmp_path / "scores", ["a", "b"])
    assert result["summary"]["S"] == 2
    assert result["summary"]["main_protocol_violations"] == 1
    assert result["summary"]["exact_correct"] == 1
    assert result["summary"]["fn"] == 2
    assert result["summary"]["edge_recall"] == 0
    assert result["summary"]["A"] == result["summary"]["W"] == 0


def test_file_scoring_retains_input_failure_and_rejects_original_truth_fallback(tmp_path):
    public, truth = tmp_path / "public", tmp_path / "truth"
    _write_scoring_scene(public, truth, "a", [1, 0])
    path = tmp_path / "prediction.jsonl"
    _write_predictions(path, [_prediction([], scene="a")])
    observations = (public / "a.jsonl").read_text().splitlines()
    bad = json.loads(observations[0])
    bad["bearing"] = [0, 0, 5]
    observations[0] = json.dumps(bad)
    (public / "a.jsonl").write_text("\n".join(observations) + "\n", encoding="utf-8")
    result = score_prediction_file(path, public, truth, tmp_path / "scores", ["a"])
    assert result["summary"]["S"] == 1 and result["summary"]["valid_inputs"] == 0
    assert result["scene_scores"][0]["scoring_status"] == "input_invalid"
    assert result["summary"]["mapping_exact_accuracy"] == 0
    np.savez(truth / "a.npz", true_rows_orig=np.array([1, 0]))
    with pytest.raises(ScoringError, match="Missing true_rows_solver"):
        score_prediction_file(path, public, truth, tmp_path / "bad_scores", ["a"])
    assert not (tmp_path / "bad_scores").exists()


@pytest.mark.parametrize("name,data", [
    ("truth", {"true_rows_solver": np.array([0, 0])}),
    ("shape", {"true_rows_solver": np.array([[0, 1]])}),
    ("float", {"true_rows_solver": np.array([0.0, 1.0])}),
])
def test_file_scoring_aborts_on_invalid_truth_instead_of_removing_scene(tmp_path, name, data):
    public, truth = tmp_path / "public", tmp_path / "truth"
    _write_scoring_scene(public, truth, "a", [1, 0])
    np.savez(truth / "a.npz", **data)
    path = tmp_path / "prediction.jsonl"
    _write_predictions(path, [_prediction([], scene="a")])
    with pytest.raises(ScoringError):
        score_prediction_file(path, public, truth, tmp_path / "scores", ["a"])
    assert not (tmp_path / "scores").exists()


def test_file_scoring_rejects_truth_outputs_inside_dataset_inputs(tmp_path):
    public_root, truth_root = tmp_path / "public", tmp_path / "truth"
    public, truth = public_root / "solver_input", truth_root / "secret_truth"
    _write_scoring_scene(public, truth, "a", [1, 0])
    path = tmp_path / "prediction.jsonl"
    before = _write_predictions(path, [_prediction([], scene="a")])
    for output in (public_root / "scores", public / "scores", truth / "scores"):
        with pytest.raises(ScoringError, match="dataset input or truth roots"):
            score_prediction_file(path, public_root, truth_root, output, ["a"])
        assert not output.exists()
    assert path.read_bytes() == before


@pytest.mark.parametrize("records,expected,message", [
    ([_prediction([], scene="a"), _prediction([], scene="a")], ["a"], "Duplicate prediction"),
    ([_prediction([], scene="extra")], ["a"], "outside the registered task"),
    ([], ["a", "a"], "duplicate scenes"),
    ([_prediction([], scene="../secret")], ["a"], "Unsafe scene_id"),
])
def test_file_scoring_rejects_denominator_and_path_ambiguity(tmp_path, records, expected, message):
    path = tmp_path / "prediction.jsonl"
    _write_predictions(path, records)
    with pytest.raises(ScoringError, match=message):
        score_prediction_file(path, tmp_path / "public", tmp_path / "truth", tmp_path / "scores", expected)
    assert not (tmp_path / "scores").exists()


def test_file_scoring_frozen_snapshot_cannot_be_overwritten_or_changed(tmp_path, monkeypatch):
    from dualstar.evaluation import metrics

    public, truth = tmp_path / "public", tmp_path / "truth"
    _write_scoring_scene(public, truth, "a", [1, 0])
    output = tmp_path / "scores"
    output.mkdir()
    collision = output / "per_scene_scored.jsonl"
    _write_predictions(collision, [_prediction([], scene="a")])
    before = collision.read_bytes()
    with pytest.raises(ScoringError, match="overwrite the frozen prediction"):
        score_prediction_file(collision, public, truth, output, ["a"])
    assert collision.read_bytes() == before
    path = tmp_path / "prediction.jsonl"
    _write_predictions(path, [_prediction([], scene="a")])
    original = metrics._load_truth

    def change_prediction(truth_path):
        path.write_text("changed during scoring", encoding="utf-8")
        return original(truth_path)

    monkeypatch.setattr(metrics, "_load_truth", change_prediction)
    with pytest.raises(ScoringError, match="changed while scoring"):
        score_prediction_file(path, public, truth, tmp_path / "changed_scores", ["a"])
    assert not (tmp_path / "changed_scores").exists()


@pytest.mark.parametrize("contents,message", [
    ('{"scene_id":"a","scene_id":"b"}\n', "Duplicate JSON field"),
    ('{"scene_id":"a","q":NaN}\n', "Non-finite JSON constant"),
    ('{"scene_id":"a","q":1e999}\n', "finite number"),
    ('\n', "Blank prediction JSONL"),
])
def test_file_scoring_rejects_ambiguous_json_before_truth_access(tmp_path, contents, message):
    path = tmp_path / "prediction.jsonl"
    path.write_text(contents, encoding="utf-8")
    with pytest.raises(ScoringError, match=message):
        score_prediction_file(path, tmp_path / "no_public", tmp_path / "no_truth", tmp_path / "scores", ["a"])
