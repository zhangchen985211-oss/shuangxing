"""Diagnose six locked WA candidates using saved predictions and score labels only.

``diagnose_candidate`` is a pure function: it performs no I/O or optimization
and does not mutate its arguments.  The command line rebuilds admission from
saved tracking plus public camera intrinsics and prints JSON to stdout.  It
never calls a solver, replays ranking, loads image/truth archives, or writes a
report.  Scope/fate follow audit_v4_fresh_dev_arms_20261123.target_mapping/fate.
"""

from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path


SCENE_IDS = ("S3977", "S4897", "S1265", "S8882", "S8058", "S2816")
RUN_REL = Path("runs/20261203_v4_white_acceleration_validation_v2")
PUBLIC_REL = Path("data/v4_fresh_dev/v4_white_acceleration_validation_v2/payload/anonymous_stage")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _fit_summary(row):
    if row is None:
        return None
    keys = ("mapping_columns", "J", "q", "source", "nfev", "local_stop_success", "depth")
    return deepcopy({key: row[key] for key in keys})


def _saved_pool(rows, beam):
    keys = [tuple(row["mapping_columns"]) for row in rows]
    _require(len(keys) == len(set(keys)) and set(keys) <= set(beam),
             "Duplicate or out-of-beam saved fits")
    _require(rows == sorted(rows, key=lambda row: (row["J"], row["mapping_columns"])),
             "Saved fits do not follow the registered J/mapping tie break")
    for row in rows:
        _require(math.isfinite(row["J"]) and row["J"] >= 0
                 and row["depth"]["positive_depth"] is True
                 and row["depth"]["depth_ill_conditioned"] is False,
                 "Saved candidate lacks finite J or recorded feasible depth")
    return dict(zip(keys, rows))


def diagnose_candidate(result, score, batch) -> dict:
    """Return saved-pool evidence for one completed WA worker result.

    ``result`` is the full payload/result.json object; ``score`` is its WA
    evaluation row's ``score`` object; ``batch`` is the reconstructed
    CandidateBatch. Inconsistent or incomplete evidence raises ValueError
    (missing required fields raise KeyError), rather than supplying a fate.
    All mapping columns and track IDs are zero based; beam positions are one
    based. ``correct_minus_winner_J`` is positive when the saved winner wins.
    """
    _require(batch is not None and result["admission"]["admitted"] is True
             and score["admitted"] is True, "Expected an admitted candidate")
    prediction = result["prediction"]
    _require(prediction is not None and prediction["state"] == "candidate_only",
             "Expected a saved candidate-only prediction")
    d = prediction["diagnostics"]
    extra = d["uniform_refit"]
    _require(d["timed_out"] is False and d["last_phase"] == "complete"
             and extra["state"] == "complete", "Incomplete saved candidate evaluation")
    _require(result["arm"] == "WA"
             and result["opaque_id"] == prediction["scene_id"] == batch.scene_id
             and batch.input_hash == prediction["input_hash"]
             == result["admission"]["raw_batch_sha256"], "Candidate/batch binding differs")
    ids = {"A": tuple(batch.ids_a), "B": tuple(batch.ids_b)}
    n = len(ids["A"])
    _require(n == len(ids["B"]) and all(len(set(values)) == n for values in ids.values()),
             "Admitted track IDs are not two equal unique sets")
    beam = [tuple(row["mapping_columns"]) for row in d["ranked_beam"]]
    _require(len(beam) == 32 and len(set(beam)) == 32
             and all(len(p) == n and set(p) == set(range(n)) for p in beam)
             and d["mappings_started"] == d["mappings_completed"] == 32,
             "Expected a completely evaluated width-32 permutation beam")
    fits = _saved_pool(d["candidates"], beam)
    baseline = _saved_pool(extra["baseline_candidates"], beam)
    _require(fits and len(fits) == d["feasible_mappings"] and set(baseline) <= set(fits)
             and all(fits[p]["J"] <= row["J"] for p, row in baseline.items()),
             "Saved final pool loses a feasible baseline or worsens its J")
    per_mapping = extra["per_mapping"]
    _require([tuple(row["mapping_columns"]) for row in per_mapping] == beam
             and all(row["starts"] == 22 for row in per_mapping)
             and extra["expected_starts"] == extra["extra_refinement_attempts"] == 704
             and extra["extra_refinement_errors"] == sum(row["errors"] for row in per_mapping),
             "Saved uniform fitting coverage is inconsistent")
    winner = d["candidates"][0]
    winner_mapping = tuple(winner["mapping_columns"])
    winner_edges = [[left, ids["B"][j]] for left, j in zip(ids["A"], winner_mapping)]
    _require(winner["J"] == prediction["J"] and winner["pose"] == prediction["pose"]
             and prediction["predicted_mapping"] == winner_edges,
             "Published winner differs from the first saved candidate")

    common = set(score["common_ids"])
    labels, issues = {}, {}
    for side in ("A", "B"):
        tracks = score["tracks"][side]
        by_id = {row["track_id"]: row for row in tracks}
        _require(len(by_id) == len(tracks) and set(ids[side]) <= set(by_id),
                 f"Missing or duplicate saved {side} track labels")
        labels[side] = [by_id[tid]["stable_id"] if by_id[tid]["front_end_stable"]
                        else None for tid in ids[side]]
        issues[side] = []
        for tid, stable_id in zip(ids[side], labels[side]):
            if stable_id is not None and stable_id in common:
                continue
            row = by_id[tid]
            summary = {key: row[key] for key in ("track_id", "stable_id", "front_end_stable",
                                                 "label_status", "purity", "id_switches")}
            counts = Counter(item["target_id"] for item in row["frame_labels"])
            summary["frame_label_counts"] = [{"target_id": k, "frames": v} for k, v in counts.items()]
            issues[side].append(summary)
    a, b = labels["A"], labels["B"]
    # In particular, two None labels must NOT become a true identity match.
    bijective = (set(a) == set(b) <= common
                 and len(set(a)) == len(a) and len(set(b)) == len(b))
    mapping = tuple(b.index(identity) for identity in a) if bijective else None
    scope = ("full_common_set" if set(a) == common else "admitted_subset_only") if bijective else (
        "no_bijection_between_admitted_tracks")
    correct = fits.get(mapping)
    if mapping is None:
        state, category = "no_bijection_between_admitted_tracks", "front_end_no_true_bijection"
    elif mapping not in beam:
        state, category = "outside_shortlist", "candidate_search_shortlist_coverage"
    elif correct is None:
        state, category = "no_saved_feasible_pose", "no_saved_feasible_pose"
    elif mapping != winner_mapping:
        state, category = "not_selected_after_feasible_fit", "objective_selection_among_saved_fits"
    else:
        state = "selected"
        category = "selected" if scope == "full_common_set" else "front_end_incomplete_common_set"
    _require(score["scene_exact"] == (scope == "full_common_set" and state == "selected"),
             "Saved scene_exact disagrees with mapping scope/fate")
    correct_position = beam.index(mapping) + 1 if mapping in beam else None
    affine = d["affine_shortlist"]
    original = affine["original_beam"] or d["ranked_beam"]
    original_mappings = [tuple(row["mapping_columns"]) for row in original]
    limitations = []
    if mapping is None:
        limitations.append("No true full admitted-track bijection exists under the saved score labels.")
    elif correct_position is None:
        limitations.append("No correct-mapping fit/J or full proxy rank is saved here; no ranking replay was run.")
    elif correct is None:
        limitations.append("No saved feasible pose is not proof that the mapping is geometrically infeasible.")
    if any(row["local_stop_success"] is False for row in (winner, correct) if row is not None):
        limitations.append("A relevant saved local fit did not report optimizer success; global optimality is unproved.")
    return {
        "opaque_id": result["opaque_id"], "scope": scope, "fate": state, "classification": category,
        "actual_n": n, "common_ids": sorted(common),
        "admitted_track_ids": {side: list(values) for side, values in ids.items()},
        "admitted_stable_ids": labels, "front_end_issues": issues,
        "missing_common_ids": {side: sorted(common - set(values)) for side, values in labels.items()},
        "correct_mapping_columns": list(mapping) if mapping is not None else None,
        "correct_in_beam": mapping in beam if mapping is not None else None,
        "correct_beam_position": correct_position,
        "correct_original_beam_position": (original_mappings.index(mapping) + 1
                                           if mapping in original_mappings else None),
        "correct_saved_proxy_rank": (affine["selected_original_ranks"][correct_position - 1]
                                     if correct_position is not None else None),
        "correct_has_saved_feasible_fit": correct is not None if mapping is not None else None,
        "correct_fit": _fit_summary(correct), "correct_fit_J": correct["J"] if correct else None,
        "correct_baseline_fit": _fit_summary(baseline.get(mapping)),
        "winner": _fit_summary(winner), "winner_J": winner["J"],
        "winner_beam_position": beam.index(winner_mapping) + 1,
        "correct_minus_winner_J": correct["J"] - winner["J"] if correct else None,
        "beam_size": len(beam), "saved_feasible_mappings": len(fits),
        "mappings_ranked": d["mappings_ranked"], "mappings_completed": d["mappings_completed"],
        "refinement_errors": d["refinement_errors"],
        "extra_refinement_attempts": extra["extra_refinement_attempts"],
        "extra_refinement_errors": extra["extra_refinement_errors"],
        "affine_selection": affine["selection"], "affine_support_state": affine["support"]["state"],
        "losses": deepcopy(score["losses"]),
        "edge_counts": {key: score["edges"][key] for key in ("TP", "FP", "FN")},
        "scene_exact": score["scene_exact"], "input_hash": batch.input_hash,
        "limitations": limitations,
    }


def main():
    # Local imports keep the importable pure function independent of the solver
    # package. These helpers rebuild only the public tracking/admission handoff.
    import cv2
    from threadpoolctl import threadpool_info, threadpool_limits
    from dualstar.io.v4_reader import _camera
    from v4_1_full_dev_worker import admitted

    root = Path(__file__).resolve().parents[1]
    run, public = root / RUN_REL, root / PUBLIC_REL
    reg_path, eval_path = run / "prediction_registration.json", run / "scoring/initial_evaluation.json"
    paths = [reg_path, eval_path]
    paths += [run / "predictions/WA" / sid / "payload/result.json" for sid in SCENE_IDS]
    paths += [public / sid / "algorithm_input/camera.json" for sid in SCENE_IDS]
    source_bytes = {path: path.read_bytes() for path in paths}
    reg, evaluation = (json.loads(source_bytes[path]) for path in (reg_path, eval_path))
    cv2.setNumThreads(1)
    rows = []
    with threadpool_limits(limits=1):
        threads = [pool["num_threads"] for pool in threadpool_info()]
        _require(threads and set(threads) == {1} and cv2.getNumThreads() == 1,
                 "Numerical libraries must use one thread")
        for sid in SCENE_IDS:
            result_path = run / "predictions/WA" / sid / "payload/result.json"
            result = json.loads(source_bytes[result_path])
            matches = [(i, row) for i, row in enumerate(evaluation["rows"]["WA"])
                       if row["opaque_id"] == sid]
            _require(len(matches) == 1, f"Expected one saved WA score for {sid}")
            index, item = matches[0]
            _require(item["terminal"] == "candidate" and item["admitted"] is True,
                     f"Expected a scored candidate for {sid}")
            camera_path = public / sid / "algorithm_input/camera.json"
            batch, decision = admitted(result["tracking"], _camera(camera_path), reg["jobs"]["WA"])
            _require(decision == result["admission"], f"Admission reconstruction differs for {sid}")
            row = diagnose_candidate(result, item["score"], batch)
            row["admission_reconstruction_matches"] = True
            row["sources"] = {"result": str(result_path.relative_to(root)),
                              "score": f"{eval_path.relative_to(root)}#/rows/WA/{index}/score",
                              "camera": str(camera_path.relative_to(root))}
            rows.append(row)
    _require(all(path.read_bytes() == data for path, data in source_bytes.items()),
             "An input changed during the diagnostic")
    print(json.dumps({
        "kind": "WA_saved_candidate_diagnostics", "scene_ids": list(SCENE_IDS),
        "labels": "saved initial_evaluation.json only", "refit_performed": False,
        "ranking_replayed": False, "archives_opened": False, "inputs_unchanged": True,
        "numerical_library_threads": threads, "opencv_threads": cv2.getNumThreads(),
        "source_sha256": {str(path.relative_to(root)): sha256(data).hexdigest()
                          for path, data in source_bytes.items()},
        "classification_counts": dict(Counter(row["classification"] for row in rows)),
        "limitations": ["Feasibility and optimizer success are taken from saved fit records.",
                        "No new lock verification or global pose/search optimality proof is performed."],
        "rows": rows,
    }, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
