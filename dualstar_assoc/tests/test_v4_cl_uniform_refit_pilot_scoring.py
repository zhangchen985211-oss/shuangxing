from copy import deepcopy

import pytest

import v4_cl_uniform_refit_pilot_scoring as scoring


def frozen_score():
    tracks_a = [
        {"track_id": 0, "stable_id": 10, "front_end_stable": True},
        {"track_id": 1, "stable_id": 20, "front_end_stable": True},
        {"track_id": 2, "stable_id": None, "front_end_stable": True},
    ]
    tracks_b = [
        {"track_id": 4, "stable_id": 10, "front_end_stable": True},
        {"track_id": 5, "stable_id": 20, "front_end_stable": True},
        {"track_id": 6, "stable_id": 30, "front_end_stable": True},
    ]
    return {
        "scene_exact": False,
        "prediction_present": False,
        "admitted": True,
        "declared_edges": 0,
        "window": "defined",
        "common_ids": [10, 20, 30],
        "historical_common_ids": [10, 30],
        "empty_common_set": False,
        "tracks": {"A": tracks_a, "B": tracks_b},
        "detections": [],
        "detection_reference_conflicts": {"A": [], "B": []},
        "edges": {
            "TP": 0, "FP": 0, "FN": 3, "precision": None, "recall": 0.0,
            "TP_hist": 0, "recall_hist": 0.0, "mapping_invalid": False, "details": [],
        },
        "losses": {"front_end": 1, "admission": 0, "association_misses": 2, "extra_edges": 0},
    }


def result(predicted_mapping):
    return {
        "tracking": {"same_frozen_tracking": True},
        "admission": {"admitted": True},
        "prediction": {
            "confirmation_policy": "candidate_only",
            "state": "candidate_only",
            "predicted_mapping": predicted_mapping,
        },
    }


def test_candidate_correct_edges_are_exact_and_do_not_mutate_frozen_score():
    original = frozen_score()
    original["tracks"]["A"][2]["stable_id"] = 30
    before = deepcopy(original)

    scored = scoring.score_from_frozen(
        original, "candidate", result([[0, 4], [1, 5], [2, 6]])
    )

    assert scored["scene_exact"]
    assert scored["prediction_present"] and scored["admitted"]
    assert scored["declared_edges"] == 3
    assert scored["edges"] == {
        "TP": 3, "FP": 0, "FN": 0, "precision": 1.0, "recall": 1.0,
        "TP_hist": 2, "recall_hist": 1.0, "mapping_invalid": False,
        "details": [
            {"edge": [0, 4], "target_id": 10, "fp_reason": None},
            {"edge": [1, 5], "target_id": 20, "fp_reason": None},
            {"edge": [2, 6], "target_id": 30, "fp_reason": None},
        ],
    }
    assert scored["losses"] == {
        "front_end": 0, "admission": 0, "association_misses": 0, "extra_edges": 0,
    }
    assert original == before


@pytest.mark.parametrize("edge, reason", [
    ([99, 4], "UNKNOWN_TRACK"), ([0], "MALFORMED_EDGE"), ([True, 4], "MALFORMED_EDGE"),
])
def test_unknown_and_malformed_edges_use_original_invalid_mapping_rules(edge, reason):
    scored = scoring.score_from_frozen(frozen_score(), "candidate", result([edge]))

    assert not scored["scene_exact"]
    assert scored["edges"]["mapping_invalid"]
    assert (scored["edges"]["TP"], scored["edges"]["FP"], scored["edges"]["FN"]) == (0, 1, 3)
    assert scored["edges"]["details"] == [{"edge": edge, "target_id": None, "fp_reason": reason}]


def test_wrong_duplicate_and_noncommon_edges_count_as_false_positives():
    source = frozen_score()
    source["tracks"]["A"][2]["stable_id"] = 40
    source["tracks"]["B"][2]["stable_id"] = 40
    scored = scoring.score_from_frozen(source, "candidate", result([[0, 5], [0, 4], [2, 6]]))

    assert not scored["scene_exact"]
    assert scored["edges"]["TP"] == 1
    assert scored["edges"]["FP"] == 2
    assert scored["edges"]["FN"] == 2
    assert scored["edges"]["mapping_invalid"]
    assert [row["fp_reason"] for row in scored["edges"]["details"]] == [
        "WRONG_IDENTITY", None, "NOT_COMMON",
    ]


@pytest.mark.parametrize("label", [None, 30])
def test_ambiguous_or_publicly_unstable_track_is_not_a_true_positive(label):
    source = frozen_score()
    source["tracks"]["A"][2].update(stable_id=label, front_end_stable=False)
    scored = scoring.score_from_frozen(source, "candidate", result([[2, 6]]))

    assert scored["edges"]["TP"] == 0
    assert scored["edges"]["FP"] == 1
    assert scored["edges"]["FN"] == 3
    assert scored["edges"]["details"][0]["fp_reason"] == "AMBIGUOUS_TRACK"
    assert scored["losses"]["front_end"] == 1


@pytest.mark.parametrize("terminal", ["undetermined", "solver_timeout", "refused"])
def test_noncandidate_prediction_never_contributes_edges_and_keeps_fn(terminal):
    supplied = result([[0, 4], [1, 5], [2, 6]])
    supplied["admission"]["admitted"] = terminal != "refused"

    scored = scoring.score_from_frozen(frozen_score(), terminal, supplied)

    assert not scored["scene_exact"]
    assert not scored["prediction_present"]
    assert scored["declared_edges"] == 0
    assert scored["edges"]["TP"] == scored["edges"]["FP"] == 0
    assert scored["edges"]["FN"] == 3
    assert scored["losses"]["association_misses"] == (2 if scored["admitted"] else 0)
    assert scored["losses"]["admission"] == (0 if scored["admitted"] else 2)


@pytest.mark.parametrize("terminal", ["wall_timeout", "worker_error", "candidate"])
def test_missing_receipt_keeps_common_targets_as_fn_and_marks_front_end_unknown(terminal):
    source = scoring.score_from_frozen(frozen_score(), "candidate", result([[0, 4], [1, 5]]))
    scored = scoring.score_from_frozen(source, terminal, None)

    assert not scored["scene_exact"]
    assert not scored["prediction_present"] and not scored["admitted"]
    assert scored["declared_edges"] == 0
    assert scored["edges"] == {
        "TP": 0, "FP": 0, "FN": 3, "precision": None, "recall": 0.0,
        "TP_hist": 0, "recall_hist": 0.0, "mapping_invalid": False, "details": [],
    }
    assert scored["common_ids"] == source["common_ids"]
    assert scored["historical_common_ids"] == source["historical_common_ids"]
    assert all(scored[key] is None for key in ("detections", "tracks", "detection_reference_conflicts", "losses"))
    assert scoring.score_from_frozen(scored, terminal, None) == scored


def test_candidate_without_admission_is_rejected_as_invalid_prediction():
    rejected = result([[0, 4]])
    rejected["admission"]["admitted"] = False

    with pytest.raises(ValueError, match="without admission"):
        scoring.score_from_frozen(frozen_score(), "candidate", rejected)


def test_candidate_undetermined_prediction_and_empty_common_set_are_not_exact():
    supplied = result([])
    supplied["prediction"]["state"] = "undetermined"
    scored = scoring.score_from_frozen(frozen_score(), "candidate", supplied)
    assert not scored["prediction_present"] and not scored["scene_exact"]
    assert scored["edges"]["FN"] == 3

    source = frozen_score()
    source.update(common_ids=[], historical_common_ids=[], empty_common_set=True)
    scored = scoring.score_from_frozen(source, "candidate", result([]))
    assert scored["prediction_present"] and not scored["scene_exact"]
    assert scored["edges"]["recall"] is None and scored["edges"]["recall_hist"] is None


def comparison_rows():
    def row(opaque_id, exact, *, fp=0, terminal="candidate", diagnostics=None):
        return {
            "opaque_id": opaque_id,
            "terminal": terminal,
            "score": {"scene_exact": exact, "edges": {"FP": fp}},
            "diagnostics": diagnostics or {"refinement_errors": 0, "uniform_refit": None},
        }

    return {
        "C": [row("gain", False), row("steady", True), row("miss", False)],
        "U": [row("gain", True), row("steady", True), row("miss", False)],
    }


def test_screening_passes_one_net_gain_without_regressions_or_added_failures():
    rows = comparison_rows()
    rows["U"].reverse()
    before = deepcopy(rows)
    screened = scoring.screening(rows)

    assert screened["passed"]
    assert screened["gained"] == ["gain"]
    assert screened["lost"] == []
    assert screened["scene_exact_difference"] == 1
    assert screened["fp_difference"] == 0
    assert screened["new_failures"] == []
    assert rows == before


def test_screening_requires_a_gain_and_rejects_regression_even_with_net_gain():
    rows = comparison_rows()
    rows["U"][0]["score"]["scene_exact"] = False
    assert not scoring.screening(rows)["passed"]
    assert not scoring.screening({"C": [], "U": []})["passed"]

    rows["U"][0]["score"]["scene_exact"] = True
    rows["U"][1]["score"]["scene_exact"] = False
    rows["U"][2]["score"]["scene_exact"] = True
    screened = scoring.screening(rows)
    assert screened["scene_exact_difference"] == 1 and screened["lost"] == ["steady"]
    assert not screened["passed"]


@pytest.mark.parametrize("difference", [-1, 1])
def test_screening_requires_total_fp_not_to_increase(difference):
    rows = comparison_rows()
    rows["C"][2]["score"]["edges"]["FP"] = 1
    rows["U"][2]["score"]["edges"]["FP"] = 1 + difference
    screened = scoring.screening(rows)

    assert screened["fp_difference"] == difference
    assert screened["passed"] == (difference <= 0)


@pytest.mark.parametrize("terminal, group", [
    ("solver_timeout", "timeouts"), ("wall_timeout", "timeouts"), ("worker_error", "process"),
])
def test_screening_rejects_new_terminal_failures_but_not_unchanged_failures(terminal, group):
    rows = comparison_rows()
    rows["U"][2]["terminal"] = terminal
    screened = scoring.screening(rows)
    assert not screened["passed"]
    assert screened["new_failure_details"][group] == screened["new_failures"] == ["miss"]

    rows["C"][2]["terminal"] = terminal
    assert scoring.screening(rows)["passed"]


@pytest.mark.parametrize("old_count, new_count, extra_errors, passed", [
    (None, 1, 0, False), (1, 2, 0, False), (1, 1, 1, False), (1, 1, 0, True),
])
def test_screening_rejects_increased_baseline_or_extra_refinement_errors(old_count, new_count, extra_errors, passed):
    rows = comparison_rows()
    rows["C"][0]["diagnostics"]["refinement_errors"] = old_count
    rows["U"][0]["diagnostics"]["refinement_errors"] = new_count
    rows["U"][0]["diagnostics"]["uniform_refit"] = {
        "state": "complete", "extra_refinement_errors": extra_errors,
    }

    screened = scoring.screening(rows)
    assert screened["passed"] is passed
    assert screened["new_failure_details"]["refinement"] == screened["new_failures"] == ([] if passed else ["gain"])


@pytest.mark.parametrize("state, failed", [
    ("baseline_timeout", True), ("deadline_exceeded", True), ("no_baseline_pose", False),
])
def test_screening_distinguishes_budget_failure_from_no_feasible_baseline(state, failed):
    rows = comparison_rows()
    rows["U"][2].update(terminal="undetermined", diagnostics={"refinement_errors": None, "uniform_refit": {
        "state": state, "extra_refinement_errors": 0,
    }})

    screened = scoring.screening(rows)
    assert screened["passed"] is not failed
    assert screened["new_failure_details"]["budget"] == screened["new_failures"] == (["miss"] if failed else [])


@pytest.mark.parametrize(
    "rows",
    [
        {"C": [], "U": [], "extra": []},
        {"C": [{"opaque_id": "x"}, {"opaque_id": "x"}], "U": [{"opaque_id": "x"}]},
        {"C": [{"opaque_id": "x"}], "U": [{"opaque_id": "x"}, {"opaque_id": "x"}]},
        {"C": [{"opaque_id": "x"}], "U": [{"opaque_id": "y"}]},
    ],
)
def test_screening_validates_arms_and_matching_unique_roster(rows):
    with pytest.raises(ValueError):
        scoring.screening(rows)
