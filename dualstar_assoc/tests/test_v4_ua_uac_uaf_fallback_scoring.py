import run_v4_ua_uac_uaf_fallback_replication_scoring_20261202 as scoring


def test_adaptive_prediction_methods_match_the_frozen_arm_jobs():
    trial = scoring.trial

    uac_method, uac_inner = trial._prediction_method_expectations("UAC")
    uac_job = trial.adaptive_worker.job_config("UAC")
    assert uac_method == uac_job["solver"]["method"]
    assert uac_method == trial.adaptive_worker.adaptive_worker.METHOD
    assert uac_inner == trial.adaptive_worker.adaptive.METHOD

    uaf_method, uaf_inner = trial._prediction_method_expectations("UAF")
    uaf_job = trial.adaptive_worker.job_config("UAF")
    assert uaf_method == uaf_job["solver"]["method"]
    assert uaf_method == trial.adaptive_worker.METHOD
    assert uaf_inner == trial.adaptive_worker.fallback.VERSION


def _fixture(monkeypatch):
    trial = scoring.trial
    scenes = [
        {"opaque_id": f"S{ordinal:04d}", "n": n, "index": i, "baseline_km": baseline}
        for ordinal, (n, i, baseline) in enumerate(trial.SLOTS)
    ]
    anchors = {scene["opaque_id"]: f"tracking-{scene['opaque_id']}" for scene in scenes}
    rows = {arm: [] for arm in scoring.ARMS}
    for ordinal, scene in enumerate(scenes):
        sid = scene["opaque_id"]
        for arm in scoring.ARMS:
            exact = arm == "UAF" and ordinal in (0, 1)
            tp = 6 if exact else 4
            rows[arm].append({
                **scene,
                "terminal": "candidate",
                "reason_codes": [],
                "score": {"scene_exact": exact, "edges": {"TP": tp, "FP": 0, "FN": 6 - tp},
                          "losses": {}},
                "mapping_scope": "full_common_set",
                "complete_shortlist": True,
                "covers_truth": True,
                "candidate_append_state": None,
                "refinement_errors": 0,
                "admitted": True,
                "tracking_sha256": anchors[sid],
                "public_prefit_sha256": f"prefit-{sid}",
                "admission_sha256": f"admission-{sid}",
                "commit_wall_s": 1.0,
                "affine_wall_s": 0.1,
                "baseline_solver_wall_s": 1.0 if arm != "UA" else None,
                "continuation_wall_s": 1.0 if arm != "UA" else None,
                "baseline_candidate_pool_complete": True if arm != "UA" else None,
                "continuation_candidate_coverage_complete": True if arm != "UA" else None,
                "continuation_candidate_pool_size": 4 if arm != "UA" else None,
                "continuation_output_pool_size": 4 if arm != "UA" else None,
                "continuation_pool_preserved": True if arm == "UAF" else None,
                "continuation_infeasible_baseline_fallbacks": 0,
                "continuation_infeasible_replay_mappings": [],
                "continuation_eliminated_mappings": [],
                "continuation_fallback_mappings": [],
                "continuation_outcomes": {},
                "continuations_started": 0,
                "continuations_accepted": 0,
                "continuations_rejected": 0,
                "continuations_unattempted_budget": 0,
                "continuations_numeric_errors": 0,
                "continuations_deadline": 0,
                "continuations_converged_infeasible": 0,
                "continuation_budget_exhausted": False,
            })

    def table(arm_rows):
        return {
            "scene_exact": sum(row["score"]["scene_exact"] for row in arm_rows),
            "edges": {key: sum(row["score"]["edges"][key] for row in arm_rows)
                      for key in ("TP", "FP", "FN")},
        }

    monkeypatch.setattr(scoring.base, "_table", table)
    gate = {
        "commit_wall_limit_s": 10.0,
        "affine_wall_limit_s": 2.0,
        "minimum_exact_scene_gain": 2,
        "maximum_fp_increase": 0,
        "minimum_net_tp_gain": 1,
        "maximum_new_runtime_or_numeric_failures": 0,
        "same_public_input_and_prefit_detection_required": True,
        "decisions": {"pass": "RETAIN_UAF_FOR_FURTHER_SYNTHETIC_DEVELOPMENT",
                      "fail": "STOP_UAF_FALLBACK"},
    }
    return rows, anchors, gate, scenes


def test_three_arm_gate_passes_only_for_preregistered_uaf_gains(monkeypatch):
    rows, anchors, gate, scenes = _fixture(monkeypatch)

    tables, paired = scoring.reduce_scores(rows, anchors, gate, scenes)

    assert paired["decision"] == "RETAIN_UAF_FOR_FURTHER_SYNTHETIC_DEVELOPMENT"
    assert paired["contrasts"]["UA_to_UAF"]["net_exact_gain"] == 2
    assert paired["contrasts"]["UA_to_UAF"]["tp_difference"] == 4
    assert paired["contrasts"]["UA_to_UAF"]["fp_difference"] == 0
    assert paired["contrasts"]["UAC_to_UAF"]["descriptive_only"] is True
    assert set(tables) == {"UA", "UAC", "UAF"}


def test_three_arm_gate_stops_on_exact_scene_loss_or_false_positive_increase(monkeypatch):
    rows, anchors, gate, scenes = _fixture(monkeypatch)
    rows["UA"][2]["score"]["scene_exact"] = True
    rows["UA"][2]["score"]["edges"] = {"TP": 6, "FP": 0, "FN": 0}
    rows["UAF"][2]["score"]["edges"] = {"TP": 4, "FP": 1, "FN": 2}

    _, paired = scoring.reduce_scores(rows, anchors, gate, scenes)

    assert paired["decision"] == "STOP_UAF_FALLBACK"
    assert "previously_exact_scene_lost" in paired["contrasts"]["UA_to_UAF"]["stop_reasons"]
    assert "false_positive_increase" in paired["contrasts"]["UA_to_UAF"]["stop_reasons"]


def test_uaf_cannot_hide_or_clear_a_uac_continuation_timeout(monkeypatch):
    rows, anchors, gate, scenes = _fixture(monkeypatch)
    for arm in ("UAC", "UAF"):
        row = rows[arm][0]
        row["continuation_budget_exhausted"] = True
        row["continuations_deadline"] = 1
        row["reason_codes"] = ["CONTINUATION_BUDGET_EXHAUSTED"]

    _, paired = scoring.reduce_scores(rows, anchors, gate, scenes)

    assert paired["decision"] == "STOP_UAF_FALLBACK"
    assert "S0000" in paired["contrasts"]["UA_to_UAF"]["new_continuation_runtime_or_numeric_failures"]
    assert not paired["contrasts"]["UA_to_UAF"]["uaf_uac_continuation_failure_status_changed"]

    rows["UAF"][0]["continuation_budget_exhausted"] = False
    rows["UAF"][0]["continuations_deadline"] = 0
    _, paired = scoring.reduce_scores(rows, anchors, gate, scenes)
    assert "S0000" in paired["contrasts"]["UA_to_UAF"]["uaf_uac_continuation_failure_status_changed"]
