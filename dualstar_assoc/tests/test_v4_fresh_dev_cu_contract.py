"""C/U exact-source checks, three-epoch eligibility, and paired analysis."""

from copy import deepcopy
import json

import pytest

import v4_fresh_dev_cu as cu


def _rows(gained=(), lost=(), both=()):
    return {arm: [{"opaque_id": f"S{i:04}", "n": n, "baseline_km": baseline,
                   "score": {"scene_exact": i in both or i in (gained if arm == "U" else lost)}}
                  for cell, (n, baseline) in enumerate(cu.STRATA)
                  for i in range(8 * cell, 8 * (cell + 1))]
            for arm in cu.ARMS}


def test_fresh_scoring_freezes_primary_and_separates_conditional():
    config = cu.configuration()
    primary, secondary = config["primary_k2"], config["conditional_k3"]
    assert primary["arms"] == secondary["arms"] == ["C", "U"]
    assert primary["noncandidate_predictions"] == "no_edges"
    assert [row["target_s"] for row in primary["selected_exposures"]] == [44, 76]
    assert [row["target_s"] for row in secondary["selected_exposures"]] == [44, 60, 76]
    assert primary["scene_denominator"] == "all_32_registered_families"
    assert not secondary["screening_gate_participation"] and secondary["empty_conditional_roster_is_allowed"]
    assert cu.configuration() == config


@pytest.mark.parametrize("gained,lost,both,net,interval,p", [
    ([], [], [0, 8], 0, [0, 0], 1.0),
    (list(range(32)), [], [], 32, [1, 1], 2 / 2**32),
    ([], list(range(32)), [], -32, [-1, -1], 2 / 2**32),
    ([2], [], [], 1, [0, 3/32], 1.0),
    ([2], [9], [], 0, [-3/32, 3/32], 1.0),
])
def test_stratified_empirical_difference_exact_paired(gained, lost, both, net, interval, p):
    rows = _rows(gained, lost, both)
    rows["U"].reverse()  # Pair by family, not by row position.
    result = cu.paired_uncertainty(rows)
    assert result["net_scene_exact_difference"] == net
    assert result["point_difference"] == net/32
    assert result["stratified_paired_bootstrap_95_percentile_difference"] == interval
    assert result["exact_two_sided_sign_test_p_descriptive"] == p
    assert (result["gained"], result["lost"], result["both_exact"], result["neither_exact"]) == (
        len(gained), len(lost), len(both), 32 - len(gained) - len(lost) - len(both))


@pytest.mark.parametrize("case", ["dropped", "duplicate", "sid", "different_cell", "imbalanced", "integer_score"])
def test_paired_statistics_require_complete_and_balanced_roster(case):
    rows = _rows()
    if case == "dropped":
        rows["C"].pop()
    elif case == "duplicate":
        rows["C"][-1] = rows["C"][0]
    elif case == "sid":
        rows["C"][0]["opaque_id"] = "not_shared"
    elif case == "different_cell":
        rows["C"][0]["baseline_km"] = 3.0
    elif case == "imbalanced":
        for arm in cu.ARMS:
            rows[arm][0]["baseline_km"] = 3.0
    else:
        rows["U"][0]["score"]["scene_exact"] = 0
    with pytest.raises(ValueError):
        cu.paired_uncertainty(rows)


def _eligibility(*, results=None, terminals=None, admits=True, middle=True):
    # The terminal and tracking receipt are verified upstream. Candidate values are not eligibility inputs.
    results = ({arm: {"tracking": {"opaque_id": "S0000"}, "prediction": arm} for arm in cu.ARMS}
               if results is None else results)
    terminals = ({"C": {"arm": "C", "status": "candidate"}, "U": {"arm": "U", "status": "solver_timeout"}}
                 if terminals is None else terminals)
    return cu.three_epoch_eligibility(results, "public-camera", "common-job",
                                    admitted=lambda *_: ("public-batch" if admits else None, {"admitted": admits}),
                                    middle_document=lambda *_: ({"middle": True} if middle else None,
                                                                 {"A": [] if middle else [0], "B": []}),
                                    terminals=terminals)


def test_k3_eligibility_depends_on_validated_public_tracking_and_middle_not_solver():
    assert _eligibility() == (True, "complete")
    assert _eligibility(admits=False) == (False, "two_epoch_admission_failed")
    assert _eligibility(middle=False) == (False, "missing_middle_observations")
    assert _eligibility(results={"C": {"tracking": {"id": 1}}, "U": {"tracking": {"id": 2}}}) == (
        False, "tracking_differs_between_arms")
    assert _eligibility(terminals={"C": {"arm": "C", "status": "candidate"},
                                  "U": {"arm": "U", "status": "wall_timeout"}}) == (
        False, "missing_validated_tracking")


@pytest.fixture
def _evidence(tmp_path, monkeypatch):
    log, exit_file, summary = [tmp_path / name for name in ("preflight.log", "preflight.log.exit", "summary.json")]
    monkeypatch.setattr(cu, "PREFLIGHT_LOG", log)
    monkeypatch.setattr(cu, "SMOKE_SUMMARY", summary)
    contract = {"experiment": cu.configuration(), "source_sha256": {"script": "same"}}
    log.write_text(f"{cu.PREFLIGHT_MARKER}\nexit_code=0\n", encoding="utf-8")
    exit_file.write_text("0\n", encoding="utf-8")
    data = {"passed": True, "truth_opened": False,
            "experiment_contract_sha256": cu.execution_contract_sha256(contract),
            "terminals": {f"{arm}/{sid}": {"status": status}
                          for arm in cu.ARMS for sid, status in cu.SMOKE_EXPECTED.items()}}
    summary.write_text(json.dumps(data), encoding="utf-8")
    return contract, log, exit_file, summary, data


def test_exact_source_and_terminal_preflight_binding(_evidence):
    contract, log, exit_file, summary, _ = _evidence
    assert cu.preflight_evidence(contract) == {
        "summary_sha256": cu.digest(summary), "screen_log_sha256": cu.digest(log),
        "screen_exit_sha256": cu.digest(exit_file), "experiment_contract_sha256": cu.execution_contract_sha256(contract),
    }
    changed = deepcopy(contract)
    changed["source_sha256"]["script"] = "changed"
    with pytest.raises(ValueError, match="frozen contract"):
        cu.preflight_evidence(changed)


@pytest.mark.parametrize("case", ["missing_file", "exit", "marker", "partial_roster", "extra_arm", "changed_state", "truth"])
def test_preflight_fails_closed(_evidence, case):
    contract, log, exit_file, summary, data = _evidence
    if case == "missing_file":
        exit_file.unlink()
    elif case == "exit":
        exit_file.write_text("1\n", encoding="utf-8")
    elif case == "marker":
        log.write_text("Incomplete\n", encoding="utf-8")
    else:
        arm_key = f"U/{next(iter(cu.SMOKE_EXPECTED))}"
        if case == "partial_roster":
            data["terminals"].pop(arm_key)
        elif case == "extra_arm":
            data["terminals"]["L/S1219"] = data["terminals"].pop(arm_key)
        elif case == "changed_state":
            data["terminals"][arm_key]["status"] = "solver_timeout"
        else:
            data["truth_opened"] = True
        summary.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        cu.preflight_evidence(contract)
