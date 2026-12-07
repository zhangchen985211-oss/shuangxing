from collections import Counter
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/20261130_abstract_2d_holdout_v1"
SOURCE = ROOT / "scripts/abstract_2d_holdout_probe_20261130.py"
spec = importlib.util.spec_from_file_location("abstract_2d_holdout_probe", SOURCE)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def load(name):
    return json.loads((RUN / f"{name}.json").read_text(encoding="utf-8"))


def test_holdout_cannot_change_candidate_models():
    case = load("public")["cases"][0]
    full = probe.predict_case(case["fit"], case["discovery"], case["holdout"])
    empty = probe.predict_case(case["fit"], case["discovery"], [])
    models = lambda r: [(c["candidate"], c["step"]) for c in r["candidates"]]
    assert len(models(full)) == 2
    assert models(full) == models(empty)
    assert full["decisions"]["fit_only"] == empty["decisions"]["fit_only"] is None
    assert full["decisions"]["held_out_support"] is not None
    assert empty["decisions"]["held_out_support"] is None


def test_point_order_cannot_resolve_ambiguity():
    public = load("public")
    reversed_cases = [{**case, **{k: list(reversed(case[k])) for k in ("fit", "discovery", "holdout")}}
                      for case in reversed(public["cases"])]
    assert probe.predict(public) == probe.predict({"cases": reversed_cases})


def test_holdout_refuses_wrong_epoch():
    case = load("public")["cases"][0]
    with pytest.raises(ValueError, match="registered epochs"):
        probe.predict_case(case["fit"], case["discovery"], case["discovery"])


@pytest.mark.parametrize("case_id,hits", [("Q03", [1, 2]), ("Q07", [3, 3]), ("Q10", [1]),
                                          ("Q11", [0]), ("Q15", []), ("Q17", [])])
def test_frozen_support_and_missingness(case_id, hits):
    case = probe.index(load("public")["cases"])[case_id]
    row = probe.predict_case(case["fit"], case["discovery"], case["holdout"])
    assert [len(c["hit_epochs"]) for c in row["candidates"]] == hits
    assert (row["decisions"]["held_out_support"] is not None) == (case_id == "Q03")


def test_public_twins_are_equal_without_oracle():
    predictions = load("predictions")["cases"]
    public, truth = (probe.index(load(k)["cases"]) for k in ("public", "truth"))
    for a, b in [("Q05", "Q06"), ("Q08", "Q09"), ("Q11", "Q12")]:
        assert {k: v for k, v in public[a].items() if k != "id"} == {
            k: v for k, v in public[b].items() if k != "id"}
        assert truth[a]["continuation"] != truth[b]["continuation"]
        assert predictions[a] == predictions[b]
    assert predictions["Q05"]["decisions"]["held_out_support"] is not None
    assert all(p["decisions"]["held_out_keep_no_link"] is None for p in predictions.values())


def test_rescore_aggregate_and_paired_errors_separately():
    truth = {r["id"]: r["continuation"] for r in load("truth")["cases"]}
    decisions = {i: p["decisions"] for i, p in load("predictions")["cases"].items()}
    score = load("result")
    assert (score["n_cases"], score["n_public_inputs"], score["n_positive_cases"]) == (18, 15, 14)
    false_cases = {}
    for arm in ("fit_only", "held_out_support", "held_out_keep_no_link"):
        tally = Counter()
        false_cases[arm] = set()
        for i, row in decisions.items():
            accepted = row[arm] is not None
            matched = accepted and row[arm] == truth[i]
            tally["linked_correctly"] += matched
            tally["linked_incorrectly"] += accepted and not matched
            tally["abstained"] += not accepted
            if accepted and not matched:
                false_cases[arm].add(i)
        measured = score["totals"][arm]
        assert tuple(tally[k] for k in ("linked_correctly", "linked_incorrectly", "abstained")) == (
            measured["correct_link"], measured["false_link"] + measured["wrong_identity"],
            measured["abstain_positive"] + measured["abstain_negative"])
    assert false_cases == {"fit_only": {"Q12", "Q16"}, "held_out_support": {"Q06", "Q13"},
                           "held_out_keep_no_link": set()}
    assert score["verdict"] == "STOP_2D_HOLDOUT_LINK_GATE"
    assert not any(r["passes"] for r in score["gate_review"].values())


def test_blind_cli_reproduces_prediction_without_truth_file(tmp_path):
    for path in (SOURCE, RUN / "registration.json", RUN / "public.json"):
        shutil.copyfile(path, tmp_path / path.name)
    result = subprocess.check_output([sys.executable, "-I", "-B", SOURCE.name, "predict",
                                      "registration.json", "public.json"], cwd=tmp_path)
    assert result == (RUN / "predictions.json").read_bytes()


def score_cmd(*, public=None, prediction=None, truth=None):
    return [sys.executable, "-I", "-B", SOURCE, "score", RUN / "registration.json",
            public or RUN / "public.json", prediction or RUN / "predictions.json",
            RUN / "prediction_lock.json", truth or RUN / "truth.json"]


def test_fresh_scoring_reproduces_locked_result():
    result = subprocess.check_output(score_cmd())
    assert result == (RUN / "result.json").read_bytes() == (RUN / "replay.json").read_bytes()


@pytest.mark.parametrize("arg,filename,error", [
    ("public", "public.json", b"differ from registration"),
    ("prediction", "predictions.json", b"differ from the lock"),
    ("truth", "truth.json", b"differ from registration"),
])
def test_scoring_rejects_changed_registered_bytes(tmp_path, arg, filename, error):
    changed = tmp_path / filename
    changed.write_bytes((RUN / filename).read_bytes() + b"\n")
    proc = subprocess.run(score_cmd(**{arg: changed}), capture_output=True)
    assert proc.returncode != 0 and error in proc.stderr
