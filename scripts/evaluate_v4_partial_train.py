"""Read-only scoring replay, with labels opened only after the trial lock verifies."""

import argparse
from collections import Counter
from statistics import median

from dualstar.baselines.v4_partial_unknown import WALL_S
from dualstar.evaluation.v4_candidate_metrics import _ratio, evaluation_configuration
from dualstar.io.v4_partial_candidate import admit_partial
from evaluate_v4_candidate_train import _preflight
from evaluate_v4_rank_train import _labels, _score_edges
from run_v4_partial_train import (BASE_LOCK_SHA, BASE_REG, BASE_RUN, COMPARISON, EVAL_INPUTS, METHOD, PROTOCOL,
                                  RANK_REG, RANK_RUN, REG, ROOT, RUN, WORKER_TIMEOUT_S, verify_run)
from v4_candidate_artifacts import LOCK_NAME, digest, load, require, write

EVAL_NAME = "evaluation.json"
ERRORS = (OSError, EOFError, ValueError, KeyError, TypeError, IndexError, AttributeError, ArithmeticError)


def _same_score(record, calculated):
    return all(record[k] == v for k, v in calculated.items())


def _open_control_receipts(reg):
    """Only called after all trial public files and terminal replays verify."""
    require(reg["evaluation_only_inputs"] == EVAL_INPUTS and reg["comparison"] == COMPARISON
            and reg["eval_protocol_sha256"] == digest(PROTOCOL) and load(PROTOCOL) == evaluation_configuration(),
            "Comparison or scoring protocol differs")
    base, original = _preflight(BASE_REG, BASE_RUN)
    rank, primary = _preflight(RANK_REG, RANK_RUN / "norm_r2")
    require(base["roster"] == rank["roster"] == reg["roster"] and rank["arms"]["norm_r2"]["subsets"] == 1,
            "Control batches differ from the registered roster or arm")
    frozen = {}
    for name, spec in EVAL_INPUTS.items():
        path = ROOT / spec["path"]
        require(digest(path) == spec["sha256"], f"Pinned score/label receipt differs: {name}")
        frozen[name] = load(path)
    labels, bench = frozen["labels"], frozen["norm_r2"]
    require(labels["status"] == "scored_train_only_development" and labels["prediction_lock_sha256"] == BASE_LOCK_SHA
            and labels["eval_protocol_sha256"] == reg["eval_protocol_sha256"]
            and bench["status"] == "scored_train_only_rank_ablation" and bench["prediction_lock_sha256"] == digest(RANK_RUN / LOCK_NAME)
            and bench["label_receipt_sha256"] == EVAL_INPUTS["labels"]["sha256"] and bench["roster"] == reg["roster"]
            and labels["sequence_denominator"] == bench["sequence_denominator"] == len(reg["roster"]), "Frozen score binding differs")
    comparison = {}
    for g0, control, label, norm in zip(original, primary, labels["sequences"], bench["sequences"]["norm_r2"], strict=True):
        sid = g0["sid"]
        require(sid == control["sid"] == norm["opaque_id"] and all(g0[k] == control[k] for k in (
                    "admitted", "pairs", "frozen_ids", "front_end_handoff")) and norm["selected_exposures"] == g0["pairs"],
                "Primary control used a different public window, track roster or stratum")
        stable = _labels(g0, label)
        g0score, normscore = (_score_edges(case, label, stable) for case in (g0, control))
        require(_same_score(label, g0score) and _same_score(norm, normscore), "Frozen controls did not replay under original labels")
        timings = {name: {"solver_s": case["pred"]["elapsed_s"] if case["pred"] else None,
                          "worker_wall_s": case["terminal"]["host_wall_seconds"]}
                   for name, case in (("g0", g0), ("norm_r2", control))}
        comparison[sid] = {"g0_case": g0, "label": label, "stable": stable, "g0": g0score, "norm_r2": normscore,
                           "control_timing": timings}
    require(list(comparison) == reg["roster"], "Control score roster differs")
    return comparison


def _score_trial(case, label, stable, public_edges):
    """Preserve the frozen scorer; split FN using only the pre-search graph."""
    score = _score_edges(case, label, stable)
    common = set(score["common_ids"])
    g = common & set(stable["A"].values()) & set(stable["B"].values())
    require(case["admitted"] or not public_edges, "Refused scene cannot have a public graph")
    eligible = {stable["A"][a] for a, b in public_edges if a in stable["A"]
                and stable["A"][a] in common and stable["A"][a] == stable["B"].get(b)}
    tp = {r["target_id"] for r in score["edges"]["details"] if r["target_id"] is not None}
    require(tp <= eligible <= g <= common and len(tp) == score["edges"]["TP"], "TP_ids ⊆ G_eligible ⊆ G ⊆ C failed")
    losses = {"front_end": len(common - g), "admission": len(g - eligible), "association_misses": len(eligible - tp),
              "extra_edges": score["edges"]["FP"]}
    require(sum(losses[k] for k in ("front_end", "admission", "association_misses")) == score["edges"]["FN"], "Lost FN in edge diagnosis")
    score["losses"] = losses  # Only the new method's separate diagnostic, not the frozen rating protocol.
    return {**score, "sets": {"C": sorted(common), "G": sorted(g), "G_eligible": sorted(eligible), "TP_ids": sorted(tp)}}


def _summary(rows, arm):
    values = [row[arm] for row in rows]
    sums = {k: sum(v["edges"][k] for v in values) for k in ("TP", "FP", "FN", "TP_hist")}
    common = sum(len(v["common_ids"]) for v in values)
    require(sums["TP"] + sums["FN"] == common, "Wrong common-ID denominator")
    historical = sum(len(v["historical_common_ids"]) for v in values)
    return {"scenes": len(values), "admitted": sum(v["admitted"] for v in values), "predicted": sum(v["prediction_present"] for v in values),
            "scene_exact": sum(v["scene_exact"] for v in values), "common_ids": common, "historical_common_ids": historical,
            **sums, "precision": _ratio(sums["TP"], sums["TP"] + sums["FP"]), "recall": _ratio(sums["TP"], common),
            "recall_hist": _ratio(sums["TP_hist"], historical),
            "losses": {k: sum(v["losses"][k] for v in values) for k in ("front_end", "admission", "association_misses", "extra_edges")}}


def _summaries(rows):
    groups = {"all": rows, "original_refused": [row for row in rows if not row["original_admitted"]],
              "original_admitted": [row for row in rows if row["original_admitted"]]}
    result = {name: {arm: _summary(group, arm) for arm in ("trial", "norm_r2", "g0")} for name, group in groups.items()}
    for name, arms in result.items():
        require(len({(s["scenes"], s["common_ids"], s["historical_common_ids"]) for s in arms.values()}) == 1,
                f"Changed denominator: {name}")
    return result


def _gate(summaries, rows):
    refused, admitted = (summaries[k] for k in ("original_refused", "original_admitted"))
    r, a, c = refused["trial"], admitted["trial"], admitted["norm_r2"]
    checks = {"refused_added_tp": r["TP"] > refused["norm_r2"]["TP"], "refused_tp_gt_fp": r["TP"] > r["FP"],
              "admitted_tp_not_lower": a["TP"] >= c["TP"], "admitted_exact_not_lower": a["scene_exact"] >= c["scene_exact"],
              "admitted_fp_not_higher": a["FP"] <= c["FP"],
              "isolation_all_verified": all(row["terminal"]["isolation_verified"] for row in rows),
              "resources_all_verified": all(row["terminal"]["resource_verified"] for row in rows),
              "no_worker_errors_or_timeouts": all(row["terminal"]["status"] == "complete" for row in rows),
              "no_solver_timeouts": all(row["terminal"]["solver_timed_out"] is False for row in rows),
              "worker_wall_within_limit": all(row["timing"]["worker_wall_s"] <= WORKER_TIMEOUT_S for row in rows),
              "solver_wall_within_limit": all(row["timing"]["solver_s"] is None or row["timing"]["solver_s"] <= WALL_S for row in rows)}
    return {"passed": all(checks.values()), "checks": checks, "failed_checks": [key for key, ok in checks.items() if not ok],
            "disposition": "development_gate_passed_not_a_release_gate" if all(checks.values()) else "archive_stop_no_tuning_or_expansion"}


def _timing(rows):
    data = {"scope": "frozen_public_view_reuse", "cold_e2e_validated": False}
    for k in ("solver_s", "worker_wall_s", "public_receipt_replay_s", "peak_rss_kib"):
        vals = [row["timing"][k] for row in rows if row["timing"][k] is not None]
        data[k] = {"count": len(vals), "median": median(vals) if vals else None, "max": max(vals, default=None)}
    data["controls"] = {}
    for arm in ("g0", "norm_r2"):
        columns = ((k, [row["control_timing"][arm][k] for row in rows if row["control_timing"][arm][k] is not None])
                   for k in ("solver_s", "worker_wall_s"))
        data["controls"][arm] = {k: {"count": len(v), "median": median(v) if v else None, "max": max(v, default=None)}
                                  for k, v in columns}
    return data


def _trial_row(sid, scene, labels, inputs):
    term = load(scene / "terminal.json")
    a_path, p_path = (scene / "payload" / f"{name}.json" for name in ("admission", "prediction"))
    a = load(a_path) if a_path.exists() else None
    p = load(p_path) if p_path.exists() else None
    # Public admission is known from the pinned input even if the worker died
    # before it could write a receipt. It is not inferred from any prediction.
    _, d = admit_partial(load(scene / "raw_view.json"), scene_id=sid, tracking_sha256=inputs["tracking_sha256"])
    base = labels["g0_case"]
    require(d["selected_exposures"] == base["pairs"], "Trial changed original exposure pairs")
    # Kernel-interrupted output is never a usable prediction. A committed
    # cooperative-deadline witness can be scored descriptively, but fails B.3.
    case = {**base, "admitted": d["admitted"], "pred": p if term["status"] == "complete" else None}
    trial = _score_trial(case, labels["label"], labels["stable"], d["public_edges"])
    search = None if p is None else {k: p[k] for k in ("termination", "seeds_total", "seeds_started", "seeds_completed",
                                                       "observed_rival_gap", "observed_ambiguity", "rejections")}
    if search is not None:
        search.update(completed_fraction=search["seeds_completed"] / search["seeds_total"],
                      five_point_attempts=sum(r["five_point_attempted"] for r in p["ledger"]),
                      roots_started=sum(r["roots_started"] for r in p["ledger"]),
                      branches_started=sum(r["branches_started"] for r in p["ledger"]))
    return {"opaque_id": sid, "design_n": base["design_n"], "selected_exposures": base["pairs"],
            "original_admitted": base["admitted"], "terminal": term, "public_admission": d, "search": search,
            "timing": {"solver_s": p["solver_s"] if p else None, "worker_wall_s": term["host_wall_seconds"],
                       "public_receipt_replay_s": term["public_receipt_replay_s"], "peak_rss_kib": (p or a or {}).get("peak_rss_kib")},
            "trial": trial, "norm_r2": labels["norm_r2"], "g0": labels["g0"], "control_timing": labels["control_timing"],
            "delta_vs_norm_r2": {**{k: trial["edges"][k] - labels["norm_r2"]["edges"][k] for k in ("TP", "FP", "FN")},
                                 "scene_exact": int(trial["scene_exact"]) - int(labels["norm_r2"]["scene_exact"])}}


def evaluate(reg_path, run):
    label_access, roster = False, []
    try:
        roster = load(reg_path)["roster"]
        reg, _ = verify_run(reg_path, run)
        lock_sha = digest(run / LOCK_NAME)
        require(all(load(run / "scenes" / sid / "terminal.json")["validation_error"] is None for sid in roster),
                "Public replay failed; evaluation labels not opened")
        label_access = True
        controls = _open_control_receipts(reg)
        rows = [_trial_row(sid, run / "scenes" / sid, controls[sid], reg["inputs"][sid]) for sid in roster]
        summaries = _summaries(rows)
        strong = summaries["all"]["norm_r2"]
        require(len(roster) == COMPARISON["scenes"] and strong["common_ids"] == COMPARISON["common_ids"]
                and strong["admitted"] == COMPARISON["original_admitted_scenes"]
                and strong["scenes"] - strong["admitted"] == COMPARISON["original_refused_scenes"], "Wrong frozen comparison denominator")
        require(_same_score(strong, COMPARISON["primary_score"]), "Primary control score differs")
        require(digest(run / LOCK_NAME) == lock_sha, "Prediction lock changed during scoring")
        verify_run(reg_path, run)
    except ERRORS as exc:
        return {"status": "invalid", "detail": str(exc), "scope": {"frozen_label_stage_entered": label_access, "truth_npz_accessed": False},
                "sequence_denominator": len(roster), "roster": roster, "sequences": [{"opaque_id": sid, "scene_exact": None} for sid in roster],
                "gate_B3": {"passed": False, "disposition": "archive_stop_no_tuning_or_expansion"}}
    return {"status": "scored_train_only_partial_comparison", "method": METHOD, "sequence_denominator": len(roster), "roster": roster,
            "prediction_lock_sha256": lock_sha, "registration_sha256": digest(reg_path), "eval_protocol_sha256": reg["eval_protocol_sha256"],
            "evaluation_only_inputs": EVAL_INPUTS, "scope": {"frozen_label_stage_entered": label_access, "truth_npz_accessed": False,
                "front_end_rerun": False, "calibration_or_holdout_accessed": False, "confirmation_policy": "candidate_only",
                "cold_e2e_validated": False}, "summaries": summaries, "gate_B3": _gate(summaries, rows),
            "terminal_dispositions": dict(Counter(r["terminal"]["disposition"] for r in rows)), "timing": _timing(rows), "sequences": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Read-only score replay; do not launch a solver or update files")
    args = parser.parse_args()
    output = RUN / EVAL_NAME
    require(output.exists() == args.verify, "Unexpected presence/absence of the one-time evaluation receipt")
    result = evaluate(REG, RUN)
    if args.verify:
        require(load(output) == result, "Scoring replay differs")
    else:
        write(output, result)
    print(result["status"], result.get("detail", result["gate_B3"]))
    raise SystemExit(result["status"] == "invalid")


if __name__ == "__main__":
    main()
