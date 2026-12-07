"""Score frozen ranking/seed arms using only the pinned train/control labels."""

import argparse
from collections import Counter
import math
from statistics import median

import numpy as np

from dualstar.baselines.g0_v4_rank import ARMS
from dualstar.evaluation.v4_candidate_metrics import _edges, _evaluable_prediction, _ratio
from dualstar.geometry.essential import essential_from_pose
from dualstar.geometry.objective_v2 import objective_v2
from dualstar.geometry.refinement import check_positive_depth
from dualstar.io.v4_candidate import admit_candidate
from evaluate_v4_candidate_train import _aggregate, _preflight
from run_v4_rank_train import BASE_EVAL_SHA, BASE_LOCK_SHA, BASE_REG, BASE_REG_SHA, BASE_RUN, EVAL_NAME, paths, verify_stage
from v4_candidate_artifacts import LOCK_NAME, digest, load, require, write


def _labels(case, row):
    require(row["opaque_id"] == case["sid"] and row["design_n"] == case["design_n"] and row["admitted"] == case["admitted"]
            and row["selected_exposures"] == case["pairs"] and row["terminal"] == case["terminal"]
            and row["window"] == "defined", "Baseline label receipt differs from frozen inputs")
    stable = {}
    for side in ("A", "B"):
        public = {r["track_id"]: r["stable"] for r in case["tracks"][side]}
        labels = row["tracks"][side]
        require(public == {r["track_id"]: r["front_end_stable"] for r in labels}, "Frozen track labels differ")
        stable[side] = {r["track_id"]: r["stable_id"] for r in labels if r["front_end_stable"] and r["stable_id"] is not None}
    return stable


def _correct_columns(batch, stable, common):
    a = [stable["A"].get(i) for i in batch.ids_a]
    b = [stable["B"].get(i) for i in batch.ids_b]
    require(len(a) == len(set(a)) == len(set(b)) and set(a) == set(b) <= common,
            "No full stable identity mapping on a frozen admitted batch")
    return tuple(b.index(i) for i in a)


def _score_edges(case, label_row, stable):
    common = set(label_row["common_ids"])
    historical = set(label_row["historical_common_ids"])
    pred, admitted = case["pred"], case["admitted"]
    edges, present = _evaluable_prediction(pred, admitted)
    tp_ids, invalid, details = _edges(edges, stable, common, case["frozen_ids"])
    tp, fp, fn = len(tp_ids), len(edges) - len(tp_ids), len(common) - len(tp_ids)
    shared = common & set(stable["A"].values()) & set(stable["B"].values())
    passed = len(shared) if admitted else 0
    tp_hist = len(historical & tp_ids)
    return {"window": "defined", "common_ids": sorted(common), "historical_common_ids": sorted(historical),
            "scene_exact": bool(common and present and not invalid and fn == fp == 0), "empty_common_set": not common,
            "prediction_present": present, "admitted": admitted, "declared_edges": len(edges),
            "edges": {"TP": tp, "FP": fp, "FN": fn, "precision": _ratio(tp, tp + fp), "recall": _ratio(tp, tp + fn),
                      "TP_hist": tp_hist, "recall_hist": _ratio(tp_hist, len(historical)), "mapping_invalid": invalid, "details": details},
            "losses": {"front_end": len(common) - len(shared), "admission": len(shared) - passed,
                       "association_misses": passed - tp, "extra_edges": fp}}


def _check_prediction(pred, batch, cfg):
    """Check the ranking/refinement trace and replay physical pose witnesses."""
    d = pred["diagnostics"]
    n = len(batch.ids_a)
    total = math.factorial(n)
    beam = [(r["rank_J"], tuple(r["mapping_columns"])) for r in d["ranked_beam"]]
    columns = [p for _, p in beam]
    started, completed = d["mappings_started"], d["mappings_completed"]
    require(d["mappings_possible"] == total and 0 <= d["mappings_ranked"] <= total
            and len(beam) == (min(cfg["beam_width"], total) if d["rank_wall_s"] is not None else 0)
            and (not beam or d["mappings_ranked"] == total) and beam == sorted(beam)
            and all(math.isfinite(j) and j >= 0 and sorted(p) == list(range(n)) for j, p in beam)
            and len(set(columns)) == len(columns) and 0 <= completed <= started <= len(beam)
            and started - completed <= 1, "Invalid ranking trace")
    seeds = d["mapping_seeds"]
    require(completed <= len(seeds) <= started
            and [(r["rank_J"], tuple(r["mapping_columns"])) for r in seeds] == beam[:len(seeds)]
            and all(0 <= r["five_point_subsets"] == len(r["subset_indices"]) == cfg["five_point_subsets"] for r in seeds)
            and 0 <= d["refinement_errors"] <= d["refinement_attempts"] <= started * cfg["refine_seeds"], "Invalid refinement trace")
    require((d["last_phase"] == "complete") == (not d["timed_out"])
            and (d["timed_out"] or completed == cfg["beam_width"])
            and d["timed_out"] == ("SOLVER_TIMEOUT" in pred["reason_codes"]), "Invalid deadline trace")
    candidates = d["candidates"]
    fits = {tuple(r["mapping_columns"]): r for r in candidates}
    order = [(r["J"], r["mapping_columns"]) for r in candidates]
    require(len(fits) == len(candidates) == d["feasible_mappings"] and fits.keys() <= set(columns[:completed])
            and order == sorted(order), "Invalid retained candidates")
    for p, r in fits.items():
        obs = batch.observations(p)
        pose = r["pose"]
        R, t = np.asarray(pose["R"]), np.asarray(pose["t"])
        value = objective_v2(essential_from_pose(R, t), obs)
        positive, *_ = check_positive_depth(R, t, obs)
        require(positive and math.isclose(value.J, r["J"], abs_tol=1e-12, rel_tol=1e-12), "Retained pose witness differs")
    if candidates:
        best = candidates[0]
        edges = [[i, batch.ids_b[j]] for i, j in zip(batch.ids_a, best["mapping_columns"], strict=True)]
        require(pred["state"] == "candidate_only" and pred["predicted_mapping"] == edges
                and all(pred[k] == best[k] for k in ("J", "q", "pose")), "Prediction does not match winning witness")
    else:
        require(pred["state"] == "undetermined" and not pred["predicted_mapping"] and pred["J"] is None, "Invalid undetermined prediction")
    return beam, fits


def _ranking(pred, batch, correct, cfg):
    if pred is None:
        return {"fate": "not_executed", "rank": None, "correct_positive_depth": False, "correct_selected": False}
    beam, fits = _check_prediction(pred, batch, cfg)
    d = pred["diagnostics"]
    rank = next((i for i, (_, p) in enumerate(beam, 1) if p == correct), None)
    winner = bool(fits and next(iter(fits)) == correct)
    positive = correct in fits
    if rank is None:
        fate = "outside_beam" if beam else "ranking_incomplete"
    elif rank > d["mappings_started"]:
        fate = "refinement_not_started"
    elif rank > d["mappings_completed"]:
        fate = "refinement_interrupted"
    else:
        fate = "selected" if winner else "positive_depth_not_selected" if positive else "no_positive_depth_candidate"
    return {"fate": fate, "rank": rank, "correct_positive_depth": positive, "correct_selected": winner,
            "correct_rank_J": beam[rank - 1][0] if rank else None,
            "correct_pose_J": fits[correct]["J"] if positive else None, "winner_J": pred["J"], "timed_out": d["timed_out"],
            "feasible_mappings": d["feasible_mappings"], "rank_wall_s": d["rank_wall_s"], "solver_wall_s": pred["elapsed_s"],
            "mappings_ranked": d["mappings_ranked"], "mappings_refined": d["mappings_completed"],
            "five_point_subsets_tried": sum(s["five_point_subsets"] for s in d["mapping_seeds"]),
            "refinement_attempts": d["refinement_attempts"], "worker_peak_rss_kib": pred["worker_peak_rss_kib"]}


def _linear_replay(old, new):
    if old is None or new is None:
        return old is new
    timing = {"elapsed_s", "worker_peak_rss_kib"}
    new_diag = {k: v for k, v in new["diagnostics"].items() if k not in {"rank_wall_s", "ranked_beam"}}
    new_diag["mapping_seeds"] = [{k: v for k, v in r.items() if k != "subset_indices"} for r in new_diag["mapping_seeds"]]
    return ({k: v for k, v in old.items() if k not in timing} == {**{k: v for k, v in new.items() if k not in timing},
                                                               "diagnostics": new_diag})


def _summary(rows):
    search = [r["correct_mapping_search"] for r in rows if r["correct_mapping_search"] is not None]
    solver = [s["solver_wall_s"] for s in search if "solver_wall_s" in s]
    rank = [s["rank_wall_s"] for s in search if s.get("rank_wall_s") is not None]
    count = sum(s["rank"] is not None for s in search)
    return {**_aggregate(rows), "correct_mapping_denominator": len(search), "correct_in_beam": count,
            "recall_at_32": _ratio(count, len(search)), "correct_positive_depth": sum(s["correct_positive_depth"] for s in search),
            "correct_anonymous_mapping": sum(s["correct_selected"] for s in search), "fates": dict(Counter(s["fate"] for s in search)),
            "solver_timeouts": sum(s.get("timed_out", False) for s in search),
            "worker_failures": sum(r["terminal"]["status"] != "complete" for r in rows),
            "timing": {"median_solver_s": median(solver) if solver else None, "max_solver_s": max(solver, default=None),
                       "median_rank_s": median(rank) if rank else None, "max_worker_s": max(r["terminal"]["host_wall_seconds"] for r in rows)}}


def _seed_gate(summaries, replayed, rule):
    if not replayed:
        return {"selected_arm": None, "reason": "linear_did_not_replay"}
    if any(s["worker_failures"] or s["solver_timeouts"] for s in summaries.values()):
        return {"selected_arm": None, "reason": "incomplete_rank_arms"}
    candidates = [a for a in ARMS[1:] if summaries[a]["correct_in_beam"] >= summaries["linear"]["correct_in_beam"]
                  + rule["minimum_gain_in_correct_beam_count"]]
    if not candidates:
        return {"selected_arm": None, "reason": "no_improvement_in_correct_beam_count"}
    s = summaries
    arm = min(candidates, key=lambda a: (-s[a]["correct_in_beam"], -s[a]["correct_anonymous_mapping"], s[a]["edges"]["FP"], ARMS.index(a)))
    if s[arm]["correct_in_beam"] == s[arm]["correct_anonymous_mapping"]:
        return {"selected_arm": None, "reason": "no_residual_in_beam_loss", "best_arm": arm}
    return {"selected_arm": arm, "reason": "improved_ranking_with_residual_in_beam_loss"}


def _seed_replay(control, trial):
    if control is None or trial is None:
        return {"beam_identical": control is trial, "control_subset_prefix_preserved": control is trial}
    old, new = (p["diagnostics"] for p in (control, trial))
    prefix_ok = len(old["mapping_seeds"]) == len(new["mapping_seeds"]) and all(
        b["subset_indices"][:1] == a["subset_indices"] for a, b in zip(old["mapping_seeds"], new["mapping_seeds"], strict=True))
    return {"beam_identical": old["ranked_beam"] == new["ranked_beam"], "control_subset_prefix_preserved": prefix_ok}


def evaluate(stage, reg_path, run):
    reg, _ = verify_stage(reg_path, run)
    lock_sha = digest(run / LOCK_NAME)
    require(reg["stage"] == stage and set(reg["arms"]) == (set(ARMS) if stage == "rank" else {"subsets4"}), "Wrong ablation stage")
    base, baseline = _preflight(BASE_REG, BASE_RUN)
    require(digest(BASE_REG) == BASE_REG_SHA and digest(BASE_RUN / LOCK_NAME) == BASE_LOCK_SHA
            and reg["roster"] == base["roster"], "Baseline snapshot differs")
    public = {arm: _preflight(reg_path, run / arm)[1] for arm in reg["arms"]}
    configs = dict(reg["arms"])
    if stage == "seeds":
        control_arm = reg["seed_parent"]["control_arm"]
        rank_reg, rank_run = paths("rank")
        rank, rank_lock = verify_stage(rank_reg, rank_run)
        require(rank_lock["arm_locks"][control_arm] == reg["seed_parent"]["control_prediction_lock_sha256"], "Seed control differs")
        public["subsets1"] = _preflight(rank_reg, rank_run / control_arm)[1]
        configs["subsets1"] = rank["arms"][control_arm]
    source = BASE_RUN / EVAL_NAME
    require(digest(source) == reg["evaluation_source_sha256"] == BASE_EVAL_SHA, "Frozen labels are not the pinned training receipt")
    labels = load(source)
    require(labels["status"] == "scored_train_only_development" and labels["prediction_lock_sha256"] == BASE_LOCK_SHA
            and labels["eval_protocol_sha256"] == reg["eval_protocol_sha256"] and labels["sequence_denominator"] == len(reg["roster"]),
            "Frozen label receipt binding differs")
    rows, replay = {arm: [] for arm in public}, []
    for i, (case, label) in enumerate(zip(baseline, labels["sequences"], strict=True)):
        sid = case["sid"]
        stable = _labels(case, label)
        require(all(label[k] == v for k, v in _score_edges(case, label, stable).items()), "Frozen baseline score did not replay")
        batch, decision = admit_candidate(load(BASE_RUN / "scenes" / sid / "raw_view.json"), scene_id=sid,
                                          tracking_sha256=reg["inputs"][sid]["tracking_sha256"])
        require(decision == case["admission"]["decision"], "Frozen baseline admission did not replay")
        correct = _correct_columns(batch, stable, set(label["common_ids"])) if batch is not None else None
        for arm, cases in public.items():
            current = cases[i]
            require(current["sid"] == sid and all(current[k] == case[k] for k in ("pairs", "frozen_ids", "front_end_handoff"))
                    and (not current["admission"] or current["admission"]["decision"] == decision), "Arm changed the public input")
            pred = current["pred"]
            cfg = configs[arm]["configuration"]["solver"]
            score = _score_edges(current, label, stable)
            rows[arm].append({"opaque_id": sid, "design_n": case["design_n"], "selected_exposures": case["pairs"],
                              "terminal": current["terminal"], "primary_reason": next(iter(current["reasons"]), None),
                              "front_end_handoff": current["front_end_handoff"], **score,
                              "correct_mapping_columns": list(correct) if correct is not None else None,
                              "correct_mapping_search": _ranking(pred, batch, correct, cfg) if correct is not None else None})
        if stage == "rank":
            linear = public["linear"][i]
            replay.append({"opaque_id": sid, "identical": _linear_replay(case["pred"], linear["pred"])
                           and case["terminal"]["status"] == linear["terminal"]["status"] and case["admitted"] == linear["admitted"]})
        else:
            replay.append({"opaque_id": sid, **_seed_replay(public["subsets1"][i]["pred"], public["subsets4"][i]["pred"])})
    summaries = {arm: _summary(r) for arm, r in rows.items()}
    if stage == "rank":
        replayed = all(r["identical"] for r in replay)
        extra = {"linear_replayed": replayed, "seed_gate": _seed_gate(summaries, replayed, reg["seed_rule"])}
    else:
        extra = {"control_arm": control_arm,
                 "paired_beam_and_seed_prefix_verified": not any(s["worker_failures"] or s["solver_timeouts"] for s in summaries.values())
                 and all(r["beam_identical"] and r["control_subset_prefix_preserved"] for r in replay)}
    require(digest(run / LOCK_NAME) == lock_sha and digest(source) == BASE_EVAL_SHA, "Artifacts changed during evaluation")
    verify_stage(reg_path, run)
    return {"status": f"scored_train_only_{'rank' if stage == 'rank' else 'seed'}_ablation", "sequence_denominator": len(baseline),
            "prediction_lock_sha256": lock_sha, "label_receipt_sha256": BASE_EVAL_SHA, "roster": reg["roster"],
            "scope": {"truth_npz_accessed": False, "front_end_rerun": False, "validation_or_test_accessed": False,
                      "confirmation_policy": "candidate_only", "cold_e2e_validated": False},
            "summaries": summaries, "sequences": rows, "control_replay": replay, **extra}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("rank", "seeds"))
    args = parser.parse_args()
    reg, run = paths(args.stage)
    output = run / EVAL_NAME
    require(not output.exists(), "Evaluation receipt already exists")
    result = evaluate(args.stage, reg, run)
    write(output, result)
    print(result["status"], {arm: (s["correct_in_beam"], s["correct_anonymous_mapping"], s["edges"])
          for arm, s in result["summaries"].items()}, result.get("seed_gate", result.get("paired_beam_and_seed_prefix_verified")))


if __name__ == "__main__":
    main()
