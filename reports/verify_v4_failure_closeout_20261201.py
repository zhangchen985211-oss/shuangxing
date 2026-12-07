"""Reconcile the saved V4 failure evidence. Read fixed receipts only; emit JSON to stdout."""

import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEST = "reports/20261120_v4_1_check_test_v1_test_receipt.json"
STRATA = "reports/v4_1_stratified_results_audit_20261122.json"
OLD = "runs/v4_c_ua_pair_v1"
DEV = "runs/20261201_v4_c_ua_independent_replication_v4"
COVERAGE = "runs/20261201_v4_c_ua_frontend_coverage_probe_v2"
COVERAGE_AUDIT = "reports/20261201_v4_c_ua_frontend_coverage_probe_audit_v2.json"
TOY = "runs/20261201_abstract_2d_identifiability_v1"
EDGES = ("TP", "FP", "FN")
LOSSES = ("front_end", "admission", "association_misses")
STOP = "STOP_END_TO_END_UA_REPLACEMENT"
EARLIER_SNAPSHOT = {
    TEST,
    "reports/v4_C_UA新名册S3049错误机制只读审查_20261201.md",
    "reports/v4_C_UA新名册复验v4全流程结果与后续优化方向_20261201.md",
    "reports/v4_C_UA公开输入覆盖探针结果与停走复核_20261201.md",
    "reports/二维点留出观测消歧结果与停走复核_20261130.md",
    f"{COVERAGE}/coverage_lock.json",
} | {f"{root}/{relative}" for root in (OLD, DEV) for relative in (
    "predictions/predictions_frozen.json", "scoring/evaluation_lock.json", "scoring/initial_evaluation.json",
    "scoring/evaluation_replay.json", "scoring/summary.json",
)}


def require(ok, message):
    if not ok:
        raise ValueError(message)


class Evidence:
    def __init__(self):
        self.source_sha256 = {}

    def read(self, relative):
        raw = (ROOT / relative).read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        require(self.source_sha256.setdefault(relative, sha) == sha, f"Source changed while reading: {relative}")
        return raw

    def load(self, relative):
        return json.loads(self.read(relative))

    def check_hash(self, relative, expected):
        self.read(relative)
        require(self.source_sha256[relative] == expected, f"Digest mismatch: {relative}")

    def formal(self):
        saved, audit = self.load(TEST), self.load(STRATA)
        self.check_hash(TEST, audit["sources_sha256"][TEST])
        agg, cross = saved["aggregate"], audit["roles"]["test"]
        base, overall = agg["all"], cross["overall"]
        require(saved["assigned_role"] == "test" and saved["independent_process_replay_matched"] is True
                and audit["roles_pooled"] is False, "Formal test scope mismatch")
        fields = ("families", "scene_exact", "candidate_outputs")
        require(all(base[k] == overall[k] for k in fields), "Formal test totals disagree")
        require(all(base["edge_counts"][k] == overall["edge_counts"][k] for k in EDGES)
                and all(base["attributed_losses"][k] == overall["attributed_losses"][k] for k in LOSSES)
                and sum(base["attributed_losses"][k] for k in LOSSES) == base["edge_counts"]["FN"],
                "Formal test edge accounting disagrees")
        require(agg["confirmed"] == cross["confirmed"] == 0
                and agg["wrong_confirmation_risk"] is cross["wrong_confirmation_risk"] is None,
                "Wrong-confirmation risk is unavailable, not zero")
        return {**{k: base[k] for k in fields}, "confirmed": agg["confirmed"], "wrong_confirmation_risk": None,
                "edges": {k: overall["edge_counts"][k] for k in EDGES},
                "fn_by_stage": {k: overall["attributed_losses"][k] for k in LOSSES}}

    def development(self, root, regressed_id):
        path = lambda name: f"{root}/scoring/{name}.json"
        summary = self.load(path("summary"))
        initial, lock, replay = (self.load(path(n)) for n in ("initial_evaluation", "evaluation_lock", "evaluation_replay"))
        self.check_hash(path("initial_evaluation"), summary["evaluation_sha256"])
        self.check_hash(path("evaluation_replay"), summary["evaluation_replay_sha256"])
        self.check_hash(f"{root}/predictions/predictions_frozen.json", summary["prediction_lock_sha256"])
        require(lock["evaluation_sha256"] == replay["evaluation_sha256"] == summary["evaluation_sha256"]
                and replay["evaluation_lock_sha256"] == self.source_sha256[path("evaluation_lock")]
                and lock["prediction_lock_sha256"] == replay["prediction_lock_sha256"] == summary["prediction_lock_sha256"]
                and replay["replayed_equal"] is True, f"{root}: saved replay bindings disagree")
        require(all(summary[k] == initial[k] for k in summary.keys() & initial.keys())
                and summary["output_policy"] == "candidate_only" and summary["formal_results_modified"] is False
                and summary["confirmation_risk"] is None, f"{root}: summary projection or scope mismatch")
        roster = set(summary["roster"])
        require(len(roster) == len(summary["roster"]) == 32
                and replay["paired_runs_verified"] == 2 * len(roster), f"{root}: roster mismatch")
        tables, totals = {}, {}
        for arm in ("C", "UA"):
            rows = initial["rows"][arm]
            tables[arm] = {row["opaque_id"]: row for row in rows}
            require(len(rows) == len(roster) and tables[arm].keys() == roster, f"{root}: {arm} row roster mismatch")
            recorded = summary["arms"][arm]
            edge = {k: sum(r["score"]["edges"][k] for r in rows) for k in EDGES}
            losses = {k: sum(r["score"]["losses"][k] for r in rows) for k in LOSSES}
            exact = sum(r["score"]["scene_exact"] for r in rows)
            require(all(edge[k] == recorded["edges"][k] for k in EDGES)
                    and all(losses[k] == recorded["losses"][k] for k in LOSSES)
                    and sum(losses.values()) == edge["FN"] and exact == recorded["scene_exact"],
                    f"{root}: {arm} saved counts do not reconcile")
            totals[arm] = {"edges": edge, "fn_by_stage": losses, "scene_exact": exact}
        differences = {s: tables["UA"][s]["score"]["edges"]["FP"] - tables["C"][s]["score"]["edges"]["FP"]
                       for s in roster}
        increases = {s: n for s, n in differences.items() if n > 0}
        contrast = summary["paired"]["contrasts"]["C_to_UA"]
        require(summary["paired"]["decision"] == STOP and increases == contrast["scenes_with_fp_increase"] == {regressed_id: 2}
                and contrast["stop_reasons"] == ["per_scene_false_positive_increase"], f"{root}: stop gate mismatch")
        c, ua = (tables[arm][regressed_id] for arm in ("C", "UA"))
        require(not c["admitted"] and c["fate"] == "refused" and ua["admitted"]
                and ua["covers_truth"] and ua["has_saved_truth_pose"] and ua["fate"] == "feasible_not_selected",
                f"{root}: saved failure-stage evidence mismatch")
        return {"families": len(roster), "decision": STOP, "arms": totals,
                "regression": {"case": regressed_id, "C": c["score"]["edges"], "UA": ua["score"]["edges"],
                               "earliest_observed_ua_selection_failure": ua["fate"], "root_cause": "not_determined"}}

    def coverage(self):
        audit, result, lock = (self.load(p) for p in (COVERAGE_AUDIT, f"{COVERAGE}/probe_result.json", f"{COVERAGE}/coverage_lock.json"))
        self.check_hash(f"{COVERAGE}/probe_result.json", audit["probe_result_sha256"])
        self.check_hash(f"{COVERAGE}/coverage_lock.json", audit["coverage_lock_sha256"])
        decision = "PASS_ENGINEERING_COVERAGE_ONLY_NO_PERFORMANCE_CLAIM"
        require(audit["decision"] == decision
                and result["decision"] == "COMPLETED_NO_PERFORMANCE_CLAIM"
                and audit["dataset_independence"] is False
                and all(audit[k] is result[k] is False for k in ("solver_invoked", "truth_opened", "scoring_performed", "independent_validation"))
                and result["candidate_or_prediction_output"] is False, "Coverage is not independent performance evidence")
        require(all(result[k] == v for k, v in audit["summary"].items()), "Saved coverage audit disagrees with result")
        matrix = Counter()
        admission_receipt_changed = tracking_changed = both_changed = 0
        for scene, row in result["rows"].items():
            c, ua = (row[arm]["admitted"] for arm in ("C", "UA"))
            tracking_diff = row["C"]["tracking_sha256"] != row["UA"]["tracking_sha256"]
            receipt_diff = row["C"]["admission_sha256"] != row["UA"]["admission_sha256"]
            both = c and ua and tracking_diff
            require(row["tracking_changed"] is tracking_diff and row["admission_changed"] is receipt_diff
                    and row["both_frontends_admitted_and_tracking_changed"] is both,
                    f"Coverage flags do not match saved hashes and states: {scene}")
            matrix[c, ua] += 1
            tracking_changed += tracking_diff
            admission_receipt_changed += receipt_diff
            both_changed += both
        n = len(result["rows"])
        require(n == result["roster_count"] == 48 and 2 * n == lock["task_count"] == audit["tasks_verified"]
                and matrix[True, True] + matrix[True, False] == result["C_admitted_count"]
                and matrix[True, True] + matrix[False, True] == result["UA_admitted_count"]
                and admission_receipt_changed == result["admission_changed_count"]
                and tracking_changed == result["tracking_changed_count"]
                and both_changed == result["primary_engineering_condition_count"], "Coverage roster or count mismatch")
        return {"decision": decision, "old_development_scenes": n, "tasks_verified": 2 * n,
                "both_admitted": matrix[True, True], "C_only": matrix[True, False],
                "UA_only": matrix[False, True], "neither": matrix[False, False],
                "admission_receipt_changed": admission_receipt_changed,
                "admitted_state_flipped": matrix[True, False] + matrix[False, True],
                "tracking_changed": tracking_changed, "changed_and_both_admitted": both_changed,
                "independent_validation": False, "scoring_performed": False}

    def abstract(self):
        review, result, replay = (self.load(f"{TOY}/{n}.json") for n in ("review", "result", "score_replay"))
        self.check_hash(f"{TOY}/result.json", review["sha256"]["result.json"])
        self.check_hash(f"{TOY}/result.json", replay["result_sha256"])
        self.check_hash(f"{TOY}/score_replay.json", review["sha256"]["score_replay.json"])
        require(review["decision"] == "STOP_AFTER_TOY_DIAGNOSTIC_AND_ARCHIVE"
                and result["verdict"] == "PASS_TOY_DIAGNOSTIC_ONLY"
                and len(result["checks"]) == 6 and all(result["checks"].values())
                and sum(result["state_counts"].values()) == result["n_cases"]
                and replay["separate_process_replay_equal"] is True
                and review["v4_optimization_or_new_batch_authorized_by_demo"] is False,
                "Toy evidence scope or result mismatch")
        return {"scope": "static_point_stamps_only", "examples": result["n_cases"],
                "distinct_public_inputs": result["n_distinct_inputs"], "states": result["state_counts"],
                "v4_cause_determined": False}


def audit():
    evidence = Evidence()
    results = {"formal_test": evidence.formal(), "development_earlier": evidence.development(OLD, "S4844"),
               "development_replication": evidence.development(DEV, "S3049"),
               "engineering_coverage": evidence.coverage(), "abstract": evidence.abstract()}
    before_path = f"{TOY}/frozen_before.json"
    toy_review = evidence.load(f"{TOY}/review.json")
    evidence.check_hash(before_path, toy_review["sha256"]["frozen_before.json"])
    baseline = evidence.load(before_path)
    require(baseline.keys() == EARLIER_SNAPSHOT
            and len(baseline) == toy_review["previous_evidence_files_hash_matched"] == 16, "Earlier snapshot scope mismatch")
    for relative, digest in baseline.items():
        evidence.check_hash(relative, digest)
    return {"status": "PASS_SAVED_EVIDENCE_ONLY", "decision": "ARCHIVE_WITH_NO_NEW_V4_RUN", **results,
            "sources_sha256": evidence.source_sha256, "previous_snapshot_files_verified": len(baseline)}


if __name__ == "__main__":
    print(json.dumps(audit(), ensure_ascii=False, indent=2, sort_keys=True))
