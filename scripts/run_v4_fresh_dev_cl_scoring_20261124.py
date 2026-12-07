"""对独立 C/L 开发批次的冻结预测评分并复验。"""

import argparse
from collections import Counter
import json
import math
import os
import sys
import time

import numpy as np

from dualstar.io.v4_reader import _camera, read_public_sequence
import run_v4_fresh_dev_cl_20261124 as runner
from run_v4_fresh_dev_arms_scoring_20261123 import (
    _summary, _summary_core, _verified_result, score_terminal,
)
from v4_1_dev_evaluate import _camera_checks
from v4_1_full_dev_worker import admitted
from v4_1_g1_entry_qa import _truth
from v4_candidate_artifacts import digest, load, require, write
import v4_fresh_dev_arms as common_arms
import v4_fresh_dev_cl as cl


SCREEN = "shuangxing_v4_fresh_dev_cl_score_20261124"
PYTHON = "/home/ps/anaconda3/envs/shuangxing/bin/python"
ELIGIBILITY = "three_epoch_eligibility.json"
NUMERIC_FAILURE_STATES = ("FALLBACK_NUMERIC_ERROR", "FALLBACK_NONFINITE")
RESOURCE_FAILURE_STATES = ("solver_timeout", "wall_timeout", "worker_error")
CELLS = tuple((n, baseline) for n in (6, 8) for baseline in (.3, 3.))


def _comparisons(rows):
    require(set(rows) == set(cl.ARMS), "比较名册必须恰好包含 C/L 两臂")
    baseline = {row["opaque_id"]: row for row in rows["C"]}
    current = {row["opaque_id"]: row for row in rows["L"]}
    require(len(baseline) == len(rows["C"]) and len(current) == len(rows["L"])
            and set(baseline) == set(current), "C/L 比较名册不一致或含重复族")
    gained = [sid for sid in baseline if current[sid]["score"]["scene_exact"]
              and not baseline[sid]["score"]["scene_exact"]]
    lost = [sid for sid in baseline if baseline[sid]["score"]["scene_exact"]
            and not current[sid]["score"]["scene_exact"]]
    fp_difference = sum(current[sid]["score"]["edges"]["FP"]
                        - baseline[sid]["score"]["edges"]["FP"] for sid in baseline)
    def new_diagnostic(sid, key, predicate):
        return (predicate(current[sid].get("diagnostics", {}).get(key))
                and not predicate(baseline[sid].get("diagnostics", {}).get(key)))

    def increased_diagnostic(sid, key):
        return (current[sid].get("diagnostics", {}).get(key) or 0) > (
            baseline[sid].get("diagnostics", {}).get(key) or 0)

    resource_failures = [sid for sid in baseline
                         if current[sid]["terminal"] in RESOURCE_FAILURE_STATES
                         and current[sid]["terminal"] != baseline[sid]["terminal"]]
    numeric_fallbacks = [sid for sid in baseline
                         if new_diagnostic(sid, "loo_state", NUMERIC_FAILURE_STATES.__contains__)]
    refinement_failures = [sid for sid in baseline
                           if increased_diagnostic(sid, "refinement_errors")]
    numeric_failures = [sid for sid in baseline if sid in numeric_fallbacks or sid in refinement_failures]
    gate = cl.configuration()["screening_gate"]
    net_gain = len(gained) - len(lost)
    loo_budget_failures = [sid for sid in baseline
                           if gate["loo_rank_budget_fallback_is_new_failure"]
                           and new_diagnostic(sid, "loo_state", lambda state: state == "FALLBACK_RANK_BUDGET")]
    new_failures = [sid for sid in baseline
                    if sid in resource_failures or sid in numeric_failures or sid in loo_budget_failures]
    return {"L_vs_C": {
        "families": len(baseline), "gained": gained, "lost": lost,
        "scene_exact_difference": net_gain, "fp_difference": fp_difference,
        "new_resource_or_process_failures": resource_failures,
        "new_solver_timeouts": [sid for sid in resource_failures
                                if current[sid]["terminal"] == "solver_timeout"],
        "new_wall_timeouts": [sid for sid in resource_failures
                              if current[sid]["terminal"] == "wall_timeout"],
        "new_worker_failures": [sid for sid in resource_failures
                                if current[sid]["terminal"] == "worker_error"],
        "new_numeric_failures": numeric_failures,
        "new_loo_numeric_fallbacks": numeric_fallbacks,
        "new_refinement_failures": refinement_failures,
        "new_loo_rank_budget_fallbacks": loo_budget_failures,
        "new_failures": new_failures,
        "local_screening_conditions_met": bool(
            baseline and net_gain >= gate["minimum_exact_scene_gain"]
            and len(lost) <= gate["maximum_exact_scene_losses"]
            and fp_difference <= gate["maximum_fp_difference"]
            and len(new_failures) <= gate["maximum_new_timeout_numeric_or_process_failures"]),
    }}


def _table_summary(rows):
    summary = _summary(rows)
    summary["cells"] = {
        f"n{n}_baseline_{baseline:g}km": _summary_core(
            [row for row in rows if row["n"] == n and row["baseline_km"] == baseline])
        for n, baseline in CELLS
    }
    summary["admitted_n_counts"] = dict(sorted(Counter(
        str(row["admitted_n"]) if row["admitted_n"] is not None else "not_admitted_or_unavailable"
        for row in rows).items()))
    summary["loo_state_counts"] = dict(sorted(Counter(
        row["diagnostics"]["loo_state"] for row in rows
        if row["diagnostics"].get("loo_state") is not None).items()))
    return summary


def _three_epoch_eligibility(results, camera, config, *, terminals=None):
    return cl.three_epoch_eligibility(
        results, camera, config, admitted=admitted,
        middle_document=common_arms.middle_document, terminals=terminals,
    )


def _public_receipts(sid):
    terminals, results = {}, {}
    for arm in cl.ARMS:
        folder = runner.RUN / arm / sid
        terminal = load(folder / "terminal.json")
        require(terminal["opaque_id"] == sid and terminal["arm"] == arm
                and terminal["status"] in cl.LOCK_TERMINAL_STATES, "C/L 公开终态缺失或无效")
        result = _verified_result(folder, terminal)
        require(result is not None or terminal["status"] in ("worker_error", "wall_timeout"),
                "C/L 终态缺少可验证的公开提交")
        terminals[arm], results[arm] = terminal, result
    return terminals, results


def prepare(*, create=True):
    reg = load(runner.REG)
    require(set(reg["arms"]) == set(reg["jobs"]) == set(cl.ARMS)
            and reg["scoring"] == cl.configuration()
            and reg["source_sha256"] == runner._source_hashes(), "C/L 评分源码或登记合同已改变")
    roster = reg["roster"]
    require(len(roster) == len(set(roster)) == 32
            and [scene["opaque_id"] for scene in reg["scenes"]] == roster
            and Counter((scene["n"], scene["baseline_km"]) for scene in reg["scenes"])
            == Counter({cell: 8 for cell in CELLS}), "主表必须保留登记的四格共 32 族")
    lock = load(runner.RUN / runner.LOCK)
    cl.verify_prediction_lock(lock, registration_sha256=digest(runner.REG), roster=roster)
    # 先检查全部公开终态，使缺臂、缺终态和缺锁都在私有读取之前退出。
    receipts = {sid: _public_receipts(sid) for sid in roster}
    runner._verify()
    prediction_hash = digest(runner.RUN / runner.LOCK)
    require(load(runner.RUN / runner.LOCK) == lock, "公开复验期间预测锁改变")
    execution_path = runner.RUN / runner.EXECUTION_LOG
    execution = [json.loads(line) for line in execution_path.read_text(encoding="utf-8").splitlines()]
    expected = [
        {"ordinal": ordinal, "opaque_id": sid, "arm": arm}
        for ordinal, (sid, arm) in enumerate(
            ((order["opaque_id"], arm) for order in reg["execution_order"] for arm in order["arm_order"]), 1)
    ]
    require(execution == expected and digest(execution_path) == lock["execution_order_sha256"],
            "C/L 实际执行次序与登记不一致")
    eligibility = {}
    for sid in roster:
        terminals, results = receipts[sid]
        eligible, reason = _three_epoch_eligibility(
            results, _camera(runner.PUBLIC / sid / "algorithm_input/camera.json"),
            reg["jobs"]["C"], terminals=terminals,
        )
        require(eligible == (reason == "complete"), "共同三历元资格与原因不一致")
        eligibility[sid] = reason
    document = {
        "kind": "fresh_dev_cl_public_three_epoch_eligibility_v1",
        "arms": list(cl.ARMS), "roster": roster,
        "prediction_lock_sha256": prediction_hash,
        "registration_sha256": digest(runner.REG),
        "source_sha256": reg["source_sha256"], "scoring_contract": reg["scoring"],
        "eligibility": eligibility,
        "conditional_roster": [sid for sid in roster if eligibility[sid] == "complete"],
        "counts": dict(sorted(Counter(eligibility.values()).items())),
        "execution_order_sha256": digest(execution_path),
        "development_only": True,
    }
    path = runner.RUN / ELIGIBILITY
    if os.path.lexists(path):
        require(load(path) == document, "共同三历元公开资格复算不一致")
        digest(path)
    else:
        require(create, "缺少已锁定的共同三历元公开资格")
        write(path, document)
    require(digest(runner.RUN / runner.LOCK) == prediction_hash, "构造公开资格期间预测锁改变")
    return reg, receipts, document, execution


def _authorization(reg, eligibility):
    return {
        "purpose": "score_complete_locked_cl_development_predictions",
        "arms": list(cl.ARMS),
        "prediction_lock_sha256": eligibility["prediction_lock_sha256"],
        "registration_sha256": eligibility["registration_sha256"],
        "public_eligibility_sha256": digest(runner.RUN / ELIGIBILITY),
        "scoring_contract": reg["scoring"], "source_sha256": reg["source_sha256"],
        "predictions_recomputed": False, "development_only": True,
        "release_authorized": False,
    }


def _contact(name, document, *, record_contacts):
    path = runner.RUN / "label_access" / name
    if record_contacts:
        write(path, {**document, "recorded_at_unix_s": time.time()})
    else:
        recorded = load(path)
        stamp = recorded.pop("recorded_at_unix_s")
        require(recorded == document and type(stamp) in (float, int) and math.isfinite(stamp),
                "标签接触记录与冻结评分不一致")


def _contact_hashes(reg):
    root = runner.RUN / "label_access"
    expected = {"000_generation_qa.json"} | {
        f"{ordinal:03}_{sid}.json" for ordinal, sid in enumerate(reg["roster"], 1)
    }
    require(root.resolve() == root and not root.is_symlink()
            and {path.name for path in root.iterdir()} == expected, "标签接触记录名册不完整")
    return {path.name: digest(path) for path in sorted(root.iterdir())}


def _evaluation_lock(reg):
    return {
        "prediction_lock_sha256": digest(runner.RUN / runner.LOCK),
        "registration_sha256": digest(runner.REG),
        "public_eligibility_sha256": digest(runner.RUN / ELIGIBILITY),
        "authorization_sha256": digest(runner.RUN / "score_authorization.json"),
        "contact_sha256": _contact_hashes(reg),
        "evaluation_sha256": digest(runner.RUN / "evaluation.json"),
        "source_sha256": reg["source_sha256"], "release_authorized": False,
    }


def _check_bindings(authorization):
    require(digest(runner.RUN / runner.LOCK) == authorization["prediction_lock_sha256"]
            and digest(runner.REG) == authorization["registration_sha256"]
            and digest(runner.RUN / ELIGIBILITY) == authorization["public_eligibility_sha256"]
            and load(runner.RUN / "score_authorization.json") == authorization,
            "读取标签前的预测、资格或授权绑定改变")


def _read_generation(reg, authorization, *, record_contacts):
    receipt_path = runner.ROOT / "runs" / runner.BATCH / "generation_receipt.json"
    require(digest(receipt_path) == reg["generation_receipt_sha256"], "开发批次生成回执改变")
    receipt = load(receipt_path)
    private = runner.DATA / "private"
    truth_root = runner.DATA / "payload/private_truth"
    require(private.resolve() == private and not private.is_symlink()
            and {path.name for path in private.iterdir()} == {"root_key.bin", "lineage.json", "generation_qa.json"}
            and truth_root.resolve() == truth_root and not truth_root.is_symlink()
            and {path.name for path in truth_root.iterdir()} == set(reg["roster"]),
            "私有标签目录与登记名册不一致")
    for sid in reg["roster"]:
        folder = truth_root / sid
        require(folder.is_dir() and not folder.is_symlink()
                and {path.name for path in folder.iterdir()} == {"A_truth.npz", "B_truth.npz"},
                "私有真值文件名册不一致")
    _check_bindings(authorization)
    expected_hash = receipt["generation_qa_sha256"]
    _contact("000_generation_qa.json", {
        "purpose": "read_cl_development_generation_qa", "ordinal": 0,
        "prediction_lock_sha256": authorization["prediction_lock_sha256"],
        "registration_sha256": authorization["registration_sha256"],
        "public_eligibility_sha256": authorization["public_eligibility_sha256"],
        "generation_qa_sha256": expected_hash,
    }, record_contacts=record_contacts)
    path = private / "generation_qa.json"
    require(digest(path) == expected_hash, "开发批次 generation QA 摘要改变")
    generation = load(path)
    require(digest(path) == expected_hash, "读取期间 generation QA 改变")
    expected_truth = {f"private_truth/{sid}/{side}_truth.npz" for sid in reg["roster"] for side in ("A", "B")}
    require({name for name in generation["payload_files"] if name.startswith("private_truth/")}
            == expected_truth, "生成 QA 的真值名册与 C/L 登记不一致")
    return generation, expected_hash


def _read_truth(sid, n, sequence, files):
    cameras, local_ids = {}, {}
    for side, lo in (("A", 101), ("B", 201)):
        relative = f"private_truth/{sid}/{side}_truth.npz"
        path = runner.DATA / "payload" / relative
        require(path.is_file() and not path.is_symlink() and digest(path) == files[relative],
                "C/L 开发批次真值归档改变")
        fields = _truth(path)
        exposure = getattr(sequence, side.lower())
        for name, shape in (("observer_velocity_m_s", (len(exposure.timestamps_s), 3)),
                            ("target_velocity_m_s", (len(exposure.timestamps_s), n, 3))):
            require(fields[name].shape == shape and fields[name].dtype == np.float64
                    and np.isfinite(fields[name]).all(), "真值速度字段无效")
        cameras[side], local_ids[side] = _camera_checks(fields, exposure, sequence.camera, n, lo)
        require(digest(path) == files[relative], "读取期间真值归档改变")
    require(cameras["A"].target_ids == cameras["B"].target_ids
            and not set(local_ids["A"]) & set(local_ids["B"]), "双侧真值身份名册不一致")
    return cameras


def _row_metadata(scene, terminal, result, ordinal, position):
    admission = result["admission"] if result is not None else None
    prediction = result["prediction"] if result is not None else None
    diagnostics = prediction["diagnostics"] if prediction is not None else {}
    counts = admission.get("complete_track_counts") if admission is not None else None
    admitted_n = counts[0] if admission is not None and admission["admitted"] else None
    return {
        "opaque_id": scene["opaque_id"], "n": scene["n"], "baseline_km": scene["baseline_km"],
        "terminal": terminal["status"], "admitted_n": admitted_n,
        "admission_reasons": admission["reasons"] if admission is not None else None,
        "complete_track_counts": counts,
        "diagnostics": {name: diagnostics.get(name) for name in (
            "loo_state", "loo_mappings_evaluated", "loo_selection_s", "rank_wall_s",
            "timed_out", "last_phase", "refinement_errors", "mappings_started", "mappings_completed")},
        "timing": {
            "phase_s": result["phase_s"] if result is not None else None,
            "terminal_wall_s": terminal["process_wall_s"],
            "verified_commit_wall_s": terminal["verified_commit_wall_s"],
            "solver_elapsed_s": prediction["elapsed_s"] if prediction is not None else None,
        },
        "execution_ordinal": ordinal, "arm_position": position,
    }


def evaluate(*, record_contacts):
    if record_contacts:
        require(not any(os.path.lexists(runner.RUN / name) for name in (
            "evaluation.json", "evaluation_lock.json", "score_authorization.json", "label_access")),
            "C/L 评分已开始")
    reg, receipts, eligibility, execution = prepare(create=record_contacts)
    authorization = _authorization(reg, eligibility)
    if record_contacts:
        write(runner.RUN / "score_authorization.json", authorization)
        (runner.RUN / "label_access").mkdir(mode=0o700)
    else:
        require(load(runner.RUN / "score_authorization.json") == authorization
                and load(runner.RUN / "evaluation_lock.json") == _evaluation_lock(reg),
                "C/L 评分工件、接触日志或授权锁改变")
    generation, generation_hash = _read_generation(reg, authorization, record_contacts=record_contacts)
    rows = {arm: [] for arm in cl.ARMS}
    conditional = {arm: [] for arm in cl.ARMS}
    ordinals = {(row["opaque_id"], row["arm"]): row["ordinal"] for row in execution}
    for ordinal, scene in enumerate(reg["scenes"], 1):
        sid = scene["opaque_id"]
        _check_bindings(authorization)
        terminals, results = receipts[sid]
        sequence = read_public_sequence(runner.PUBLIC, sid)
        _contact(f"{ordinal:03}_{sid}.json", {
            "purpose": "score_locked_cl_development_predictions", "opaque_id": sid, "ordinal": ordinal,
            "prediction_lock_sha256": authorization["prediction_lock_sha256"],
            "registration_sha256": authorization["registration_sha256"],
            "public_eligibility_sha256": authorization["public_eligibility_sha256"],
            "truth_sha256": {side: generation["payload_files"][f"private_truth/{sid}/{side}_truth.npz"]
                             for side in ("A", "B")},
        }, record_contacts=record_contacts)
        _check_bindings(authorization)
        truth = _read_truth(sid, scene["n"], sequence, generation["payload_files"])
        for arm in cl.ARMS:
            order = ordinals[sid, arm]
            metadata = _row_metadata(scene, terminals[arm], results[arm], order, (order - 1) % 2 + 1)
            rows[arm].append({**metadata, "score": score_terminal(
                terminals[arm], results[arm], truth, reg["scoring"]["primary_k2"]["selected_exposures"])})
            if eligibility["eligibility"][sid] == "complete":
                conditional[arm].append({**metadata, "score": score_terminal(
                    terminals[arm], results[arm], truth, reg["scoring"]["conditional_k3"]["selected_exposures"])})
    _check_bindings(authorization)
    primary_comparison = _comparisons(rows)
    conditional_comparison = _comparisons(conditional)
    return {
        "kind": "fresh_dev_cl_evaluation_v1", "arms": list(cl.ARMS),
        "prediction_lock_sha256": authorization["prediction_lock_sha256"],
        "registration_sha256": authorization["registration_sha256"],
        "public_eligibility_sha256": authorization["public_eligibility_sha256"],
        "generation_qa_sha256": generation_hash,
        "scoring_contract": reg["scoring"],
        "primary": {arm: _table_summary(rows[arm]) for arm in cl.ARMS},
        "primary_comparisons": primary_comparison,
        "conditional_three_epoch": {arm: _table_summary(conditional[arm]) for arm in cl.ARMS},
        "conditional_comparisons": conditional_comparison,
        "combined_mechanism_screening": {
            "L_vs_C": bool(conditional["L"]
                           and primary_comparison["L_vs_C"]["local_screening_conditions_met"]
                           and conditional_comparison["L_vs_C"]["local_screening_conditions_met"]),
            "promotion_authorized": False,
        },
        "three_epoch_eligibility": eligibility["eligibility"],
        "three_epoch_eligibility_counts": eligibility["counts"],
        "execution_order": {"registered": reg["execution_order"], "actual": execution,
                            "sha256": eligibility["execution_order_sha256"]},
        "rows": rows, "conditional_rows": conditional,
        "inference_scope": reg["scoring"]["inference_scope"],
        "predictions_recomputed": False, "development_only": True, "release_authorized": False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="独立 C/L 开发批次评分和公开资格预检")
    parser.add_argument("step", choices=("prepare", "score", "verify"))
    step = parser.parse_args(argv).step
    require(sys.executable == PYTHON, "请使用 shuangxing 环境")
    if step == "prepare":
        prepare()
        print(f"C/L 共同三历元公开资格已锁定 {digest(runner.RUN / ELIGIBILITY)}", flush=True)
    elif step == "score":
        require(os.environ.get("STY", "").partition(".")[2] == SCREEN, "请使用专用 C/L 评分 screen")
        document = evaluate(record_contacts=True)
        write(runner.RUN / "evaluation.json", document)
        write(runner.RUN / "evaluation_lock.json", _evaluation_lock(load(runner.REG)))
        print(f"C/L 开发评分已写入 {runner.RUN / 'evaluation.json'}", flush=True)
    else:
        document = evaluate(record_contacts=False)
        require(load(runner.RUN / "evaluation.json") == document, "C/L 独立评分复算不一致")
        print(f"C/L 独立评分复验通过 {digest(runner.RUN / 'evaluation.json')}", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    main()
