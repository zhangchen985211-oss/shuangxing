#!/usr/bin/env python3
"""Project the registered P11 evidence snapshot. No evaluator or solver imports."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import statistics


ROOT = Path(__file__).resolve().parents[1]
REG = "reports/20261126_p11_evidence_synthesis_registration_v2.json"
REG_SHA = "45aa6f41c0fd7a1bc5f433b2aabce6d05f4e96d3f6b70351d5c3e3f409097e12"
PLAN = "docs/archive/技术实施方案_从零实现_完整版_20261117_v1.64.md"
STABILITY_REVIEW = "reports/v3_rebuild_v1端点中帧稳定性机制对照结果复核与主线下一步判断_20261126.md"
EXPECTED_REGISTERED_SOURCES = 20
PLAN_SHA = "58e03ed669ce1f9d2ab47efbd20dc77ed2b86cf12bdb3bd6fae8afae764e4720"
OUT = (
    "reports/20261126_p11_evidence_summary.json",
    "reports/20261126_v3_heldout_failure_stage.csv",
    "reports/P11论文证据整理与主线复核_20261126.md",
)
FORMAL = {
    "select": "reports/20261120_v4_1_select_v1_receipt.json",
    "check": "reports/20261120_v4_1_check_test_v1_check_receipt.json",
    "test": "reports/20261120_v4_1_check_test_v1_test_receipt.json",
}
V3_RUN = {
    "geometry": "20261125_v3_rebuild_v1_geometry_dev_v2",
    "completion": "20261125_v3_rebuild_v1_completion_dev_v1",
    "selective": "20261125_v3_rebuild_v1_selective_competition_dev_v1",
    "heldout": "20261125_v3_rebuild_v1_heldout_dev_v1",
}
CSV_FIELDS = ("parent", "K", "g0_stage", "endpoint_exact", "heldout_exact", "shared_top2_covers", "transition")
K_VALUES = ("2", "3")


def require(test, message):
    if not test:
        raise ValueError(message)


def take(obj, *keys):
    return {key: obj[key] for key in keys}


def file_at(root, relative):
    path = root / relative
    require(path.is_relative_to(root) and path.resolve() == path, f"Unexpected path or symlink: {relative}")
    return path


def pinned(root, path, digest):
    data = file_at(root, path).read_bytes()
    require(sha256(data).hexdigest() == digest, f"SHA-256 mismatch: {path}")
    return data


def v4_formal(data, hashes):
    audit = data["reports/v4_1_stratified_results_audit_20261122.json"]
    timing = audit["timing_contract"]
    require(audit["roles_pooled"] is False and set(audit["roles"]) == set(FORMAL), "Expected separate v4.1 roles")
    roles = {}
    for name, path in FORMAL.items():
        receipt, checked = data[path], audit["roles"][name]
        agg = receipt["aggregate"]
        require(audit["sources_sha256"][path] == hashes[path] and receipt["candidate_id"] == audit["candidate_id"]
                and agg["assigned_role"] == name and agg["confirmed"] == 0 and agg["wrong_confirmation_risk"] is None
                and agg["public_release"] is False, f"Unexpected v4.1 receipt scope: {name}")
        groups = {"overall": agg["all"], **agg["design_strata"]}
        require(set(groups) == {"overall", "6", "8"}, f"Unexpected N-strata: {name}")
        normalized = {}
        for key, group in groups.items():
            n = 20 if key == "overall" else 10
            edges = take(group["edge_counts"], "TP", "FP", "FN")
            loss = take(group["attributed_losses"], "front_end", "admission", "association_misses", "extra_edges")
            wall = take(group["on_time_verified_commit_wall_s"], "min", "median", "max")
            counts = take(group, "families", "scene_exact", "admitted", "candidate_outputs")
            counts["refused"] = group["terminal_counts"].get("refused", 0)
            require(counts["families"] == n and counts["refused"] + counts["candidate_outputs"] == n
                    and 0 <= counts["scene_exact"] <= counts["candidate_outputs"] <= counts["admitted"] <= n
                    and group["common_visible"] == {"full": n}
                    and edges["TP"] + edges["FN"] == (140 if key == "overall" else n * int(key))
                    and edges["FN"] == loss["front_end"] + loss["admission"] + loss["association_misses"]
                    and edges["FP"] == loss["extra_edges"]
                    and 0 < wall["min"] <= wall["median"] <= wall["max"] < timing["strict_case_deadline_s"],
                    f"Family, edge or resource reconciliation failed: {name}/{key}")
            view = dict(counts, edge_counts=edges, attributed_losses=loss, verified_commit_wall_s=wall)
            require(view == (checked["overall"] if key == "overall" else checked["by_design_n"][key]),
                    f"Cross-check against frozen strata audit failed: {name}/{key}")
            normalized[key] = view
        overall = normalized.pop("overall")
        for key in ("families", "scene_exact", "admitted", "candidate_outputs", "refused"):
            require(sum(g[key] for g in normalized.values()) == overall[key], f"Strata do not add up: {name}/{key}")
        for key in ("edge_counts", "attributed_losses"):
            for field, value in overall[key].items():
                require(sum(g[key][field] for g in normalized.values()) == value,
                        f"Strata do not add up: {name}/{key}/{field}")
        rate = sum(g["scene_exact"] for g in normalized.values()) / 20  # balanced design by contract
        require(rate == agg["equal_stratum_scene_exact_rate"] == checked["equal_stratum_scene_exact_rate"],
                f"Equal-stratum point estimate changed: {name}")
        roles[name] = dict(overall=overall, by_design_n=normalized, equal_stratum_scene_exact_rate=rate)
    interval = audit["test_failure_interval"]
    require(interval["estimand"] == "scene_exact_failure_not_confirmation_risk", "Wrong interval estimand")
    return dict(evidence_class="frozen_synthetic_formal_candidate_description", candidate_id=audit["candidate_id"],
                roles_pooled=False, roles=roles, confirmation_policy="candidate_only", confirmed=0,
                wrong_confirmation_risk=None, test_failure_interval=interval, per_family_export=False,
                resource=take(timing, "clock", "strict_case_deadline_s", "address_space_limit_bytes",
                              "os_page_cache_evicted", "fresh_process_per_scene", "gpu_comparison"))


def cu_development(report, funnel):
    # This input is the frozen human-readable result; do not open its private row-level sources.
    def row(label):
        rows = [line.split("|")[2:4] for line in report.splitlines() if line.startswith(f"| {label} |")]
        require(len(rows) == 1, f"Expected one C/U report row for {label}")
        return [cell.strip() for cell in rows[0]]

    fresh = funnel["original"]["by_batch"]["fresh"]
    exact = [tuple(map(int, re.match(r"(\d+)/(\d+)（", cell).groups())) for cell in row("主表整景全对（44/76 秒）")]
    edges = [dict(zip(("TP", "FP", "FN"), map(int, s.split("/")), strict=True)) for s in row("主表 TP / FP / FN")]
    wall = [dict(zip(("median", "max"), map(float, s.removesuffix(" 秒").split("/")), strict=True))
            for s in row("从进程启动到核验提交：中位 / 最大")]
    stage_keys = ("not_admitted", "outside_top32", "in_top32_wrong")
    counts = [tuple(map(int, row(label))) for label in ("未通过双射准入（缺观测 2、轨迹数不一致 3）",
              "正确映射不在固定前 32", "正确映射在名单内、已有可行位姿但未被选中")]
    arms = {}
    for i, name in enumerate(("C", "U")):
        denom = exact[i][1]
        stages = {key: pair[i] for key, pair in zip(stage_keys, counts, strict=True)}
        require(denom == 32 and sum(stages.values()) + exact[i][0] == denom
                and 0 < wall[i]["median"] <= wall[i]["max"] < 60, f"C/U report totals disagree: {name}")
        arms[name] = dict(scene_exact=exact[i][0], family_denominator=denom, edge_counts=edges[i],
                          first_limiting_stage=stages, verified_commit_wall_s_report_rounded=wall[i])
    require(fresh == dict(arms["U"]["first_limiting_stage"], families=exact[1][1], scene_exact=exact[1][0],
                          admitted_subset_only=0) and not funnel["formal_assets_accessed"], "C/U report disagrees with the funnel")
    ratio = float(re.search(r"\*\*([0-9.]+) 倍\*\*", report)[1])
    require(abs(ratio - wall[1]["median"] / wall[0]["median"]) < 0.03,
            "Reported C/U time ratio inconsistent with rounded times")
    return dict(evidence_class="used_synthetic_development", arms=arms, common_shortlist_width=32,
                rescue=3, regression=0, paired_descriptive_only=True, formal_replacement=False,
                resource=dict(clock="process_launch_to_verified_host_commit", deadline_s=60,
                              address_space_bytes=2147483648, threads=1, U_to_C_median_ratio_report_approx=ratio))


def heldout_stage_rows(summary, parents):
    """Use only paired-parent counts. Never guess a K-specific G0 stage for a mixed pair."""
    rows = []
    require(len(summary["by_parent"]) == summary["physical_parents"] == parents, "Heldout physical parents disagree")
    require(summary["gate"]["checks"]["k2_unchanged"] is True, "K=2 projection needs the unchanged endpoint contract")
    # Ordinals are report-local, not persistent keys. The original keys are never written.
    for ordinal, (_, parent) in enumerate(sorted(summary["by_parent"].items()), 1):
        endpoint, heldout = (parent["arms"][key] for key in ("endpoint", "heldout"))
        g0 = parent["arms"]["g0"]["outcomes"]
        require(parent["denominator"] == 2 and parent["parents"] == 1 and endpoint["full_correct"] in (0, 2)
                and endpoint["in_top2"] == heldout["in_top2"] == 2 and sum(g0.values()) == 2
                and set(g0) <= {"correct", "pool_miss", "top2_wrong_selection"}, "Unexpected paired-view coverage or outcome")
        end = endpoint["full_correct"] // 2
        later = heldout["full_correct"] - end
        require(later in (0, 1), "Heldout paired sum conflicts with unchanged K=2")
        for k, exact in ((2, end), (3, later)):
            transition = {(0, 0): "unchanged_wrong", (1, 1): "unchanged_correct", (0, 1): "rescued", (1, 0): "regressed"}[end, exact]
            stage = next(iter(g0)) if len(g0) == 1 else "unresolved_by_k_from_pair_summary"
            rows.append(dict(zip(CSV_FIELDS, (f"V3H-{ordinal:03d}", k, stage, end, exact, 1, transition), strict=True)))
    for k in K_VALUES:
        group = [r for r in rows if r["K"] == int(k)]
        reference = summary["by_K"][k]
        changes = reference["heldout_vs_endpoint"]
        count = Counter(r["transition"] for r in group)
        require(len(group) == reference["denominator"] == parents
                and sum(r["endpoint_exact"] for r in group) == reference["arms"]["endpoint"]["full_correct"]
                and sum(r["heldout_exact"] for r in group) == reference["arms"]["heldout"]["full_correct"]
                and sum(r["shared_top2_covers"] for r in group) == reference["arms"]["heldout"]["in_top2"]
                and count["regressed"] == len(changes["regressions"]) and count["rescued"] == len(changes["rescues"])
                and count["rescued"] - count["regressed"] == changes["net_full_correct"], f"Heldout K={k} aggregate mismatch")
    return rows


def development(data, hashes, expected_parents):
    def bound(name):
        base = f"runs/{V3_RUN[name]}"
        result, reg = data[f"{base}/summary.json"], data[f"{base}/registration.json"]
        require(result["registration_sha256"] == hashes[f"{base}/registration.json"]
                and reg["N"] == 5, f"Invalid v3 registration binding: {name}")
        return result, reg

    geo, geo_reg = bound("geometry")
    require(geo["effective_statistical_units"] == geo["overall_descriptive"]["physical_geometry_blocks"] == 4,
            "Repeated geometry conditions are not independent")
    geo_out = dict(evidence_class="geometry_development_finite_comparison", status=geo["status"],
                   overall=geo["overall_descriptive"], by_K=geo["by_K_descriptive"],
                   role_settings={role: dict(take(settings, "beam_width", "five_point_subsets", "max_nfev"),
                                             solver_budget_s=settings["budget_s"], worker_timeout_s=geo_reg["worker_timeouts_s"][role])
                                  for role, settings in geo_reg["solver_roles"].items()},
                   timing="solver_elapsed_s_not_full_pipeline", same_total_budget=False, continuous_global_optimum=False)
    comp, comp_reg = bound("completion")
    comp_out = dict(evidence_class="paired_development_stopped", decision=comp["gate"]["decision"],
                    overall=comp["overall"], by_K=comp["by_K"], resource=comp_reg["resources"])
    for arm, total in comp_out["overall"]["arms"].items():
        require(all(total[key] == sum(comp_out["by_K"][k]["arms"][arm][key] for k in K_VALUES)
                    for key in ("full_correct", "in_pool", "tp", "fp", "fn", "rescues", "regressions")),
                f"Completion K sums disagree for {arm}")
    selective, sel_reg = bound("selective")
    evaluation = selective["splits"]["evaluation"]
    def selective_group(group):
        summary = take(group, "scenes", "physical_parents", "truth_coverage")
        arms = {k: group["arms"][k] for k in ("forced_top1", "selective_top1")}
        for arm in arms.values():
            require(arm["committed"] + arm["rejected"] == group["scenes"]
                    and arm["full_correct"] + arm["wrong"] == arm["committed"], "Selective denominators disagree")
        return dict(summary, arms=arms, timing=group["resources"]["timing"]["wall_s"],
                    peak_rss_kib=group["resources"]["peak_rss_kib"])

    sel_out = dict(evidence_class="paired_development_candidate_only", decision=selective["gate"]["decision"],
                   development_calibration_parents=selective["splits"]["calibration"]["overall"]["physical_parents"],
                   evaluation=selective_group(evaluation["overall"]), by_K={k: selective_group(evaluation["by_K"][k]) for k in K_VALUES},
                   resource=dict(sel_reg["resources"], clock="shared_candidate_and_competition_worker_wall_s"),
                   confirmed_risk_estimated=False)
    held, held_reg = bound("heldout")
    rows = heldout_stage_rows(held, expected_parents)
    held_out = dict(evidence_class="paired_development_stopped", decision=held["status"],
                    physical_parents=held["physical_parents"], confirmation_policy=held["confirmation_policy"],
                    prediction_lock_sha256=held["prediction_lock_sha256"], resource=held_reg["resources"],
                    by_K={k: dict(take(group, "denominator", "arms"), transition_counts={
                        key: len(group["heldout_vs_endpoint"][key]) for key in ("rescues", "regressions", "changes")})
                          for k, group in held["by_K"].items()},
                    parent_table_rows=len(rows), g0_unresolved_view_rows=sum(r["g0_stage"].startswith("unresolved") for r in rows))
    require(held["gate"]["formal_promotion"] is False and held["status"] == "STOP_HELDOUT_DEV", "Heldout gate changed")
    return dict(geometry=geo_out, completion=comp_out, selective=sel_out, heldout=held_out), rows


def mechanisms_and_references(data):
    stability = data["runs/20261126_v3_rebuild_v1_pose_middle_stability_v1/summary.json"]
    negative = stability["controls"]["indistinguishable"]
    weak = [abs(x["delta_J_slot1_minus_slot0"]) for x in negative["endpoint"] if x["state"] == "ranked_candidate"]
    require(stability["status"] == "STOP_STABILITY_DIAGNOSTIC" and stability["independent_dev_parents"] == 0
            and stability["deployable_reranker_registered"] is False and stability["gates"]["negative_shared_pose_invariance"]
            and not stability["gates"]["negative_diagonal_all_ties"] and len(weak) == 2, "Unexpected stability gate")
    require(stability["status"] in data[STABILITY_REVIEW], "Stability review disagrees with locked summary")
    f16 = data["reports/20261122_f16_native_epoch_isolated_v3_report.json"]
    gate = data["reports/20261122_f16_reference_gate_v1.json"]
    m0 = data["reports/m0_reference_status_20261118.json"]
    require(f16["formal_reference_admitted"] is False and gate["f16"]["formal_reference_admitted"] is False
            and m0["status"] == gate["m0"]["status"] == "REFERENCE_UNAVAILABLE_LOCAL_MATERIALS"
            and m0["g0_is_m0"] is False and m0["old_experiment_reproduced"] is False, "Reference admission or role changed")
    cases = [dict(take(c["summary"], "interval", "identity", "unchecked_cells", "product_frontier_count"),
                  dev_case_report_elapsed_s=c["elapsed_seconds"]) for c in f16["cases"].values()]
    require(all(c["interval"][0] < c["interval"][1] and c["unchecked_cells"] > 0 for c in cases), "F16 closure assumption changed")
    return (
        dict(evidence_class="artificial_mechanism_only", decision=stability["status"], gates=stability["gates"],
             public_views=stability["case_count"], worker_receipts=stability["worker_receipts"],
             weak_negative_abs_delta_J=sorted(weak), resources=stability["resources"], accuracy_gain_estimated=False),
        dict(f16=dict(formal_status="REFERENCE_UNAVAILABLE", roles=["F16-native-epoch", "F16-tracklet-adaptation"],
                      prototype=f16["method"], prototype_evidence_class="single_epoch_development_bound_diagnostic",
                      prototype_cases=cases, resource_isolation=f16["policy"]["resource_isolation"],
                      prototype_case_median_s=statistics.median(c["dev_case_report_elapsed_s"] for c in cases),
                      gap="full original search, identity competition and formal resource admission not completed"),
             m0=dict(formal_status="REFERENCE_UNAVAILABLE", local_status=m0["status"], g0_is_m0=False,
                     missing_for_reconstruction=m0["missing_for_reconstruction"]))
    )


def render(summary):
    """Render the paper-facing report from the same numbers as the JSON."""
    v4, v3, cu = (summary[key] for key in ("v4_1", "v3", "v4_cu"))
    refs, stability = summary["references"], summary["stability"]
    lines = [
        "# P11 冻结证据整理与主线复核｜2026-11-26",
        "",
        f"按[主方案 v1.64 冻结原件](../{PLAN}) §18.3、§19.3 和 §20 整理。",
        "这是冻结结果的复算和写作证据对表，不是新实验，也不改变方法准入。研究目的仍是判断两端匿名轨迹是否同物，并在证据不足时保留候选。",
        "",
        "## 1. v4.1 正式同步合成候选结果",
        "",
        "| 角色 | N=6 全对 | N=8 全对 | 本角色全对 | 候选 / 拒判 | TP / FP / FN | 单场核验提交中位 / 最大（秒） |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for role, entry in v4["roles"].items():
        a, n, s = entry["overall"], entry["by_design_n"], entry["overall"]["verified_commit_wall_s"]
        edges = " / ".join(str(a["edge_counts"][k]) for k in ("TP", "FP", "FN"))
        lines.append(f"| {role} | {n['6']['scene_exact']}/10 | {n['8']['scene_exact']}/10 | {a['scene_exact']}/20 | "
                     f"{a['candidate_outputs']} / {a['refused']} | {edges} | {s['median']:.2f} / {s['max']:.2f} |")
    test = v4["roles"]["test"]["overall"]
    loss = test["attributed_losses"]
    lines += [
        "",
        f"正式 test 整景全对 **{test['scene_exact']}/{test['families']}（{test['scene_exact'] / test['families']:.0%}）**。"
        f"{test['edge_counts']['FN']} 条漏配中，前端 **{loss['front_end']}**、准入 **{loss['admission']}**、"
        f"准入后关联 **{loss['association_misses']}**（约 {loss['association_misses'] / test['edge_counts']['FN']:.0%}）。"
        "这是漏配边归因，不是失败场景计数，不能判断各场是没进池还是入池后选错。",
        "",
        "三角色不合并；`candidate_only` 的确认数为 0，误确认风险未估计。单场 60 秒严格上限、2 GiB 地址空间限额不是实测内存；"
        "表中耗时截至主机核验提交，不含角色锁和标签评分，且未清页缓存。test 区间只针对冻结合成分布下的**整景失败率**，不是误确认风险。",
        "",
        "## 2. v3 与 v4 C/U 开发结果：只在各自批内比较",
        "",
        "| 对照 | 冻结结果 | 资源/比较边界 |",
        "|---|---|---|",
    ]
    g = v3["geometry"]
    for arm, label in (("production", "G0 宽度 4"), ("full_discrete_same_fit", "同单映射拟合全排列"),
                       ("high_reference", "高预算局部拟合参照")):
        result, cfg = g["overall"]["roles"][arm], g["role_settings"][arm]
        lines.append(f"| v3 N=5 geometry：{label} | {result['full_correct']}/10，只有 4 个物理几何块 | "
                     f"求解预算 {cfg['solver_budget_s']:.0f} 秒，求解器中位 {result['median_elapsed_s']:.3f} 秒；三臂不是同总预算 |")
    c = v3["completion"]["overall"]["arms"]
    s = v3["selective"]["evaluation"]
    s0, s1 = (s["arms"][key] for key in ("forced_top1", "selective_top1"))
    h = v3["heldout"]
    for k in K_VALUES:
        group = h["by_K"][k]
        e, m, f, b = (group["arms"][key] for key in ("endpoint", "heldout", "full_completion", "g0"))
        n = group["denominator"]
        lines.append(f"| v3 留出 K={k} | 端点 {e['full_correct']}/{n} → 留出 {m['full_correct']}/{n}，"
                     f"同生成器全窗 {f['full_correct']}/{n}，G0 {b['full_correct']}/{n}，top-2 {m['in_top2']}/{n} | "
                     f"留出路径中位 {m['median_wall_s']:.3f} 秒，30 秒单场上限；K=2/3 共用父场景 |")
    uc, uu = (cu["arms"][key] for key in ("C", "U"))
    lines += [
        f"| v3 两阶段补全 | 原 G0 {c['g0']['full_correct']}/40，补全与等上限宽 64 各 {c['completion']['full_correct']}/40；"
        f"有 {c['completion']['regressions']} 个原正确回退 | 中位 {c['g0']['wall_median_s']:.3f} / "
        f"{c['completion']['wall_median_s']:.3f} / {c['wide64']['wall_median_s']:.3f} 秒（进程启动至 worker 结果写盘）；按门停止 |",
        f"| v3 固定池选择性输出 | 开发评估 {s['physical_parents']} 个父场景、{s['scenes']} 视图：整景全对 "
        f"{s0['full_correct']} → {s1['full_correct']}，错误唯一输出 {s0['wrong']} → {s1['wrong']}，拒判 {s0['rejected']} → {s1['rejected']} | "
        f"子步骤共享 worker 墙钟中位 {s['timing']['median']:.3f} 秒；不是身份确认风险 |",
        f"| v4 同生成分布 C/U 新开发复验（本批已用） | {uc['scene_exact']}/32 → {uu['scene_exact']}/32；"
        f"U 未全对首个限制：未准入 {uu['first_limiting_stage']['not_admitted']}、池外 {uu['first_limiting_stage']['outside_top32']}、"
        f"池内误选 {uu['first_limiting_stage']['in_top32_wrong']} | 同为 60 秒/单线程/2 GiB；核验提交中位 "
        f"{uc['verified_commit_wall_s_report_rounded']['median']:.2f} → {uu['verified_commit_wall_s_report_rounded']['median']:.2f} 秒，"
        f"约 {cu['resource']['U_to_C_median_ratio_report_approx']:.2f} 倍；不替换正式配置 |",
        "",
        "同单映射拟合与高预算参照都只是**有限局部拟合**，不是连续位姿全局最优。C/U 同上限不等于同实耗，且不能与另一批 v4.1 test 比分。"
        "K=3 留出救回 1、回退 4；同一 top-2 的覆盖不变，负结果不能扩大为‘第三帧普遍无益’。",
        "",
        "## 3. 人工机制及强基线可用性",
        "",
        f"- **人工稳定性：**[机制复核]({Path(STABILITY_REVIEW).name})记录 {stability['public_views']} 份公开视图、"
        f"{stability['worker_receipts']} 份隔离回执。共用位姿的负对照保持交换对称；"
        f"各候选独立拟合后出现 {', '.join(f'{x:.2e}' for x in stability['weak_negative_abs_delta_J'])} 的弱排序，按预登记停止。"
        "它不是准确率证据，不修改 tie band 或开启规模扩展。",
        f"- **F16：**三个已用 dev 的单历元原型区间为 {', '.join(str(c['interval']) for c in refs['f16']['prototype_cases'])}；"
        "既非准确率，也没完成满匹配与竞争排除。原生和轨迹适配正式行均保留 `REFERENCE_UNAVAILABLE`。原型用 cgroup 隔离，"
        f"开发用例日志耗时中位 {refs['f16']['prototype_case_median_s']:.3f} 秒，不与 v4 核验提交或 G0 求解器耗时直接比较。",
        "- **M0：**缺原目标函数、候选生成/精化、阈值来源、预算和可重放工件；`REFERENCE_UNAVAILABLE`。G0 不代替 M0。",
        "- **TCA 与其他主表行：**旧证据保留，TCA 仍停在 `STOP_BEFORE_PILOT32`；本次未重验或补齐正式主表与消融。",
        "",
        "## 4. 派生范围、审核与可复算文件",
        "",
        f"- [冻结范围登记 v2]({Path(REG).name})、[机器汇总](20261126_p11_evidence_summary.json)、"
        "[v3 留出匿名失败阶段表](20261126_v3_heldout_failure_stage.csv)。表中每个编号对应一个物理父场景，K=2/3 各一行，"
        f"共 {h['parent_table_rows']} 行，不是 {h['parent_table_rows']} 个独立样本。录入只用既有父级计数、共用端点和 K=2 原样复用合同；"
        f"配对 G0 结局不同而汇总不能区分 K 的 {h['g0_unresolved_view_rows']} 行标记为 `unresolved_by_k_from_pair_summary`，不猜测。"
        "`heldout_exact=0` 且 `shared_top2_covers=1` 是同池终选错误，而非覆盖损失。编号只用于本表。",
        f"- 执行前与过程中，输入须匹配 {len(summary['source_sha256'])} 份已登记源文件哈希，核对角色和边计数守恒、"
        "v4.1 分层审计一致、v3 锁后摘要和登记绑定、按 K 反加 v3 匿名表与稳定性停止状态；"
        "校验失败不写入派生结果。脚本不遍历工作区，只读登记白名单。",
        "- **流程纠偏：**初步排查越过本步聚合范围，打开了 v4.1 私有锁后评分/接触回执，其中有已派生的逐族、逐帧评分字段。"
        "部分字段进入了本次工具输出。已停止该读取并追加到[用量账本](usage_events_20261117.jsonl)（`corrective_audit_v4_1_private_score_artifact_read`）。"
        "先前递归 JSON 排查也已中止，无法逐文件重建其读取范围，账本已单独补记"
        "（`corrective_audit_p11_recursive_json_probe`），因此不把本轮整体写成‘零标签相关字段读取’。"
        "本证据包不使用或导出这些私有字段，未重新运行正式批、求解或评分，也未改动原评分和锁。"
        "v4.1 逐族附表仅在确有论文需要时先另行登记派生范围，不能从聚合数推回。",
        "- 复算（只读比较三个产物）：`/home/ps/anaconda3/envs/shuangxing/bin/python -B scripts/build_p11_frozen_evidence_20261126.py`。",
        "",
        "## 5. 进度与下一步",
        "",
        "当前在 P11 冻结结果收口，可推进论文的实验协议、描述性结果、失败分析及局限初稿。"
        "按上次同一里程碑口径仍约 **70%**；本轮提高的是证据可追溯性，不是准确率或论文完成度。"
        "下一步先固定可以写入论文的主张与对照表，把同输入/同任务/同资源的强基线缺口和本地待补全文逐项挂到主张。"
        "正式泛化、身份确认风险和强基线优越性尚不能写成定论；若要继续追求新收益，先设独立开发门，不用已消费的正式批调参。",
        "导师的组内使用授权与项目目录可写的事实不变；旧版接触记录不全，不能用授权代替历史独立性证据。",
        "",
    ]
    return "\n".join(lines)


def build(root):
    raw = pinned(root, REG, REG_SHA)
    reg = json.loads(raw)
    hashes = reg["allowed_sources_sha256"]
    plan = reg["plan_binding"]
    require(tuple(reg["outputs"]) == OUT and plan["main_plan_version"] == "v1.64"
            and plan["plan_path"] == PLAN and hashes.get(PLAN) == plan["plan_sha256"] == PLAN_SHA
            and len(hashes) == EXPECTED_REGISTERED_SOURCES and STABILITY_REVIEW in hashes
            and all(name.startswith(("reports/", "runs/", "docs/archive/")) for name in hashes),
            "Unexpected P11 registration, source list or plan binding")
    # The registration hash is checked before allowing any source path named in it to be read.
    data = {}
    for key, digest in hashes.items():
        blob = pinned(root, key, digest)
        data[key] = json.loads(blob) if key.endswith(".json") else blob.decode("utf-8")
    v3, rows = development(data, hashes, reg["v3_heldout_table"]["expected_physical_parents"])
    require(len(rows) == reg["v3_heldout_table"]["expected_rows"], "Unexpected heldout table size")
    stability, refs = mechanisms_and_references(data)
    bundle = dict(schema_version="p11-evidence-snapshot-v1", date=reg["date"], registration_id=reg["registration_id"],
                  registration_sha256=REG_SHA, plan_binding=reg["plan_binding"], source_sha256=hashes,
                  scope=dict(derivation_mode="registered_artifact_projection_only", new_scores=False, solver_runs=0,
                             formal_family_rows_used_by_derivation=False, raw_payloads_opened_by_derivation=False,
                             earlier_scope_deviation_logged=True, scope_correction_events=reg["scope_correction_events"],
                             external_release_authorized=False),
                  v4_1=v4_formal(data, hashes), v3=v3, stability=stability, references=refs,
                  v4_cu=cu_development(data["reports/v4统一局部重拟合独立开发验证结果_20261124.md"],
                                       data["reports/20261124_v4_cu_failure_funnel.json"]))
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return {name: text.encode("utf-8") for name, text in zip(OUT, (
        json.dumps(bundle, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        stream.getvalue(), render(bundle)), strict=True)}


def check_or_write(root, outputs, write):
    missing = []
    # Precheck all existing paths before writing any missing output. Never overwrite a prior snapshot.
    for name, data in outputs.items():
        path = file_at(root, name)
        if write and not path.exists():
            missing.append((path, data))
        else:
            require(path.read_bytes() == data, f"P11 derived output differs: {name}")
    for path, data in missing:
        with path.open("xb") as handle:
            handle.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=ROOT, type=Path, help="root of workspace or allowlisted snapshot")
    parser.add_argument("--write", action="store_true", help="create missing outputs without replacing existing files")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    outputs = build(root)
    check_or_write(root, outputs, args.write)
    print(json.dumps({"status": "P11_FROZEN_EVIDENCE_VERIFIED", "mode": "write" if args.write else "verify",
                      "outputs_sha256": {p: sha256(b).hexdigest() for p, b in outputs.items()}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
