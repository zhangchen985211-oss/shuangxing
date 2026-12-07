"""Check the P11 numeric tables against four frozen aggregate artifacts."""

import hashlib
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/P11实验协议结果资源局限与论文映射_20261122.md"
DEV_PARENTS = (
    ("061f0a8a68cf59d3", 5, 2),
    ("3f07a7f2ce955a86", 7, 2),
    ("6a5cd909e1b1bc3f", 6, 3),
)


def read_frozen(relative, digest):
    contents = (ROOT / relative).read_bytes()
    if hashlib.sha256(contents).hexdigest() != digest:
        raise ValueError(f"Frozen artifact changed: {relative}")
    return json.loads(contents)


def check_table(text, header, expected):
    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines) if line.startswith(header)]
    if len(starts) != 1:
        raise ValueError(f"Expected exactly one table with header {header!r}")
    start = starts[0]
    if not re.fullmatch(r"\|(?:\s*:?-{3,}:?\s*\|)+", lines[start + 1]):
        raise ValueError(f"Invalid table separator after {header!r}")
    rows = []
    for line in lines[start + 2:]:
        if not line.startswith("|"):
            break
        rows.append(tuple(cell.strip() for cell in line.strip().strip("|").split("|")))
    if len(rows) != len(expected):
        raise ValueError(f"{header}: found {len(rows)} rows, expected {len(expected)}")
    for offset, (row, match) in enumerate(zip(rows, expected), start + 3):
        if row != match:
            raise ValueError(f"{REPORT.name}:{offset}: got {row!r}, expected {match!r}")
    return len(rows)


def check_prose(text, *excerpts):
    for excerpt in excerpts:
        if excerpt not in text:
            raise ValueError(f"Missing or changed report summary: {excerpt!r}")


def role_row(role, label, result):
    counts = (result[k] for k in ("families", "candidate_outputs", "refused", "scene_exact"))
    edges = " / ".join(str(result["edge_counts"][k]) for k in ("TP", "FP", "FN"))
    return (role, label, *map(str, counts), edges)


def audit(text):
    strata = read_frozen("reports/v4_1_stratified_results_audit_20261122.json",
                         "69ec9129fc67b1fc01417af9a1d18b470791f5f36fac2095125404b0b7fa017a")
    by_n, by_baseline = [], []
    for role in ("select", "check", "test"):
        r = strata["roles"][role]
        for label, result in (("N=6", r["by_design_n"]["6"]), ("N=8", r["by_design_n"]["8"]),
                              ("合计", r["overall"])):
            wall = result["verified_commit_wall_s"]
            by_n.append((*role_row(role, label, result), f"{wall['median']:.2f} / {wall['max']:.2f} s"))
        for baseline in ("0.3", "3.0"):
            by_baseline.append(role_row(role, f"{baseline} km", r["by_baseline_km_descriptive_only"][baseline]))
    test = strata["roles"]["test"]["overall"]
    loss = test["attributed_losses"]
    failure = strata["test_failure_interval"]
    upper = failure["upper_by_stratum"]
    check_prose(text,
                f"{test['edge_counts']['FN']} 条漏配由前端 {loss['front_end']}、准入 {loss['admission']}、"
                f"准入后关联 {loss['association_misses']} 构成",
                f"同时 {failure['simultaneous_coverage']:.0%} 上界为 N=6 的 {upper['6']:.2%}、"
                f"N=8 的 {upper['8']:.2%}，等权上界为 {failure['equal_weight_upper']:.2%}")

    tca = read_frozen("runs/20261121_tca_joint_dev_v1/audit.json",
                       "6691ccee56adc13cd2b3e782b067765e0f8353aff6782fd8a27d3a151b7535ea")
    tca_cases = {case["case_id"]: case for case in tca["cases"]}
    f16 = read_frozen("reports/20261122_f16_native_epoch_isolated_v3_report.json",
                       "4255c61591fd776db3ec1267eefe0a5b41991e47a0262abc96dbf983b7e06b4e")
    tca_rows, f16_rows = [], []
    for parent, n, k in DEV_PARENTS:
        pair = [tca_cases[f"{parent}/{arm}"] for arm in ("b0_b1_v1", "joint_b1_v2")]
        metrics = [case["metrics"] for case in pair]
        leaves = metrics[0]["replayed_leaves"]
        if leaves != metrics[1]["replayed_leaves"]:
            raise ValueError(f"TCA leaf counts differ between arms: {parent}")
        signs = []
        for item in metrics:
            num = int(item["global_gap_exact"]["numerator"])
            signs.append("正" if num > 0 else "负" if num < 0 else "零")
        tca_rows.append((f"N={n}, K={k}", str(leaves),
                         " / ".join(f"{case['elapsed_s']:.2f}" for case in pair),
                         " / ".join(f"{case['peak_rss_mib']:.2f}" for case in pair),
                         " / ".join(str(m["minimum_competition_lower_integer"]) for m in metrics),
                         " / ".join(signs)))
        case = f16["cases"][parent]
        s = case["summary"]
        f16_rows.append((f"N={n}", f"`{json.dumps(s['interval'], separators=(',', ':'))}`",
                         f"{s['unchecked_cells']}/{s['product_frontier_count']}", f"{case['elapsed_seconds']:.3f}"))

    wide = read_frozen("runs/20261122_f16_wide_rotation_support_v1/analysis.json",
                        "1cd81ab9ed3ffa6709614633f9651b48a728106ac55638d7d553a39e58dfb2c6")
    pairs = sorted(wide["parent_pairs"].items(), key=lambda item: int(item[0]))
    for cap, pair in pairs:
        if any(pair["radius"][key] != pair["projection"][key] for key in ("local_upper", "excluded_edges")):
            raise ValueError(f"Wide-rotation arms differ at cap {cap}")
    if wide["global_interval_before"] != wide["global_interval_after"]:
        raise ValueError("Wide-rotation global interval changed")
    caps = "、".join(cap for cap, _ in pairs)
    uppers = "、".join(str(pair["radius"]["local_upper"]) for _, pair in pairs)
    check_prose(text, f"内部拆分上限为 {caps} 时，局部上界均为 {uppers}",
                f"全域区间仍为 `{json.dumps(wide['global_interval_after'], separators=(',', ':'))}`")

    return {
        "v4_1_design_rows": check_table(text, "| 角色 | 设计层 |", by_n),
        "v4_1_baseline_rows": check_table(text, "| 角色 | 基线 |", by_baseline),
        "tca_dev_paired_rows": check_table(text, "| 已用父场景 | 配对最终叶盒 |", tca_rows),
        "f16_dev_rows": check_table(text, "| 已用父场景轨数 | 基数区间 |", f16_rows),
    }


if __name__ == "__main__":
    counts = audit(REPORT.read_text(encoding="utf-8"))
    print(json.dumps({"status": "passed_p11_numeric_tables", **counts, "rows": sum(counts.values())}))
