"""Plot the frozen v4.1 role aggregates for the current paper evidence table."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parents[1]
RECEIPTS = {
    "select": "reports/20261120_v4_1_select_v1_receipt.json",
    "check": "reports/20261120_v4_1_check_test_v1_check_receipt.json",
    "test": "reports/20261120_v4_1_check_test_v1_test_receipt.json",
}
OUTPUT = ROOT / "reports/figures/v4_1_candidate_summary_20261121"


def main() -> None:
    data = {}
    sources = {}
    for role, name in RECEIPTS.items():
        raw = (ROOT / name).read_bytes()
        receipt = json.loads(raw)
        aggregate = receipt["aggregate"]
        if aggregate["assigned_role"] != role or receipt["candidate_id"] != "exact_f0_norm_r2_one_subset_v1":
            raise ValueError(f"Unexpected role or configuration in {name}")
        if (aggregate["all"]["families"] != 20 or aggregate["confirmed"] != 0
                or set(aggregate["design_strata"]) != {"6", "8"}):
            raise ValueError(f"Unexpected family design or confirmation scope in {name}")
        data[role] = aggregate["all"]
        sources[name] = hashlib.sha256(raw).hexdigest()

    roles = list(RECEIPTS)
    exact = [data[role]["scene_exact"] for role in roles]
    candidate = [data[role]["candidate_outputs"] for role in roles]
    test = data["test"]
    loss_keys = ("front_end", "admission", "association_misses")
    losses = [test["attributed_losses"][key] for key in loss_keys]
    if sum(losses) != test["edge_counts"]["FN"]:
        raise ValueError("False-negative attribution does not reconcile")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.titlesize": 11, "pdf.fonttype": 42})
    fig, (scene_ax, loss_ax) = plt.subplots(1, 2, figsize=(10.8, 5.1),
                                          gridspec_kw={"width_ratios": [1.25, 1]})
    fig.subplots_adjust(left=.075, right=.965, top=.79, bottom=.26, wspace=.56)
    fig.suptitle("v4.1 synchronous synthetic candidate evaluation", y=.96, fontsize=14)
    width = .34
    for counts, offset, label, color in ((exact, -width / 2, "Exact scene match", "#2166ac"),
                                        (candidate, width / 2, "Candidate output", "#8e98a3")):
        bars = scene_ax.bar([i + offset for i in range(len(roles))],
                            [count / 20 for count in counts], width, label=label,
                            color=color, zorder=3)
        scene_ax.bar_label(bars, labels=[f"{count}/20" for count in counts], padding=4, fontsize=9)
    scene_ax.set(ylim=(0, 1.08), ylabel="Proportion of all families",
                 title="Scene outcomes by evaluation role")
    scene_ax.set_xticks(range(len(roles)), ["Select\nrun check", "Check\nrun gate", "Test\ndescriptive"])
    scene_ax.set_yticks([0, .2, .4, .6, .8, 1.])
    scene_ax.yaxis.set_major_formatter(PercentFormatter(1))
    scene_ax.grid(axis="y", color="#e2e6e9", linewidth=.6, zorder=0)
    scene_ax.legend(loc="lower left", bbox_to_anchor=(0, 1.11), ncol=2,
                    frameon=False, fontsize=9, borderaxespad=0)

    bars = loss_ax.barh(range(3), losses, color="#2166ac", height=.55, zorder=3)
    loss_ax.bar_label(bars, padding=5)
    loss_ax.set_yticks(range(3), ["Image front end", "Input admission", "Association"])
    loss_ax.invert_yaxis()
    loss_ax.set(xlim=(0, max(losses) * 1.17), xlabel="Missed true associations (FN)",
                title="Test missed-association attribution")
    loss_ax.set_xticks(range(0, 36, 5))
    loss_ax.grid(axis="x", color="#e2e6e9", linewidth=.6, zorder=0)
    for ax in (scene_ax, loss_ax):
        ax.spines[["top", "right"]].set_visible(False)
    fig.text(.075, .105, "One fixed configuration. Descriptive proportions use 20 families per role, including refusals.",
             fontsize=9, color="#414851")
    fig.text(.075, .065, "Test FN attribution sums to 39. Candidate-only outputs. Source data are the three archived role aggregates.",
             fontsize=9, color="#414851")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    png, pdf = OUTPUT.with_suffix(".png"), OUTPUT.with_suffix(".pdf")
    fig.savefig(png, dpi=220, facecolor="white")
    fig.savefig(pdf, facecolor="white", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    script = Path(__file__).resolve()
    manifest = {
        "sources_sha256": sources,
        "configuration": "exact_f0_norm_r2_one_subset_v1",
        "role_counts": {role: {"families": data[role]["families"],
                               "scene_exact": data[role]["scene_exact"],
                               "candidate_outputs": data[role]["candidate_outputs"]} for role in roles},
        "test_fn_attribution": dict(zip(loss_keys, losses, strict=True)),
        "script": str(script.relative_to(ROOT)), "script_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
        "python": sys.executable, "matplotlib": matplotlib.__version__,
        "figure_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in (png, pdf)},
    }
    OUTPUT.with_suffix(".json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest["role_counts"], ensure_ascii=False))


if __name__ == "__main__":
    main()
