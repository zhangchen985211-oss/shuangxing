from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle
from matplotlib.lines import Line2D
import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = Path('/home/DATA/Downloads/UsrSourceCode/ZhangPan/shuangxing')
OUT = ROOT / 'reports' / 'figures'
OUT.mkdir(parents=True, exist_ok=True)
PPTX_PATH = ROOT / 'reports' / 'v4_1_group_meeting_materials_20261123.pptx'
MD_PATH = ROOT / 'reports' / '组会汇报说明_20261123.md'

CJK_FONT_PATH = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
font_manager.fontManager.addfont(CJK_FONT_PATH)
FONT = font_manager.FontProperties(fname=CJK_FONT_PATH).get_name()
plt.rcParams.update({
    'font.family': FONT,
    'axes.unicode_minus': False,
    'figure.dpi': 160,
    'savefig.dpi': 220,
    'axes.titlesize': 16,
    'axes.labelsize': 12,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
})

BLUE = '#2b6cb0'
DARK_BLUE = '#1f4e79'
GREEN = '#2f855a'
ORANGE = '#dd6b20'
RED = '#c53030'
GRAY = '#8b98a5'
DARK = '#1f2933'
MID = '#52606d'
LIGHT = '#edf2f7'
PALE_BLUE = '#e6f0fa'
PALE_GREEN = '#e6f4ea'
PALE_ORANGE = '#fff2e5'
PALE_RED = '#fde8e8'


def save_both(fig, stem: str):
    fig.savefig(OUT / f'{stem}.png', bbox_inches='tight', facecolor='white')
    fig.savefig(OUT / f'{stem}.pdf', bbox_inches='tight', facecolor='white')
    plt.close(fig)


def add_value(ax, x, y, text, color=DARK, fontsize=12, ha='center', va='bottom'):
    ax.text(x, y, text, ha=ha, va=va, fontsize=fontsize, color=color, fontweight='bold')


def scene_metric_figure():
    fig = plt.figure(figsize=(16, 9), facecolor='white')
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.08], hspace=0.22, wspace=0.18)
    ax = fig.add_subplot(gs[0, :])
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 5.4)
    ax.axis('off')
    ax.text(0, 5.15, '一场“双星匿名轨迹关联”场景里发生了什么', fontsize=22, fontweight='bold', color=DARK)
    ax.text(0, 4.76, '输入是两台相机看到的匿名轨迹，输出是跨相机的一对一匹配候选。真实目标身份只在评分侧用于核验。', fontsize=12, color=MID)

    cam_a = FancyBboxPatch((0.35, 1.1), 4.25, 3.2, boxstyle='round,pad=0.04,rounding_size=0.08',
                           linewidth=1.5, edgecolor=BLUE, facecolor=PALE_BLUE)
    cam_b = FancyBboxPatch((11.4, 1.1), 4.25, 3.2, boxstyle='round,pad=0.04,rounding_size=0.08',
                           linewidth=1.5, edgecolor=GREEN, facecolor=PALE_GREEN)
    ax.add_patch(cam_a)
    ax.add_patch(cam_b)
    ax.text(0.65, 3.98, '相机 A 的匿名轨迹', fontsize=15, fontweight='bold', color=DARK_BLUE)
    ax.text(11.7, 3.98, '相机 B 的匿名轨迹', fontsize=15, fontweight='bold', color=GREEN)
    ax.text(0.65, 3.62, 't₁ = 44 s       t₂ = 76 s', fontsize=11, color=MID)
    ax.text(11.7, 3.62, 't₁ = 44 s       t₂ = 76 s', fontsize=11, color=MID)

    ys = [3.05, 2.35, 1.65]
    labels_a = ['A-0', 'A-1', 'A-2']
    labels_b = ['B-1000', 'B-1001', 'B-1002']
    colors = [BLUE, ORANGE, RED]
    for y, la, lb, c in zip(ys, labels_a, labels_b, colors):
        ax.add_patch(Circle((1.05, y), 0.13, facecolor=c, edgecolor='white', linewidth=1.2))
        ax.text(1.35, y, la, va='center', fontsize=12, color=DARK)
        ax.add_patch(Circle((12.1, y), 0.13, facecolor=c, edgecolor='white', linewidth=1.2))
        ax.text(12.4, y, lb, va='center', fontsize=12, color=DARK)
    ax.text(2.25, 2.15, '编号经过独立随机置换\n不能靠同号配对', ha='center', va='center', fontsize=11, color=MID)

    # Correct edges
    for ya, yb, c in zip(ys, ys, colors):
        ax.add_patch(FancyArrowPatch((2.0, ya), (11.75, yb), arrowstyle='-|>', mutation_scale=14,
                                     linewidth=2.2, color=c, alpha=0.85, connectionstyle='arc3,rad=0'))
    # Wrong candidate
    ax.add_patch(FancyArrowPatch((2.0, ys[0]), (11.75, ys[2]), arrowstyle='-|>', mutation_scale=12,
                                 linewidth=1.8, linestyle='--', color=RED, alpha=0.8,
                                 connectionstyle='arc3,rad=-0.12'))
    ax.text(6.9, 4.05, '求解器候选映射', ha='center', va='center', fontsize=13, fontweight='bold', color=DARK)
    ax.text(7.5, 3.57, '绿色/橙色/红色实线代表正确关系，红色虚线代表一个可能的错配边',
            ha='center', va='center', fontsize=10.5, color=MID)

    ax2 = fig.add_subplot(gs[1, 0])
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 4.8)
    ax2.axis('off')
    ax2.text(0, 4.5, '“输出候选”是什么意思', fontsize=16, fontweight='bold', color=DARK)
    candidate_box = FancyBboxPatch((0.2, 2.55), 9.4, 1.35, boxstyle='round,pad=0.04,rounding_size=0.06',
                                   linewidth=1.2, edgecolor=BLUE, facecolor=PALE_BLUE)
    exact_box = FancyBboxPatch((0.2, 0.55), 9.4, 1.35, boxstyle='round,pad=0.04,rounding_size=0.06',
                               linewidth=1.2, edgecolor=GREEN, facecolor=PALE_GREEN)
    ax2.add_patch(candidate_box)
    ax2.add_patch(exact_box)
    ax2.text(0.5, 3.48, 'candidate_only', fontsize=14, fontweight='bold', color=BLUE)
    ax2.text(0.5, 3.05, '求解器完成了关联并返回至少一条匹配边，输出格式合法，运行没有被拒绝。', fontsize=11, color=DARK)
    ax2.text(0.5, 2.72, '其中可能含有错边、漏边或不完整映射。它代表“有一个候选解释”。', fontsize=11, color=MID)
    ax2.text(0.5, 1.48, 'scene_exact', fontsize=14, fontweight='bold', color=GREEN)
    ax2.text(0.5, 1.05, '同一场景的全部共同身份都被正确匹配，且没有多余边。', fontsize=11, color=DARK)
    ax2.text(0.5, 0.72, '这是场景级全通过条件，要求比“输出候选”严格得多。', fontsize=11, color=MID)

    ax3 = fig.add_subplot(gs[1, 1])
    ax3.set_xlim(0, 10)
    ax3.set_ylim(0, 4.8)
    ax3.axis('off')
    ax3.text(0, 4.5, '三类指标分别看什么', fontsize=16, fontweight='bold', color=DARK)
    rows = [
        ('候选率', '19/20 = 95%', '有没有返回一个候选结果', BLUE, PALE_BLUE),
        ('整景全对率', '7/20 = 35%', '一场中所有共同身份是否全部正确', GREEN, PALE_GREEN),
        ('边级 P/R/F1', '77.1% / 72.1% / 74.5%', '逐条匹配边的精确程度和覆盖程度', ORANGE, PALE_ORANGE),
    ]
    for i, (name, val, desc, c, bg) in enumerate(rows):
        y = 3.55 - i * 1.22
        box = FancyBboxPatch((0.2, y - 0.38), 9.4, 0.88, boxstyle='round,pad=0.03,rounding_size=0.05',
                             linewidth=1.0, edgecolor=c, facecolor=bg)
        ax3.add_patch(box)
        ax3.text(0.48, y + 0.12, name, fontsize=12.5, fontweight='bold', color=c)
        ax3.text(3.05, y + 0.12, val, fontsize=12.5, fontweight='bold', color=DARK)
        ax3.text(0.48, y - 0.16, desc, fontsize=10.5, color=MID)
    fig.suptitle('v4.1 test 的概念解释', x=0.5, y=0.985, fontsize=13, color=MID)
    save_both(fig, 'v4_1_scene_and_metric_explainer_20261123')


def results_figure():
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), constrained_layout=True)
    fig.suptitle('v4.1 test 冻结结果：候选覆盖、整景正确、边级质量与耗时', fontsize=21, fontweight='bold', color=DARK)

    labels = ['N=6', 'N=8', '合计']
    candidate = np.array([100, 90, 95])
    exact = np.array([20, 50, 35])
    x = np.arange(len(labels))
    w = 0.34
    ax = axes[0, 0]
    ax.bar(x - w/2, candidate, w, label='输出候选', color=GRAY)
    ax.bar(x + w/2, exact, w, label='整景全对', color=BLUE)
    for i, (c, e) in enumerate(zip([10, 9, 19], [2, 5, 7])):
        ax.text(i - w/2, candidate[i] + 3, f'{c}/{[10,10,20][i]}', ha='center', fontsize=11, fontweight='bold')
        ax.text(i + w/2, exact[i] + 3, f'{e}/{[10,10,20][i]}', ha='center', fontsize=11, fontweight='bold')
    ax.set_ylim(0, 115)
    ax.set_ylabel('场景比例 (%)')
    ax.set_title('场景级结果', loc='left', fontweight='bold')
    ax.set_xticks(x, labels)
    ax.grid(axis='y', alpha=0.25)
    ax.legend(frameon=False, loc='upper right')
    ax.text(0.02, -0.18, '候选率是“有没有返回结果”，整景全对率是“全场是否一条都不错”。', transform=ax.transAxes, fontsize=10, color=MID)

    precision = np.array([64.41, 87.50, 77.10])
    recall = np.array([63.33, 78.75, 72.14])
    f1 = np.array([63.87, 82.89, 74.54])
    ax = axes[0, 1]
    for vals, color, name in [(precision, BLUE, '精确率 P'), (recall, GREEN, '召回率 R'), (f1, ORANGE, 'F1')]:
        ax.plot(x, vals, marker='o', linewidth=2.6, markersize=7, color=color, label=name)
        for i, v in enumerate(vals): ax.text(i, v + 3.2, f'{v:.1f}%', ha='center', fontsize=10, color=color, fontweight='bold')
    ax.set_ylim(0, 108)
    ax.set_ylabel('边级指标 (%)')
    ax.set_title('匹配边质量', loc='left', fontweight='bold')
    ax.set_xticks(x, labels)
    ax.grid(axis='y', alpha=0.25)
    ax.legend(frameon=False, loc='lower left')
    ax.text(0.02, -0.18, 'N=8 的边级质量较高，但 N=6 的整景全对只有 2/10，场景级门槛更严格。', transform=ax.transAxes, fontsize=10, color=MID)

    ax = axes[1, 0]
    loss_names = ['前端漏检', '准入损失', '关联遗漏']
    loss_vals = [4, 5, 30]
    colors = [BLUE, ORANGE, RED]
    bars = ax.barh(loss_names, loss_vals, color=colors)
    ax.invert_yaxis()
    ax.set_xlim(0, 35)
    ax.set_xlabel('漏掉的真匹配边数')
    ax.set_title('39 条漏配边的环节归因', loc='left', fontweight='bold')
    ax.grid(axis='x', alpha=0.25)
    for b, v in zip(bars, loss_vals):
        ax.text(v + 0.6, b.get_y() + b.get_height()/2, f'{v}  ({v/39*100:.1f}%)', va='center', fontsize=11, fontweight='bold')
    ax.text(0.02, -0.2, '这是边数，不是场景数。30/39 = 76.9% 的漏配发生在准入后的关联阶段。', transform=ax.transAxes, fontsize=10, color=MID)

    ax = axes[1, 1]
    med = np.array([3.86, 5.70, 4.21])
    mx = np.array([4.25, 6.74, 6.74])
    ax.bar(x - w/2, med, w, label='中位数', color=BLUE)
    ax.bar(x + w/2, mx, w, label='最大值', color=GRAY)
    for i, (a, b) in enumerate(zip(med, mx)):
        ax.text(i-w/2, a+0.12, f'{a:.2f}', ha='center', fontsize=10, fontweight='bold')
        ax.text(i+w/2, b+0.12, f'{b:.2f}', ha='center', fontsize=10, fontweight='bold')
    ax.axhline(60, color=RED, linestyle='--', linewidth=1.5, label='60 秒上限')
    ax.set_ylim(0, 66)
    ax.set_ylabel('单场 verified commit wall time (s)')
    ax.set_title('计算开销', loc='left', fontweight='bold')
    ax.set_xticks(x, labels)
    ax.grid(axis='y', alpha=0.25)
    ax.legend(frameon=False, loc='upper left')
    ax.text(0.02, -0.2, '本批没有超时。时间口径含启动、读取、前端、求解和单场核验，当前只代表 CPU 配置。', transform=ax.transAxes, fontsize=10, color=MID)

    save_both(fig, 'v4_1_test_results_overview_20261123')


def edge_flow_figure():
    fig, ax = plt.subplots(figsize=(16, 7.6))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 8)
    ax.axis('off')
    ax.text(0.2, 7.45, '从一场景结果到边级指标：为什么“95% 有候选”仍然只有 35% 整景全对', fontsize=21, fontweight='bold', color=DARK)
    ax.text(0.2, 7.03, '两个分母同时存在：场景分母是 20 个基础族，边级分母来自 20 个场景中共同可见的真实跨相机关系。', fontsize=12, color=MID)

    # Scene-level track
    ax.text(0.35, 5.95, '场景级（20 个场景）', fontsize=15, fontweight='bold', color=DARK)
    scene_boxes = [
        (0.45, '20\n全部进入分母', DARK_BLUE, PALE_BLUE),
        (4.55, '19\n输出候选', BLUE, PALE_BLUE),
        (8.65, '7\n整景全对', GREEN, PALE_GREEN),
    ]
    for i, (x, text, edge, face) in enumerate(scene_boxes):
        ax.add_patch(FancyBboxPatch((x, 4.85), 2.65, 1.1, boxstyle='round,pad=0.04,rounding_size=0.06',
                                    linewidth=1.7, edgecolor=edge, facecolor=face))
        ax.text(x+1.325, 5.4, text, ha='center', va='center', fontsize=15, fontweight='bold', color=edge)
        if i < 2:
            ax.add_patch(FancyArrowPatch((x+2.75, 5.4), (scene_boxes[i+1][0]-0.1, 5.4), arrowstyle='-|>', mutation_scale=17, linewidth=1.8, color=MID))
    ax.text(12.0, 5.4, '12 个场景有候选但未整景全对\n+ 1 个场景拒判', va='center', fontsize=12, color=MID)

    # Edge-level track
    ax.text(0.35, 3.95, '边级（共同身份关系）', fontsize=15, fontweight='bold', color=DARK)
    boxes = [
        (0.45, '140\n真实共同边', DARK_BLUE, PALE_BLUE),
        (4.1, '101\n正确边 TP', GREEN, PALE_GREEN),
        (7.75, '30\n多余错边 FP', RED, PALE_RED),
        (11.4, '39\n漏掉真边 FN', ORANGE, PALE_ORANGE),
    ]
    for x, text, edge, face in boxes:
        ax.add_patch(FancyBboxPatch((x, 2.7), 2.55, 0.98, boxstyle='round,pad=0.04,rounding_size=0.06',
                                    linewidth=1.6, edgecolor=edge, facecolor=face))
        ax.text(x+1.275, 3.19, text, ha='center', va='center', fontsize=14, fontweight='bold', color=edge)
    ax.text(0.55, 2.05, '预测边 = TP + FP = 131', fontsize=12, color=DARK)
    ax.text(4.05, 2.05, '精确率 P = TP / (TP + FP) = 101 / 131 = 77.1%', fontsize=12, color=BLUE, fontweight='bold')
    ax.text(9.2, 2.05, '召回率 R = TP / (TP + FN) = 101 / 140 = 72.1%', fontsize=12, color=GREEN, fontweight='bold')
    ax.text(4.05, 1.48, 'F1 = 2PR / (P + R) = 74.5%', fontsize=13, color=ORANGE, fontweight='bold')

    # attribution strip
    ax.text(0.35, 0.83, '39 条 FN 的来源', fontsize=13, fontweight='bold', color=DARK)
    starts = [0.45, 2.65, 5.05]
    widths = [1.6, 2.0, 9.0]
    cs = [BLUE, ORANGE, RED]
    labels = ['前端 4', '准入 5', '关联 30']
    for x, width, c, label in zip(starts, widths, cs, labels):
        ax.add_patch(Rectangle((x, 0.25), width, 0.35, facecolor=c, edgecolor='none'))
        ax.text(x+width/2, 0.425, label, ha='center', va='center', fontsize=10, color='white', fontweight='bold')
    ax.text(14.35, 0.425, '合计 39', ha='center', va='center', fontsize=11, color=DARK, fontweight='bold')
    fig.text(0.01, 0.01, '注意：edge-level 指标不等于 scene_exact。场景级要求一场的所有共同边同时正确。', fontsize=10, color=MID)
    save_both(fig, 'v4_1_scene_vs_edge_metrics_20261123')


def paper_context_figure():
    labels = ['本项目\nv4.1 test', 'Jiang\n联合方法', 'Jiang\nBVP-CAR', 'Shen\n30° G1', 'Shen\n120° G1']
    precision = np.array([77.10, 100.0, 48.77, 99.80, 77.94])
    recall = np.array([72.14, 100.0, 100.0, 99.80, 94.10])
    f1 = np.array([74.54, 100.0, 65.56, np.nan, np.nan])
    x = np.arange(len(labels))
    w = 0.23
    fig = plt.figure(figsize=(16, 9.2), facecolor='white')
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.66], hspace=0.32)
    ax = fig.add_subplot(gs[0])
    ax.bar(x-w, precision, w, color=BLUE, label='精确率 / Final precision')
    ax.bar(x, recall, w, color=GREEN, label='召回率 / Recall')
    valid = ~np.isnan(f1)
    ax.bar(x[valid]+w, f1[valid], w, color=ORANGE, label='F1')
    for i in range(len(x)):
        for pos, val in [(x[i]-w, precision[i]), (x[i], recall[i])]:
            ax.text(pos, val+2.5, f'{val:.1f}', ha='center', fontsize=9.5, fontweight='bold')
        if valid[i]: ax.text(x[i]+w, f1[i]+2.5, f'{f1[i]:.1f}', ha='center', fontsize=9.5, fontweight='bold')
    ax.set_ylim(0, 116)
    ax.set_ylabel('论文报告的边级或轨迹级指标 (%)')
    ax.set_xticks(x, labels)
    ax.set_title('公开工作中的指标上下文', loc='left', fontsize=18, fontweight='bold')
    ax.grid(axis='y', alpha=0.25)
    ax.legend(frameon=False, ncol=3, loc='upper left')
    fig.text(0.5, 0.925, '用于口径参照，不构成同任务排行榜', ha='center', fontsize=11, color=RED, fontweight='bold')

    ax2 = fig.add_subplot(gs[1])
    ax2.axis('off')
    rows = [
        ('本项目 v4.1', '双星、无星场/无外部相对位姿先验、同步匿名完整轨迹双射、K=2、candidate-only', 'scene_exact 35%；P/R/F1 = 77.1/72.1/74.5'),
        ('Jiang 2026', '三颗 LEO 观测 30 个 GEO，24 h、180 条短弧；使用观测器轨道/姿态和轨道动力学', '联合方法 P/R/F1 = 100/100/100；BVP-CAR P/R/F1 = 48.77/100/65.56'),
        ('Shen 2026', '双星、5 帧、12 s、1000 点目标密集簇；按交会角分组', '30° G1 P/R = 99.80/99.80；120° G1 P/R = 77.94/94.10'),
        ('Chen 2025', '短弧概率关联，使用轨道状态和不确定性传播', '一般仿真 TP rate 99.45%、FP rate 0.09%；星座近邻例 P = 40.5%'),
    ]
    col_x = [0.01, 0.17, 0.77]
    headers = ['工作', '输入与任务条件', '报告结果']
    for xh, h in zip(col_x, headers):
        ax2.text(xh, 0.92, h, fontsize=11.5, fontweight='bold', color=DARK)
    for r, row in enumerate(rows):
        y = 0.76 - r*0.2
        ax2.axhline(y+0.08, color='#d9e2ec', linewidth=0.8)
        ax2.text(col_x[0], y, row[0], fontsize=10.2, color=DARK, fontweight='bold', va='top')
        ax2.text(col_x[1], y, row[1], fontsize=9.5, color=MID, va='top', wrap=True)
        ax2.text(col_x[2], y, row[2], fontsize=9.5, color=DARK, va='top', wrap=True)
    fig.text(0.01, 0.01, '比较依据为项目本地留存的论文全文和审查报告。不同论文的观测先验、目标密度、时间窗、统计分母和输出定义均不同。', fontsize=10, color=MID)
    save_both(fig, 'v4_1_public_paper_context_20261123')


def add_textbox(slide, x, y, w, h, text, size=18, color=DARK, bold=False, align=PP_ALIGN.LEFT):
    tx = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tx.text_frame
    tf.clear()
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = RGBColor.from_string(color.lstrip('#'))
    return tx


def add_bullets(slide, x, y, w, h, bullets, size=17, color=DARK):
    tx = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tx.text_frame
    tf.clear()
    tf.word_wrap = True
    for i, item in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = item
        p.level = 0
        p.font.name = FONT
        p.font.size = Pt(size)
        p.font.color.rgb = RGBColor.from_string(color.lstrip('#'))
        p.space_after = Pt(7)
    return tx


def add_footer(slide, text='数据来源：v4.1 冻结 test 聚合回执、P11 证据材料和本地论文全文'):
    add_textbox(slide, 0.45, 7.12, 12.4, 0.22, text, size=8.5, color=MID)


def add_title(slide, title, subtitle=None):
    add_textbox(slide, 0.55, 0.25, 12.2, 0.55, title, size=25, color=DARK, bold=True)
    if subtitle:
        add_textbox(slide, 0.58, 0.86, 12.0, 0.35, subtitle, size=11, color=MID)


def make_deck():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # Slide 1
    slide = prs.slides.add_slide(blank)
    add_textbox(slide, 0.65, 0.7, 12.0, 0.75, '双星匿名轨迹关联项目', size=31, color=DARK, bold=True)
    add_textbox(slide, 0.68, 1.55, 11.6, 0.5, 'v4.1 冻结 test 的效果、指标口径与公开工作参照', size=22, color=BLUE, bold=True)
    add_textbox(slide, 0.7, 2.45, 11.5, 0.8, '一句话结论', size=18, color=ORANGE, bold=True)
    add_textbox(slide, 0.7, 3.05, 11.5, 1.15, '工程链路已经打通，20 个同步合成场景中 19 个输出了候选，但只有 7 个场景实现整景全对。当前主要瓶颈集中在跨星关联和候选选择。', size=24, color=DARK, bold=True)
    add_textbox(slide, 0.7, 5.05, 3.5, 0.45, '核心数字', size=17, color=MID, bold=True)
    for x, value, label, color in [(0.75, '19/20', '输出候选', BLUE), (4.35, '7/20', '整景全对', GREEN), (7.95, '77.1%', '边级精确率', ORANGE), (10.6, '4.21 s', '单场中位耗时', DARK_BLUE)]:
        slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(5.55), Inches(2.4), Inches(0.85)).fill.solid()
        shape = slide.shapes[-1]
        shape.fill.fore_color.rgb = RGBColor.from_string('F3F7FA')
        shape.line.color.rgb = RGBColor.from_string(color.lstrip('#'))
        tf = shape.text_frame; tf.clear(); tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = value; r.font.name = FONT; r.font.size = Pt(23); r.font.bold = True; r.font.color.rgb = RGBColor.from_string(color.lstrip('#'))
        p2 = tf.add_paragraph(); p2.alignment = PP_ALIGN.CENTER
        r2 = p2.add_run(); r2.text = label; r2.font.name = FONT; r2.font.size = Pt(10); r2.font.color.rgb = RGBColor.from_string(MID.lstrip('#'))
    add_footer(slide)

    # Slide 2
    slide = prs.slides.add_slide(blank)
    add_title(slide, '1. 先区分“输出候选”和“整景全对”', '一个场景里有多条跨相机关系，场景级全通过要求所有共同关系同时正确')
    slide.shapes.add_picture(str(OUT / 'v4_1_scene_and_metric_explainer_20261123.png'), Inches(0.45), Inches(1.25), width=Inches(12.4))
    add_footer(slide)

    # Slide 3
    slide = prs.slides.add_slide(blank)
    add_title(slide, '2. v4.1 test 的总体结果', '20 个场景全部计入分母，拒判不会从分母中删除')
    slide.shapes.add_picture(str(OUT / 'v4_1_test_results_overview_20261123.png'), Inches(0.35), Inches(1.1), width=Inches(12.65))
    add_footer(slide)

    # Slide 4
    slide = prs.slides.add_slide(blank)
    add_title(slide, '3. 为什么候选率 95% 仍然只有整景全对 35%', '场景级分母和边级分母回答的是两个不同问题')
    slide.shapes.add_picture(str(OUT / 'v4_1_scene_vs_edge_metrics_20261123.png'), Inches(0.35), Inches(1.1), width=Inches(12.65))
    add_footer(slide)

    # Slide 5
    slide = prs.slides.add_slide(blank)
    add_title(slide, '4. 与公开工作的关系', '下面的数值用于任务条件参照，不能直接组成同口径排行榜')
    slide.shapes.add_picture(str(OUT / 'v4_1_public_paper_context_20261123.png'), Inches(0.35), Inches(1.08), width=Inches(12.65))
    add_footer(slide, '论文来源：Jiang 2026 CJA、Shen 2026 ASR、Chen 2025 ASR；具体条件见项目本地审查报告')

    # Slide 6
    slide = prs.slides.add_slide(blank)
    add_title(slide, '5. 组会建议结论', '把当前结果定位为可复核的候选基线和失败诊断起点')
    add_bullets(slide, 0.9, 1.45, 11.6, 4.8, [
        '工程层面：数据隔离、前端、求解、评分和独立回放链路已经打通。',
        '效果层面：19/20 场景能输出候选，7/20 场景整景全对，当前仍不足以支撑身份确认。',
        '错误层面：39 条漏配边中 30 条发生在准入后的关联阶段，优先检查候选排序覆盖和入围后的精化选择。',
        '比较层面：公开论文常使用更强的轨道、姿态或星历先验，或采用不同的轨迹/边级分母，数值只能作为上下文。',
        '下一步：固定前端和准入，在已用 train/dev 上分离验证“正确映射未入围”和“入围后误选”，再决定是否登记新的独立评测。',
    ], size=18)
    add_textbox(slide, 0.9, 6.25, 11.5, 0.55, '汇报时建议先展示“19/20 候选 → 7/20 全对”的落差，再解释 30/39 漏配来自关联阶段。', size=17, color=RED, bold=True)
    add_footer(slide)

    prs.save(PPTX_PATH)


def write_notes():
    MD_PATH.write_text('''# v4.1 组会汇报说明

## 一句话结论

当前项目已经形成从匿名输入、图像前端、轨迹构造、跨星候选关联到独立评分和回放的完整实验链路。冻结的 v4.1 test 中，20 个同步合成基础族有 19 个输出候选，7 个实现整景全对。候选生成已经可运行，跨星关联仍是主要瓶颈。

## 1. “场景”是什么

一个场景是一次完整的双星观测任务样本。当前 v4.1 test 中，一个基础族包含两台相机的观测序列，每台相机有 61 帧。求解器从两台相机各自的匿名轨迹中选择配对曝光，并在当前配置中使用 K=2 的两个曝光窗口进行跨相机关联。

`N=6` 和 `N=8` 表示设计层中共同目标的数量，表示一场中应被关联的共同目标规模，不表示帧数。test 中 N=6 和 N=8 各有 10 个基础族，总计 20 个场景。

## 2. “输出候选”是什么

`candidate_only` 表示求解器完成了合法运行并返回至少一条跨相机匹配边。它说明系统找到了一个可计算的解释，可能存在错边、漏边或不完整映射。

19/20 = 95% 的候选率只回答“有没有输出候选”，不回答“候选中的每一条边是否正确”。当前确认数为 0，没有执行 `confirmed_match`，也没有估计误确认风险。

## 3. “整景全对”是什么

`scene_exact` 是场景级指标。一场通过需要满足以下条件。

- 两台相机在所选曝光中存在共同可见目标。
- 输出是合法的一对一匹配。
- 所有共同可见目标都被正确匹配。
- 没有多余的错配边。

因此只要一场中漏掉一条真边，或者多输出一条错边，该场就不能算整景全对。7/20 = 35% 的含义是 20 个场景中有 7 个满足这一整场条件。

## 4. 各个百分比和参数

| 指标 | 当前 test 数值 | 含义 |
|---|---:|---|
| 候选率 | 19/20 = 95% | 20 个场景中有 19 个返回候选 |
| 整景全对率 | 7/20 = 35% | 20 个场景中有 7 个场景的全部共同匹配同时正确 |
| TP | 101 | 输出且真实正确的匹配边 |
| FP | 30 | 输出但真实错误的匹配边 |
| FN | 39 | 应该输出但没有输出的真实匹配边 |
| 精确率 | 101/(101+30) = 77.10% | 输出的 131 条边中有多少条是正确的 |
| 召回率 | 101/(101+39) = 72.14% | 140 条真实共同边中找回了多少条 |
| F1 | 74.54% | 精确率与召回率的调和平均 |
| 单场耗时中位数 | 4.21 s | 20 场 verified commit wall time 的中位数 |
| 单场最大耗时 | 6.74 s | 当前 test 中最慢一场的提交耗时 |
| F0 阈值 | 5 | 图像前端峰值筛选配置，不是目标数或帧数 |
| 前 32 | 32 | 排序后只对前 32 个映射候选做完整精化 |
| 60 秒 | 60 s | 单场严格墙钟上限 |
| 2 GiB | 2 GiB | 单场地址空间限制，不是实际峰值内存统计 |
| K=2 | 2 | 当前 v4.1 使用的配对曝光窗口数 |

39 条 FN 的环节归因为前端漏检 4 条、准入损失 5 条、准入后的关联遗漏 30 条。这里的 4、5、30 是匹配边数，不能当作 4、5、30 个场景。

## 5. 数据集简介

项目的 v2 数据集是程序合成的几何观测数据，不是真实在轨观测。总量为 17,200 个场景，覆盖多种核心和挑战条件，包括噪声、曝光偏移、部分重叠、零重叠、退化布局、前端漏检与虚警、连续运动等。

v3 是隔离层。同一场景被拆成求解器可见的 `solver_input` 和评分侧可见的 `secret_truth`。求解器输入只包含历元、相机、匿名轨迹编号、视线、噪声和时间戳，不包含真实目标编号或标签。两侧轨迹编号独立随机置换，避免同号配对捷径。

v4.1 则增加了图像前端和成轨环节。正式封存批有 60 个基础族，每族两台相机各 61 帧，共 7,320 帧。select、check、test 各使用 20 个基础族，当前 test 使用其中 20 个。

## 6. 公开论文参照

公开工作中的精确率、召回率常与本项目具有相似的名字，但任务条件不同。

- Jiang 等 2026 年 CJA 工作使用三颗 LEO 观测器、30 个 GEO 目标、24 小时和 180 条短弧，并使用观测器轨道状态、姿态和轨道动力学。论文报告联合方法精确率、召回率和 F1 均为 100%，BVP-CAR 的精确率、召回率和 F1 为 48.77%、100% 和 65.56%。
- Shen 等 2026 年 ASR 工作采用双星、5 帧、12 秒和 1,000 个密集目标，并按交会角分组。30° 固定视线距离组的最终精确率/召回率为 99.80%/99.80%，120° 组为 77.94%/94.10%。
- Chen 等 2025 年 ASR 工作采用轨道状态和不确定性传播。一般仿真报告 TP rate 99.45%、FP rate 0.09%，星座近邻场景则出现 307 个 TP 和 451 个 FP，精确率为 40.5%。

这些数字适合作为任务难度和输入先验的背景，不能直接作为本项目的同口径排行榜。本项目当前更接近“无星场、无外部相对位姿先验、匿名完整轨迹双射、场景级全对”的困难设置。

## 7. 组会建议主线

先展示概念图，说明候选和整景全对的区别。随后展示总体图，突出 19/20 候选与 7/20 全对之间的落差。最后展示错误归因图，说明 39 条漏配边中 30 条来自准入后的关联阶段。这样可以把项目当前状态讲成“工程链路已经闭合，性能问题已经定位到关联阶段”，避免把候选率误报为准确率。

''', encoding='utf-8')


if __name__ == '__main__':
    scene_metric_figure()
    results_figure()
    edge_flow_figure()
    paper_context_figure()
    make_deck()
    write_notes()
    print(PPTX_PATH)
    print(MD_PATH)
    for p in sorted(OUT.glob('*20261123*')):
        print(p)
