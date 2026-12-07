from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
from matplotlib import font_manager

ROOT = Path('/home/DATA/Downloads/UsrSourceCode/ZhangPan/shuangxing')
RUN = ROOT / 'data/v4_1_full_dev/20261120_v4_1_full_dev_v1'
OUT = ROOT / 'reports/figures'
OUT.mkdir(parents=True, exist_ok=True)

FONT_PATH = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
font_manager.fontManager.addfont(FONT_PATH)
FONT = font_manager.FontProperties(fname=FONT_PATH).get_name()
plt.rcParams.update({
    'font.family': FONT,
    'axes.unicode_minus': False,
    'figure.dpi': 160,
    'savefig.dpi': 220,
})

DARK = '#1f2933'
MID = '#52606d'
BLUE = '#2b6cb0'
GREEN = '#2f855a'
RED = '#c53030'
ORANGE = '#dd6b20'
GRAY = '#8b98a5'
PURPLE = '#805ad5'
TEAL = '#0f766e'
TRACK_COLORS = [BLUE, ORANGE, RED, GREEN, PURPLE, TEAL]


def load_case():
    result = json.loads((RUN / 'cold/S7877/payload/result.json').read_text())
    imgs = {side: np.load(RUN / f'public/S7877/algorithm_input/{side}.npz')['images'] for side in 'AB'}
    frames = {(item['camera'], int(item['frame'])): item for item in result['tracking']['frames']}
    track_records = result['tracking']['variants'][0]['tracking']
    peak_to_track = {side: {} for side in 'AB'}
    for side in 'AB':
        for track in track_records[side]['tracks']:
            tid = int(track['track_id'])
            for frame, peak in track['observations']:
                peak_to_track[side][(int(frame), int(peak))] = tid
    prediction = [tuple(x) for x in result['prediction']['predicted_mapping']]
    truth = [(0, 0), (1, 2), (2, 1), (3, 3), (4, 4), (5, 5)]
    return result, imgs, frames, peak_to_track, prediction, truth


def save(fig, stem: str):
    fig.savefig(OUT / f'{stem}.png', bbox_inches='tight', facecolor='white')
    fig.savefig(OUT / f'{stem}.pdf', bbox_inches='tight', facecolor='white')
    plt.close(fig)


def raw_frame_figure():
    result, imgs, frames, peak_to_track, _, _ = load_case()
    frame_ids = [22, 38]
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), constrained_layout=True)
    fig.suptitle('真实输入图像与前端输出：开发样例 S7877', fontsize=21, fontweight='bold', color=DARK)
    for row, frame in enumerate(frame_ids):
        for col, side in enumerate('AB'):
            ax = axes[row, col]
            image = imgs[side][frame].astype(float)
            image = np.log1p(image)
            vmin, vmax = np.percentile(image, [1, 99.9])
            ax.imshow(image, cmap='gray', vmin=vmin, vmax=vmax, origin='upper')
            rec = frames[(side, frame)]
            count = 0
            for peak_idx, peak in enumerate(rec['peaks']):
                if peak.get('status') != 'ok':
                    continue
                loc = peak['location']
                u, v = float(loc['u']), float(loc['v'])
                tid = peak_to_track[side].get((frame, peak_idx), peak_idx)
                color = TRACK_COLORS[tid % len(TRACK_COLORS)]
                ax.scatter([u], [v], s=85, facecolors='none', edgecolors=color, linewidths=2.0)
                ax.text(u + 5, v - 5, f'{side}{tid}', color='white', fontsize=10,
                        fontweight='bold', bbox=dict(facecolor=color, alpha=0.85, pad=1.5, edgecolor='none'))
                count += 1
            time_s = float(result['tracking']['frames'][0]['frame']) if False else frame * 2.0
            ax.set_title(f'相机 {side} · t = {time_s:.0f} s · 检测 {count} 个峰', loc='left', fontweight='bold')
            ax.set_xlim(0, 512)
            ax.set_ylim(512, 0)
            ax.set_xlabel('u / pixel')
            ax.set_ylabel('v / pixel')
            ax.grid(color='white', alpha=0.12, linewidth=0.7)
    fig.text(0.5, 0.015,
             '颜色和标签是匿名局部轨迹 ID；图像采用 log 强度显示。44 s、76 s 是算法在 32 s 窗口中使用的两次配对曝光。',
             ha='center', fontsize=11, color=MID)
    save(fig, 'v4_1_sample_raw_frames_and_detections_20261123')


def track_plane_figure():
    result, imgs, frames, peak_to_track, prediction, truth = load_case()
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.8), constrained_layout=True)
    fig.suptitle('同一开发场景中的连续 17 帧成轨结果：前端稳定，但跨相机关联仍可能错配',
                 fontsize=19, fontweight='bold', color=DARK)
    for ax, side in zip(axes, 'AB'):
        for tid in range(6):
            points = []
            for frame in range(22, 39):
                rec = frames[(side, frame)]
                for peak_idx, peak in enumerate(rec['peaks']):
                    if peak_to_track[side].get((frame, peak_idx)) == tid and peak.get('status') == 'ok':
                        loc = peak['location']
                        points.append((float(loc['u']), float(loc['v'])))
                        break
            if points:
                xy = np.asarray(points)
                color = TRACK_COLORS[tid]
                ax.plot(xy[:, 0], xy[:, 1], '-o', color=color, linewidth=2.0, markersize=3.8, alpha=0.9)
                ax.text(xy[-1, 0] + 4, xy[-1, 1], f'{side}{tid}', color=color, fontsize=11, fontweight='bold')
        ax.set_xlim(180, 350)
        ax.set_ylim(310, 170)
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlabel('u / pixel')
        ax.set_ylabel('v / pixel')
        ax.set_title(f'相机 {side}：6 条轨迹均连续覆盖 44–76 s', loc='left', fontweight='bold')
        ax.grid(alpha=0.25)
    fig.text(0.5, 0.015,
             '这个样例中 A、B 两侧都形成了 6 条稳定轨迹，问题不在“有没有成轨”，而在匿名轨迹之间的跨相机一一对应。',
             ha='center', fontsize=11, color=MID)
    save(fig, 'v4_1_sample_track_stability_20261123')


def association_graph_figure():
    _, _, _, _, prediction, truth = load_case()
    fig, ax = plt.subplots(figsize=(13, 7.3))
    ax.set_xlim(-2.2, 12.2)
    ax.set_ylim(-1.5, 7.4)
    ax.axis('off')
    ax.text(0, 6.85, '开发样例 S7877：输出候选与整景全对的差别', fontsize=21, fontweight='bold', color=DARK)
    ax.text(0, 6.42, '灰色虚线是真值对应，彩色实线是求解器输出。该场景前端/成轨稳定，但只有 3/6 条跨相机关联边正确。',
            fontsize=11.5, color=MID)
    y = {i: 5.25 - i * 0.82 for i in range(6)}
    for side, x, color in [('A', 0.8, BLUE), ('B', 9.6, GREEN)]:
        ax.add_patch(FancyBboxPatch((x - 0.55, -0.35), 1.1, 5.95,
                                    boxstyle='round,pad=0.03,rounding_size=0.08',
                                    linewidth=1.5, edgecolor=color,
                                    facecolor='#eef5fb' if side == 'A' else '#eef9f0'))
        ax.text(x, 5.92, f'相机 {side}', ha='center', fontsize=16, fontweight='bold', color=color)
        for tid in range(6):
            ax.add_patch(plt.Circle((x, y[tid]), 0.18, facecolor='white', edgecolor=color, linewidth=2))
            ax.text(x, y[tid], f'{side}{tid}', ha='center', va='center', fontsize=10, fontweight='bold', color=DARK)
    # Truth first so it remains visible behind candidate edges.
    for a, b in truth:
        ax.add_patch(FancyArrowPatch((1.05, y[a]), (9.35, y[b]), arrowstyle='-',
                                     linewidth=1.8, linestyle=(0, (5, 4)), color=GRAY, alpha=0.6,
                                     connectionstyle='arc3,rad=0'))
    truth_set = set(truth)
    for a, b in prediction:
        good = (a, b) in truth_set
        ax.add_patch(FancyArrowPatch((1.05, y[a]), (9.35, y[b]), arrowstyle='-|>', mutation_scale=16,
                                     linewidth=3.0, color=GREEN if good else RED, alpha=0.9,
                                     connectionstyle='arc3,rad=0'))
    ax.text(4.7, 5.5, '输出候选映射', ha='center', fontsize=13, fontweight='bold', color=DARK)
    ax.text(4.7, 5.08, '绿色 = 正确边；红色 = 错配边；灰色虚线 = 真值边', ha='center', fontsize=10.5, color=MID)

    # Summary box.
    box = FancyBboxPatch((2.55, -1.15), 7.0, 0.72, boxstyle='round,pad=0.03,rounding_size=0.06',
                         linewidth=1.2, edgecolor=GRAY, facecolor='#f7f9fb')
    ax.add_patch(box)
    ax.text(6.05, -0.78, 'TP = 3   ·   FP = 3   ·   FN = 3   ·   scene_exact = 否',
            ha='center', va='center', fontsize=14, fontweight='bold', color=DARK)
    legend = [Line2D([0], [0], color=GREEN, lw=3, label='正确输出边'),
              Line2D([0], [0], color=RED, lw=3, label='错误输出边'),
              Line2D([0], [0], color=GRAY, lw=2, linestyle=(0, (5, 4)), label='真值对应')]
    ax.legend(handles=legend, loc='lower right', frameon=False, fontsize=11)
    save(fig, 'v4_1_sample_association_graph_20261123')


if __name__ == '__main__':
    raw_frame_figure()
    track_plane_figure()
    association_graph_figure()
    print('generated sample visuals in', OUT)
