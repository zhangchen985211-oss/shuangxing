"""Validate and document the visualization supplement without changing frozen inputs."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import html
import json
import platform
import sys
import zipfile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def equal(actual, expected, label, tolerance=5.1e-8):
    a, b = np.asarray(actual), np.asarray(expected)
    if a.shape != b.shape or not np.allclose(a, b, rtol=0, atol=tolerance, equal_nan=True):
        raise AssertionError(label)


def validate(manifest):
    capture = read(ROOT / 'visualizations/threejs/capture_log.json')
    browser = read(ROOT / 'reports/threejs_browser_validation.json')
    assert capture['sequence_count'] == 400 and not capture['browser_exceptions']
    assert capture['renderer_sha256'] == sha(ROOT / 'visualizations/threejs/renderer.js')
    assert capture['vendor_sha256'] == sha(ROOT / 'visualizations/threejs/vendor/three.min.js')
    assert browser['passed'] and len(browser['records']) == 10
    logs = {r['sequence_id']: r for r in capture['records']}
    members = [r['sequence_id'] for g in manifest['groups'].values() for r in g['members']]
    assert len(members) == len(set(members)) == len(logs) == 400
    for group in manifest['groups'].values():
        assert len(group['members']) == 50
    base = {e['sequence_id']: e for e in read(ROOT / 'configs/manifest.json')['sequences']}
    sample_ids = sorted({g['representative'] for g in manifest['groups'].values()} | set(manifest['supplementary'].values()))
    checks = []
    raw_frames_checked = 0
    for number, item in enumerate(manifest['sequences'], 1):
        sid = item['id']
        folder = ROOT / 'data' / sid
        scene = read(folder / 'visualization/scene.json')
        complete = read(folder / 'complete.json')
        entry = base[sid]
        assert scene['profile'] == entry['profile'] == item['profile']
        assert scene['family'] == entry['family_id'] and scene['split'] == entry['split']
        assert scene['N'] == entry['metrics']['target_count']
        shot = folder / 'visualization/scene.png'
        assert sha(shot) == logs[sid]['sha256']
        assert logs[sid]['render']['triangles'] > 0 and logs[sid]['render']['threeRevision'] == '160'
        with Image.open(shot) as im:
            im.load()
            assert im.size == (1600, 1000)
            # Detect blank main geometry panels, independent of page text.
            patch = np.asarray(im.convert('RGB'))[230:690, 120:980]
            assert np.max(patch.std(axis=(0, 1))) > 2
        for cam in ['A', 'B']:
            truth_path = folder / 'evaluation_only' / f'{cam}_truth.npz'
            truth_hash = sha(truth_path)
            assert truth_hash == scene['sourceTruthSha'][cam] == complete['files'][f'evaluation_only/{cam}_truth.npz']['sha256']
            snap = scene['camera'][cam]
            i = snap['frame']
            assert logs[sid]['render'][f'currentFrame{cam}'] == i
            with np.load(truth_path, allow_pickle=False) as truth:
                equal(snap['time'], truth['time_s'][i], sid + ' time')
                mapping = {'positionKm': ('observer_position_m', 1000), 'rotation': ('R_eci_to_camera', 1),
                           'targetsKm': ('target_position_m', 1000), 'uv': ('uv_px', 1),
                           'visible': ('visible_geometry', 1), 'clear': ('earth_clear', 1),
                           'sunlit': ('sunlit', 1), 'fov': ('center_in_fov', 1),
                           'rangesKm': ('range_m', 1000), 'signal': ('expected_e_on_sensor', 1)}
                for key, (truth_key, divisor) in mapping.items():
                    equal(snap[key], truth[truth_key][i] / divisor, f'{sid} {cam} {key}')
                equal(snap['times'], truth['time_s'], sid + ' times')
                equal(snap['counts'], truth['visible_geometry'].sum(axis=1), sid + ' counts')
            frame_path = folder / 'visualization' / f'frame_{cam}.png'
            with Image.open(frame_path) as im:
                im.load()
                assert im.size == (512, 512) and im.mode == 'L'
                frame = np.array(im)
            if sid in sample_ids:
                raw_path = folder / 'algorithm_input' / f'{cam}.npz'
                assert sha(raw_path) == complete['files'][f'algorithm_input/{cam}.npz']['sha256']
                with np.load(raw_path, allow_pickle=False) as raw:
                    expected = np.clip((raw['images'][i].astype(float) - 100) * .5, 0, 255).astype(np.uint8)
                assert np.array_equal(frame, expected), f'Raw display transform {sid}/{cam}'
                raw_frames_checked += 1
        checks.append({'sequence_id': sid, 'passed': True, 'sha256': logs[sid]['sha256'],
                       'raw_display_sampled': sid in sample_ids})
        if number % 50 == 0:
            print('validated', number, '/400', flush=True)
    for name, group in manifest['groups'].items():
        assert sha(ROOT / 'groups' / name / 'overview.png') == logs[group['representative']]['sha256']
        rows = read(ROOT / 'groups' / name / 'sequences.json')
        assert rows == group['members']
        assert all(base[r['sequence_id']]['profile'] == name for r in rows)
    for name, sid in manifest['supplementary'].items():
        group = 'physical_interruption' if name == 'earth_shadow' else 'sensor_stress'
        assert sha(ROOT / 'groups' / group / f'{name}.png') == logs[sid]['sha256']
    report = {'generated_utc': datetime.now(timezone.utc).isoformat(), 'passed': True,
              'sequence_screenshots': 400, 'group_overviews': 8, 'supplementary_copies': 6,
              'dimensions': [1600, 1000], 'all_truth_files_hash_checked': 800,
              'all_snapshots_compared_to_truth': 800, 'snapshot_absolute_tolerance': 5.1e-8,
              'raw_display_check': {'scope': 'deterministic representative and supplementary samples, not all raw cubes',
                                    'sequence_ids': sample_ids, 'frame_count': raw_frames_checked},
              'browser_entry_points_checked': 10, 'browser_exceptions': [],
              'python': sys.version, 'numpy': np.__version__, 'platform': platform.platform(),
              'checks': checks}
    save(ROOT / 'reports/threejs_visualization_validation.json', report)
    return report


def documentation(manifest, report):
    rows = []
    cards = []
    sheet = Image.new('RGB', (1600, 2000), '#0c1726')
    for i, (name, group) in enumerate(manifest['groups'].items()):
        title = group['name']
        rows.append(f'|{i+1}|{title}|50|{group["representative"]}|[截图]({name}/overview.png)|[交互查看]({name}/viewer.html)|[序列索引]({name}/README.md)|')
        cards.append(f'<article><a href="{name}/viewer.html"><img src="{name}/overview.png" alt="{html.escape(title)}"></a><h2>{i+1:02d} {html.escape(title)}</h2><p>50 对序列 · 代表序列 {group["representative"]}</p><p><a href="{name}/viewer.html">交互查看本组</a> · <a href="{name}/overview.png">原尺寸截图</a> · <a href="{name}/README.md">数据索引</a></p></article>')
        with Image.open(ROOT / 'groups' / name / 'overview.png') as im:
            sheet.paste(im.convert('RGB').resize((800, 500), Image.Resampling.LANCZOS), ((i % 2) * 800, (i // 2) * 500))
    sheet.save(ROOT / 'groups/overview_all.png')
    (ROOT / 'groups/README.md').write_text('# 双星研究数据集 v4：三维示意图索引\n\n8 类场景，每类 50 对序列，共 400 对。每组总览选用一条代表序列；每条序列都有自己的截图。\n\n[图形化入口](index.html) · [8 类总览大图](overview_all.png) · [全部序列交互查看](../visualizations/threejs/index.html) · [图示说明](../visualizations/README.md)\n\n|编号|场景|序列数|代表序列|截图|Three.js|数据|\n|---|---|---|---|---|---|---|\n' + '\n'.join(rows) + '\n\n图中位姿、身份、视线来自评测真值，仅供研究者理解场景。算法输入仍是两台单目相机的图像、标定和时间戳。\n', encoding='utf-8')
    (ROOT / 'groups/index.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>双星研究数据集 v4 · 分组图示</title><style>body{margin:0;padding:32px;background:#0c1726;color:#ddecff;font-family:"Microsoft YaHei",sans-serif}main{max-width:1500px;margin:auto}h1{font-size:30px}p{line-height:1.8;color:#aac7e4}a{color:#6ddaff}section{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:24px}article{border:1px solid #30485e;border-radius:12px;padding:16px;background:#142438}img{width:100%;border-radius:6px}h2{font-size:20px}footer{padding:28px 0}@media(max-width:850px){section{grid-template-columns:1fr}}</style><main><h1>双星研究数据集 v4 · 分组图示</h1><p>8 类场景，400 对序列。点击图片可打开 Three.js 场景、旋转视角并切换本组序列。<br>每张图基于对应序列的评测真值。相机位姿、目标身份和视线不是算法已知信息。</p><section>''' + ''.join(cards) + '</section><footer><a href="../visualizations/README.md">图示说明与复现方法</a> · <a href="../visualizations/threejs/index.html">查看全部 400 对序列</a> · <a href="overview_all.png">8 类总览图</a></footer></main></html>', encoding='utf-8')
    note = f'''# Three.js 三维图示补充说明

本补充包含 400 张序列独立截图、8 张分组代表截图、6 张子情形补充截图，以及可离线打开的交互页面。分组和子情形截图是对应序列截图的副本。原始图像、评测真值、训练划分及基础交付清单保持原状。

## 打开与文件对应

先打开 [分组总览](../groups/index.html)。每个分组目录 `groups/<profile>/` 内有 `overview.png`、`viewer.html`、`sequences.json` 和序列索引 `README.md`。

每条数据的 `data/Sxxxx/visualization/` 内保存：

- `scene.png`：1600 × 1000 的实际 Three.js WebGL 渲染截图。
- `viewer.html`：该条数据的交互三维视图，可拖动旋转、滚轮缩放。
- `scene.json`：截图使用的真实几何快照、相机投影、时间线、源真值 SHA-256。
- `frame_A.png`、`frame_B.png`：截图对应的原始帧显示副本，512 × 512、8 位灰度、不带编号。

保留数据集相对目录结构即可离线打开，无须安装 Node 或启动服务器。Three.js 和许可证保存在 `visualizations/threejs/vendor/`。单独拷走某一个 viewer.html 不包含其依赖，请同时保留共享脚本和该序列的图像副本。页面按 1600 × 1000 设计，小屏幕可缩小浏览器显示比例。

## 图示含义及边界

蓝色为 A、橙色为 B、浅绿色为目标。主图使用真值位置，单位 km，几何位置和线段按比例。卫星图标、目标点和标签为便于阅读而放大，不表示实际航天器尺寸、姿态或外形。视场线框由理想相机投影和姿态真值生成，其远端截面只用于显示视场方向，并非探测距离上限。

普通场景主图采用 A 的局部相机坐标，显示轴为 x 向右、y 向上、z 向后；由相机坐标作 `[x,-y,-z]` 的右手变换。地球遮挡及地影场景使用地心惯性坐标。主图只画选中时刻的观测几何，完整二体轨道画在左下小窗，避免轨道平移掩盖局部目标分布。

太阳箭头仅表示方向；地球球体的透明度用于观察遮挡关系，不是物理透射率。红色虚线表示地球遮挡视线。地影场景与几何遮挡不同：目标仍可能位于视场内且视线未被遮挡，但本模拟将未受阳光照射时的反射光信号设为零。原真值字段 `visible_geometry` 实际定义为 `center_in_fov & earth_clear & sunlit`，因此图上的参数卡、身份统计和时间线均标为可见且受照，不是纯几何可见，也不是检测器实际检出数量。

同步场景在图中标出所选时刻的实际 A–B 距离；参数卡另列初始基线。错时场景分别画 A、B 实际观测时刻的位置与目标群，不把两个时刻之间的位置差标成同一时刻的基线。时间线两行各自覆盖本机观测时间窗。

三维主图可以显示当前不可见目标的真值位置；右侧相机图像由真实模拟原始帧生成，只有满足上述可见且受照条件的目标才叠加身份标记。满足条件仍不保证可检测，蓝色真值圈也不是算法检测结果。未成像、未照明、低光子情况下的黑图保留原状，不补画光点。

原始图像为 16 位 DN。显示副本按固定公式 `uint8(clip((DN - 100) * 0.5, 0, 255))` 拉伸；这不是新的光度模型，也不是设备标定。不同序列使用相同变换，饱和、暗弱信息应回到 `algorithm_input/*.npz` 分析。页面在显示副本上叠加真值编号，重叠光点可能共用标记。编号仅在本序列内对应目标数组的顺序，不代表跨轨道族的同一物理卫星。

## 快照选择和补充情形

普通、异步、交叉场景选择各自序列中部帧；部分共同可见场景在 A、B 都非空的候选帧中，选择交并比最接近 0.4 的帧；物理中断场景选择目标经历可见、不可见、恢复期间的一个中间不可见帧。具体帧号和时间记录于各 `scene.json`。这是一张代表快照，完整时间演化仍需阅读序列与真值。

`physical_interruption/earth_shadow.png` 补充地影中断；`sensor_stress/` 内另有低光子、饱和、抖动、缺帧、伪点五类补充图。单张截图不能完整表现缺帧、交叉前后身份或遮挡后的恢复，须结合图中的时间线和原始序列。每组 50 对均可在组内查看器切换，不以代表图替代全部数据。

## 可复现记录与校验

使用本地 Three.js 0.160.0（r160），通过独立 Edge 的 CDP `Page.captureScreenshot` 截图。截图日志记录浏览器版本、渲染器与 vendor 哈希、每张截图 SHA-256、帧号及非空三维绘制信息。几何导出和截图不另加随机位置；沿用原始数据固定的轨道、设备假设和种子。不同浏览器、字体或显卡渲染结果可能导致像素哈希不同，因此复现时先检验场景真值，再比较图像。

本次校验覆盖全部 400 张截图的尺寸、可解码性、哈希、非空主图，全部 800 份 A/B 真值文件的哈希，以及 800 个快照的位置、姿态、投影、可见性、距离、信号和时间线数值。另对 {len(report['raw_display_check']['sequence_ids'])} 对代表序列及子情形的 {report['raw_display_check']['frame_count']} 张原始帧做固定拉伸逐像素对照；这部分是抽样检查。8 个分组页面和 2 个独立序列页面已通过离线浏览器检查，未发生脚本异常、资源加载失败或外网请求。

数值导出对浮点数组保留小数点后 7 位；检查采用相同单位下绝对误差不超过 5.1e-8。km 坐标的输出分辨率为 0.1 mm，不表示轨道模型具备这一物理精度。基础模型仍为二体轨道加理想投影，光度和设备参数属于假设参数实验。

检查文件：`reports/threejs_visualization_validation.json`、`reports/threejs_browser_validation.json`。新增文件的独立清单为 `reports/threejs_visualization_manifest.json`；它不包含自身哈希。基础 `reports/release_inventory.json` 继续描述原冻结数据，本次不重写该清单。

## 重新生成

从数据集根目录执行，依赖 Python、NumPy、Pillow，以及用于截图的 Node.js 22 或以上和支持 WebGL 的 Edge/Chromium：

```powershell
python src/prepare_threejs.py
# 使用独立临时浏览器配置启动 Edge，开放本地 CDP 9237；不复用私人浏览器配置。
# 浏览器已就绪后：
node visualizations/threejs/capture.mjs
node visualizations/threejs/verify_viewers.mjs
python src/finalize_threejs.py
```

截图脚本默认连接 `http://127.0.0.1:9237`，可通过 `VIS_CDP` 环境变量指定其他地址。`capture.mjs --sample` 只生成 8 张代表图；修改 CSS 后应先执行 `python src/prepare_threejs.py --html-only`，再截图。独立 Edge 的启动示例见 `threejs/start_capture_browser.ps1`。截图和导出会更新本补充目录内的同名文件，原始 NPZ 和真值文件只读。

这些图可用于场景说明、数据集浏览与论文配图草稿；它们不构成算法性能或真实设备精度的验证。
'''
    (ROOT / 'visualizations/README.md').write_text(note, encoding='utf-8')


def inventory_and_package():
    paths = []
    for directory in [ROOT / 'groups', ROOT / 'visualizations']:
        paths.extend(p for p in directory.rglob('*') if p.is_file())
    paths.extend(ROOT.glob('data/*/visualization/*'))
    paths.extend(ROOT / 'src' / name for name in ['prepare_threejs.py', 'finalize_threejs.py'])
    paths.extend(ROOT / 'reports' / name for name in ['threejs_visualization_validation.json', 'threejs_browser_validation.json'])
    paths = sorted(set(p for p in paths if p.is_file()))
    manifest_path = ROOT / 'reports/threejs_visualization_manifest.json'
    save(manifest_path, {'generated_utc': datetime.now(timezone.utc).isoformat(),
                        'scope': 'additive visualization supplement; frozen base release remains unchanged',
                        'files': {p.relative_to(ROOT).as_posix(): {'bytes': p.stat().st_size, 'sha256': sha(p)} for p in paths}})
    archive = ROOT.parent / (ROOT.name + '_Threejs示意图补充包.zip')
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for p in paths + [manifest_path]:
            z.write(p, (Path(ROOT.name) / p.relative_to(ROOT)).as_posix())
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
    save(ROOT.parent / (ROOT.name + '_Threejs示意图补充包_校验.json'),
         {'file': archive.name, 'bytes': archive.stat().st_size, 'sha256': sha(archive),
          'zip_crc_checked': True, 'file_count': len(paths) + 1,
          'manifest_sha256': sha(manifest_path)})
    print('Supplement files:', len(paths), 'archive MB:', round(archive.stat().st_size / 1e6, 1), flush=True)


if __name__ == '__main__':
    manifest = read(ROOT / 'visualizations/threejs/capture_manifest.json')
    report = validate(manifest)
    documentation(manifest, report)
    inventory_and_package()
    print('All visualization checks passed.', flush=True)
