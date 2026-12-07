# 双星光点轨迹关联研究数据集 v4

本目录提供 50 个基础轨道族、400 对 A/B 图像序列及其生成器、完整真值、划分、验证和基线。目标是在没有观测星位置和姿态的条件下，用两台单目相机的图像轨迹做身份关联。

先读 [研究版验收与基线报告](reports/研究版验收与基线报告.md)，其中的数量和成绩由实际文件计算。数据采用**二体轨道与针孔投影一致、光度及器件参数明确假设**的建模范围。它是可复现的研究版，不是已完成外部验证的正式论文数据集。

## 文件入口

|内容|位置|
|---|---|
|数据卡、研究范围、场景与论文缺口|[数据卡与论文记录](docs/数据卡与论文记录.md)|
|真值字段、时间与坐标约定|[真值字段与坐标约定](docs/真值字段与坐标约定.md)|
|动力学、投影、光度及噪声方程|[模型方程与参数来源](docs/模型方程与参数来源.md)|
|算法、计分与三态决策|[基线协议与三态决策](docs/基线协议与三态决策.md)|
|随机种子、场景及实际事件|`configs/manifest.json`|
|训练/验证/测试序列|`configs/splits.json`|
|原始图像及真值|`data/Sxxxx/algorithm_input` 和 `evaluation_only`|
|实际验证结果|`reports/validation.json`、`physics_diagnostics.json`|
|基线逐序列预测与汇总|`baselines/predictions`、`baselines/results.json`|
|生成、算法与报告源码|`src/`|
|设备参数入口|`configs/device_parameters_template.json`|
|运行环境、源文件与发布清单|`reports/environment.json`、`release_inventory.json`|
|建设中的发现和修正|[版本与实验日志](docs/版本与实验日志.md)|

## 读取数据

```python
from pathlib import Path
import json
import numpy as np

root = Path('双星研究数据集_v4')
sequence = 'S0274'
bundle = np.load(root / 'data' / sequence / 'algorithm_input' / 'A.npz',
                 allow_pickle=False)
images = bundle['images']        # uint16 [frame, v, u]
times = bundle['timestamps_s']   # actual exposure midpoints
camera = json.loads((root / 'data' / sequence / 'algorithm_input' /
                     'camera.json').read_text(encoding='utf-8'))
```

NPZ 是无损格式。附带 `src/export_matlab.py` 可将输入和真值分别导出为 MAT，也可用图像导出工具转成逐帧 16 位 PNG。原始图像在普通图片查看器里可能很黑，这是有效信号只占 16 位量程的一小部分造成的。预览采用固定映射 `clip((DN-100)*0.5,0,255)`；预览不用于算法计分。

## 复现命令

以下命令从本目录运行。示例 Python 在本机为 `C:\Python314\python.exe`；其他机器使用安装了 `requirements-lock.txt` 中依赖的 Python。新机器若不能完全复现压缩文件字节，应优先检查逐帧未压缩像素哈希，再检查依赖版本。

```powershell
python -X utf8 src/design.py
python -X utf8 src/generate.py --workers 4
python -X utf8 src/validate.py --workers 4
python -X utf8 src/physics_diagnostics.py
python -X utf8 src/baselines.py --workers 4
python -X utf8 src/build_report.py
```

生成器按序列保存完成标记，可以从中断恢复。它会拒绝将已完成数据与变更过的生成源码混合。若要改模型或参数，复制源码和配置到一个新的实验目录后再生成，保留本版作为固定对照。不要为了覆盖已有结果删除完整性检查。

导出单组图像到新目录：

```powershell
python -X utf8 src/export_images.py --sequence S0274 --output exports/control --gif
python -X utf8 src/export_matlab.py --sequence S0274 --output exports/control_mat
```

GIF 每帧显示 150 ms，用作检查；A/B 同一数组索引可能不是同一时刻，图上标注各自实际时间，不将 GIF 播放速度当作物理速度。

真实设备参数分开实验：

```powershell
python -X utf8 src/device_experiment.py --sequence S0274 `
  --device-json configs/my_verified_device.json --output experiments/my_device
```

必须先补全模板中的型号、各参数数值、单位和来源。本研究版没有真实设备参数实验结果；该入口只保证参数来源和输出目录分离，不自动验证来源真实性。

## 使用边界

对外算法只应读取 algorithm_input。evaluation_only 的身份、轨道、姿态、光度和可见性真值用于训练标注或计分，不能暗中输入声称“不知位姿”的测试算法。

当前没有确定作者名单、公开许可证、DOI 或发布平台。全部数据仍在本地。正式投稿前应补充独立验证、更强基线、按族统计区间和真实设备或实际观测证据；不能仅以样本数量主张新颖性或任务已解决。
