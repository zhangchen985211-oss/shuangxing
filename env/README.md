# shuangxing 环境

环境名称：`shuangxing`；位置：`/home/ps/anaconda3/envs/shuangxing`。

进入环境：

```bash
source /home/ps/anaconda3/etc/profile.d/conda.sh
conda activate shuangxing
cd /home/DATA/Downloads/UsrSourceCode/ZhangPan/shuangxing
```

本次安装采用 Python 3.12、方案需要的数值/图像/评测依赖，以及
PyTorch 2.6.0 / torchvision 0.21.0 的 CUDA 12.4 轮子。
CUDA 运行库随轮子安装，使用主机现有 NVIDIA 驱动。

- `requirements.in`：首次安装的 CPU 依赖列表。
- `requirements-gpu.in`：PyTorch 官方 CUDA 12.4 索引与版本。
- `install_commands.sh`：首次安装命令记录；已有同名环境时不要重新运行创建命令。
- `pip-freeze.txt`：全部 Python 包的精确版本。
- `shuangxing.yml`：Conda 环境与 pip 依赖快照。
- `conda-explicit.txt`：当前 Linux 平台 Conda 包的精确清单。
- `validation.json`：实际运行环境检查的结果。
- `smoke_test.py`：不读取项目数据的导入、数值、图像和 CUDA 检查。
- `install_cpu.log`、`install_gpu.log`：安装日志。

重新运行验证：

```bash
python -m pip check
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  MPLBACKEND=Agg python env/smoke_test.py
```

同平台重建时可使用冻结的 Conda 清单与 pip 版本：

```bash
conda create -n shuangxing_repro --file env/conda-explicit.txt
conda activate shuangxing_repro
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu124 \
  -r env/pip-freeze.txt
```

安装依据：[PyTorch 官方版本安装表](https://pytorch.org/get-started/previous-versions/)；
驱动核对依据：[NVIDIA CUDA 12.4 发布说明](https://docs.nvidia.com/cuda/archive/12.4.0/cuda-toolkit-release-notes/index.html)。
技术方案中的 `dualstar312` 是旧示例名称，在本项目实际执行时使用 `shuangxing`。
