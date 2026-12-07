#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source /home/ps/anaconda3/etc/profile.d/conda.sh
conda create -n shuangxing python=3.12 pip -y
conda activate shuangxing
python -m pip install --only-binary=:all: -r "$project_root/env/requirements.in"
python -m pip install --only-binary=:all: --extra-index-url https://pypi.org/simple \
  -r "$project_root/env/requirements-gpu.in"
python -m pip check

# 官方 CUDA 12.4 安装命令来源：
# https://pytorch.org/get-started/previous-versions/
# 上述 requirements.in 是首次安装意图；精确复现使用同目录的冻结版本文件。
