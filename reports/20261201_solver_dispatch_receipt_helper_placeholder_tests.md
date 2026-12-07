# Solver dispatch receipt helper：占位测试与阶段复核

**日期：2026-12-01（Asia/Shanghai）｜结论：占位单测通过；尚未接入 worker，也没有运行 solver。**

## 本步范围

新增独立的参数规范化/摘要 helper，以及只使用内存占位值的单元测试。没有修改旧 smoke worker、runner、任务配置、冻结源锁或既有输出；没有打开项目数据、真值或评分工件，也没有启动 solver、worker、预测或生成阶段。

helper 记录直接调用的位置参数、关键字参数、命名上游上下文和 deadline。deadline 必须绑定到所描述的实际位置或关键字参数，并与单独登记的 deadline 值一致。NumPy 数组摘要包含 dtype、shape、strides、布局与可写标记、字节数和内容 SHA-256；不把数组值明文写入回执。调用前后可重建回执并比较 `argument_set_sha256`，检测值或相关数组状态变化。

为避免不稳定的 `repr` 被误认为可靠摘要，helper 会拒绝对象数组、结构化/void/metadata 数组、数组子类、非字符串映射键、循环容器、非有限 Python 浮点和未明确支持的对象类型。实际 worker 接入时，camera/其他自定义对象必须使用显式、可审计的 plain mapping 适配；不得以 `str(obj)` 或 `repr(obj)` 回退。

## 测试与复核

占位测试 **15/15 通过**，覆盖：

- 数组 shape、dtype、端序、strides、内容及可写标记；
- NumPy 标量 dtype/比特摘要与不同值；
- mapping 键排序稳定性，以及列表/元组和序列顺序差异；
- keyword/positional deadline 绑定及不匹配、bool/字符串/复数 deadline 拒绝；
- 调用前后不变状态通过，数组内容或可写标记变化被识别；
- 对象数组、NaN、非字符串键、set 和循环结构拒绝。

复现命令：

```bash
PYTHONDONTWRITEBYTECODE=1 \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
PYTHONPATH="$PWD/scripts:$PWD/dualstar_assoc" \
/home/ps/anaconda3/envs/shuangxing/bin/python -B -m pytest \
  -p no:cacheprovider -q dualstar_assoc/tests/test_solver_dispatch_receipt_20261201.py
```

本步结束后重新运行既有只读审计：原 V4 源码/配置绑定仍为 `PASS_SOURCE_SNAPSHOT_CONFIG_AND_RECEIPT_BINDINGS`（177 源码锁、73 快照锁、2 配置）；旧四臂 smoke 仍为 `PASS_ENGINEERING_ONLY_NO_PERFORMANCE_CLAIM`，旧预测/评分锁哈希保持不变。运行时参数审计仍如实报告 `RUNTIME_ARGUMENT_RECEIPT_MISSING`，因为新 helper 尚未集成。这些旧锁通过不等于新 helper 已登记。

## 工件

- Helper：[scripts/solver_dispatch_receipt_20261201.py](../scripts/solver_dispatch_receipt_20261201.py)  
  SHA-256：`e6932014deb77660c4e683900cd32b75307954c971735f0ea0bc9c73147ecc83`
- 测试：[dualstar_assoc/tests/test_solver_dispatch_receipt_20261201.py](../dualstar_assoc/tests/test_solver_dispatch_receipt_20261201.py)  
  SHA-256：`e017a633b155e7d3d268d766756ee5897d08ee72cc1707a9685f9538df9bf7b2`

## 停走判断与下一步

单测通过，helper 的确定性和拒绝边界没有发现阻止后续工程集成的问题。但它**仍未证明真实调用点传入的值**，且旧 smoke 仍记录有 threadpoolctl callback 告警；独立线程池探针不替代实际 worker 运行环境验证。

下一步应创建全新、版本化的 worker/runner（不覆写旧锁定文件），将 helper 紧贴 solver dispatch 集成：按真实 solver 签名逐项描述位置参数、关键字参数、deadline 和未显式传入的 tracking/camera/config 上下文；并在同一 worker 运行环境验证线程池限制。新代码和配置须先登记哈希并通过占位/只读预检，之后才考虑任何公开 smoke。此报告本身不授权评分、准确率/召回率比较或算法性能声明。
