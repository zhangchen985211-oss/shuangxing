# V4 C/UA 四臂运行时参数回执 smoke v2：结果与独立复核

**日期：2026-12-01（Asia/Shanghai）｜结论：8/8 工程任务通过；运行时 dispatch 参数和线程池回执均通过只读复核。无性能结论。**

## 1. 执行边界

本轮在既有两个公开开发 smoke 家族 `S8878`、`S6762` 上，运行 C/UA 前端 × C/UA solver 的四种组合。worker 只挂载每个场景的 `A.npz`、`B.npz` 和 `camera.json`，未挂载 `evaluation_only`、私有真值或旧数据目录；任务配置固定为 `candidate_only`。未评分、未读标签、未修改旧 V4 预测/评分锁。

此批是工程可追溯性 smoke，不是性能样本。两个场景均为已使用过的开发输入，不得把本次候选输出计入准确率/召回率或作为新独立验证。

## 2. 迭代失败及处理（全部保留）

- 首个版本 `20261201_v4_c_ua_factorial_dispatch_receipt_smoke_v1` 在 `FC_SC/S8878` 的 worker 参数个数断言处退出，原因是 host runner 把 executor 已经附加的 `scene ID/deadline/arm` 再附加了一次。失败发生在 worker 主流程入口，未进入数据读取、solver 或预测。
- 该失败批次的登记、终态和 stderr 均原样保留；没有清理或覆盖。终态 SHA-256：`2db8efa6ced69b940defa00040938ee9b70829ec35f3985b564b6404b0073f98`；stderr SHA-256：`8c3266f3d164ac271c876b0a51daca9573c945002bf9aba0939b7bb9799f8a5c`。
- 修复后创建独立 v2 批次。执行前测试确认传给 worker 的参数恰为 `scene ID, deadline, arm`，且仅有一个 `--fsize` 限制；再登记 45 项 worker app 源码快照和 3 项占位测试哈希。v2 注册 SHA-256：`c563d52e718be510b2e8ee025570f2c1ae40bdba15e7a3e4190c13c4e46127dd`。

## 3. 工程 smoke 结果

- **8/8** worker 任务以退出码 0 完成，逐场 payload 与终态哈希相符；worker stdout/stderr 均为空。
- 6 个任务获准入并调用 solver；`S6762` 的 UA 前端两臂均因原准入条件拒绝，正确地没有 solver 回执或预测。
- 每个 worker 都在导入项目依赖、设置 OpenCV 单线程后，独立枚举映射中的 CPU 数值库，并与 `threadpoolctl` 列表交叉核对。三个已加载 OpenBLAS 库均由直接 getter 与 scanner 同时报为 1；OpenCV 线程数为 1；8 个任务都得到 `PASS_RUNTIME_THREADPOOL_CROSSCHECK`，无旧版 callback 告警。
- 运行时 dispatch 回执在 C solver 调用处绑定 `batch, method, subsets, deadline`；UA solver 调用处绑定 `batch, tracking, camera, deadline`。两臂还记录 tracking、camera、solver 配置摘要。调用前后回执相同，且 receipt 内部摘要可复算。
- 最大 worker wall 为 **38.62 s**（60 s 限制内），峰值 RSS 最大 **172,100 KiB**（进程地址空间限制 2 GiB）。参数回执本身在本 smoke 中耗时约 **9.6–22.3 ms/次**，但这不是算法性能或端到端精度指标。

## 4. 配对输入复核与覆盖限制

独立只读审计重新读取登记、worker payload、日志、已锁定公开输入摘要和旧 V4 锁摘要；没有调用 solver/worker。

- 对 `S8878`，C 前端内两 solver 臂、UA 前端内两 solver 臂的运行时 `batch/tracking/camera` 摘要分别完全相同，且均准入。此家族仍未表现出前端造成不同 tracking 帧摘要的情况。
- 对 `S6762`，C 前端两 solver 臂的运行时输入相同且均准入；UA 前端产生不同 tracking/准入状态，但两臂均被拒，所以该家族**没有可观测的 UA 前端 solver 对照**。
- 因而，本 smoke 证明了 solver 调用参数回执机制可工作，并补齐了同前端 solver 配对的运行时绑定证据；它没有补齐“前端改变输入且通过准入后，对两类 solver 做配对”的覆盖，也没有证明任何算法准确率/召回率升降。

## 5. 复核工件

- 新批运行目录：[v2 smoke](../runs/20261201_v4_c_ua_factorial_dispatch_receipt_smoke_v2/)
- 注册：[smoke_registration.json](../runs/20261201_v4_c_ua_factorial_dispatch_receipt_smoke_v2/smoke_registration.json)，SHA-256：`c563d52e718be510b2e8ee025570f2c1ae40bdba15e7a3e4190c13c4e46127dd`
- 结果：[smoke_result.json](../runs/20261201_v4_c_ua_factorial_dispatch_receipt_smoke_v2/smoke_result.json)，SHA-256：`b8db70e431b2477978b0cc69d2ea05124206553a7df933e5e75a9b87c3725b2f`
- 独立审计：[审计回执](20261201_v4_c_ua_factorial_dispatch_receipt_smoke_audit_v1.json)，SHA-256：`96c41fa0d24d623bed5d0262b527e007b3432ef0ee20ea030e8af3e5721a0911`
- 审计入口：[只读审计脚本](../scripts/audit_v4_c_ua_factorial_dispatch_receipt_smoke_20261201.py)，SHA-256：`b7046f08b3caf111ca420f25a0f1e0239d0414f5177a66ffd8a5ea68b942c654`
- v2 host runner：`scripts/run_v4_c_ua_factorial_dispatch_receipt_v2_20261201.py`
- v2 worker：`scripts/v4_c_ua_factorial_dispatch_receipt_worker_20261201.py`
- 参数摘要 helper：`scripts/solver_dispatch_receipt_20261201.py`
- 线程池回执 helper：`scripts/threadpool_runtime_receipt_20261201.py`

独立审计复现（不启动 worker）：

```bash
PYTHONDONTWRITEBYTECODE=1 \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
PYTHONPATH="$PWD/scripts:$PWD/dualstar_assoc" \
/home/ps/anaconda3/envs/shuangxing/bin/python -B \
  scripts/audit_v4_c_ua_factorial_dispatch_receipt_smoke_20261201.py
```

占位和 runner 合同专项测试 **29/29 通过**。另复跑旧只读源/配置锁审计，177 源码锁、73 生成快照锁、2 任务配置仍与登记相符；旧四臂 smoke 只读审计仍为 `PASS_ENGINEERING_ONLY_NO_PERFORMANCE_CLAIM`，旧预测/评分锁哈希未变。

## 6. 停走判断与下一步

**本轮目标已完成，当前应停在工程验证，不应把 smoke 扩写成性能实验结论。** 下一步若继续，应先单独预登记一个“不读真值、不评分”的公开覆盖探针，目标只是在既有开发公开输入中判定能否找到 `UA frontend` 实际改变 tracking、且准入通过的场景；选择规则只能用公开输入和算法/准入回执，不能用标签或结果好坏。若找不到，则记录 coverage limitation，回到已登记的 32 家族四臂实验预登记设计审查；若找到，先只做工程 smoke 并独立核验，之后才另行审查是否需要新的性能实验登记。

此探针不会授权 accuracy/recall 评估。所有 solver 回执都是输入与调用审计摘要，不对结果优劣作判断。

### 后运行测试口径勘误

v2 命令构造单测中的一条附加断言检查“运行目录尚不存在”，因此它属于**登记/执行前**的生命周期测试。它在正式登记和 smoke 前作为专项测试通过；smoke 完成后复跑整组时，这一条因运行目录已按登记创建而失败，另 **32 项通过**。这是阶段条件过时，不是 smoke worker 的失败；测试源码哈希仍保持登记值，未为通过测试而改写证据。之后应把这类断言改为比较命令构造前后的目录元数据，从而支持 smoke 后复跑。
