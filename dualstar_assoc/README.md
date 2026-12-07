# 双星视觉关联：从零实现

工程使用 Conda 环境 `shuangxing`，从项目根目录运行命令。数据与旧交付材料保留在根目录；本目录只包含本轮新实现。

当前已实现严格 v3 reader、数据和设计名册审计、独立评分、`objective_v1`、位姿种子/精化以及 G0 exhaustive/beam 数值原型。TCA 已有持久化候选/竞争队列、24 chart、B0/B1 Bernstein、精确整数分配、独立分配核验和完整不剪枝 coverage ledger。四个冻结 incumbent 的 objective 上界、正深度、全部 3,715 个当前叶盒和 17 棵当前/历史覆盖树已完成独立有理重放，四例全域竞争下界仍为 0。局部 rank/condition 重放与隔离执行入口也已接通；质量阈值尚未设定，全部方法仍只输出候选，不剪枝或确认。

## 进入环境与验证

```bash
cd /home/DATA/Downloads/UsrSourceCode/ZhangPan/shuangxing
source /home/ps/anaconda3/etc/profile.d/conda.sh
conda activate shuangxing
python -m pip install --no-deps -e dualstar_assoc
python -m pytest dualstar_assoc/tests
```

数据入口记录在 `configs/data_locations.yaml`。`data/v3_public/solver_input` 是公开输入视图；`data/v3_eval` 供独立评分使用。两者当前是同一账号下的目录/符号链接隔离。

## 数据审计

```bash
python -m dualstar.cli preflight --config configs/v3_dev.yaml --output runs/new_preflight
python -m dualstar.cli audit-data --output runs/new_audit
```

输出目录必须为空。审计核对 17,200 个场景、34,400 个公开/私有文件的哈希，生成 evaluator 名册、quarantine、公开输入摘要和仅含 opaque ID 的任务清单。主任务 dev 有 503 个场景；旧数据使用历史仍标记为 `unknown`。

## v4 训练图像前端

`scripts/run_v4_f0_train.py` 的 `prepare` 从交付版名册选出全部 12 条 train/control N=6/8 序列，按白名单物化 `data/v4/public`，绑定源文件、像素、预登记配置和实现摘要。此入口不会生成 `data/v4/eval`。`run` 使用 `bwrap` 按序列隔离执行，不能回退到非隔离模式。曝光对按实际时间戳选择；同帧在 K=2/3 两窗中重复出现时只检测一次。只在 32 秒主窗做 CPU 检测定位，其他窗只核对配对。

在上述 `shuangxing` 环境中只读核验本批证据：

```bash
PYTHONPATH=dualstar_assoc PYTHONDONTWRITEBYTECODE=1 python scripts/run_v4_f0_train.py verify \
  reports/20261119_v4_f0_train_v1_registration.json runs/20261119_v4_f0_train_v1
```

该命令核验文件、像素、曝光选择、隔离回执和汇总，不重跑检测。这是定位冒烟批，逐帧峰值、失败原因、像素与切平面协方差见 `scenes/<opaque_id>/payload/result.json`。

后续 `scripts/run_v4_f0_tracking_train.py` 在同一 v4 训练名册上增加主窗连续帧单相机成轨。`prepare` 绑定原定位证据、代码和跟踪配置，`run` 只接收新输出目录，在 `bwrap` 中处理 A/B 各自的全部主窗帧。三档阈值共享检测结果，K=2/3 只导出实际配对帧的原始有效定位，不导出预测补点。只读复核成轨批：

```bash
PYTHONPATH=dualstar_assoc PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python scripts/run_v4_f0_tracking_train.py verify \
  reports/20261119_v4_f0_tracking_v1_registration.json runs/20261119_v4_f0_tracking_v1
```

成轨批共 408 帧。每档阈值和每种 K 均为 7/12 条满足匿名轨迹交接检查、5/12 条拒绝，拒绝原因在 `audit.json`，逐轨原始观测和事件见 `scenes/<opaque_id>/payload/result.json`。`complete_public_tracks` 不是 `TrackletBatch` 或几何确认。本批没有跨相机关联、真值计分或阈值选择。

`scripts/run_v4_tracklets_train.py` 另行登记和回放冻结成轨、公开相机参数。隔离 worker 的数据输入只挂载本序列的两个 JSON 文件，宿主复算不读取图像或重跑成轨。新批次依次使用 `prepare <registration>`、`run <registration> <new_run_dir>`；验收批可直接只读核验：

```bash
PYTHONPATH=dualstar_assoc PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python scripts/run_v4_tracklets_train.py verify \
  reports/20261119_v4_tracklets_v1_registration.json runs/20261119_v4_tracklets_v1
```

适配保留原曝光、原像点、逐点协方差及缺测掩码，协方差换到几何模块的切平面基。每档阈值及 K=2/3 各构造 12/12 份原始批次，5/12 条结构拒绝，另 7/12 条质量拒收，0/12 条求解放行。逐点主轴 sigma 仅用于诊断，`V4_QUALITY_POLICY_UNSET` 不允许原始批次通过 `require_core()`，即使 sigma 恰好相等也不放行。`audit.json` 按视图记录分母、状态及原因，`quarantine.jsonl` 保存非法输入，原始批次见场景 `payload/result.json`。没有选择 F0 阈值或运动门限，也没有运行关联或真值评分。见[机器验收](../reports/v4_tracklets_validation_20261119.json)。

## 运行 G0 与独立评分

```bash
python -m dualstar.cli run-g0 --config configs/v3_g0_smoke_n5.yaml --output runs/new_g0_n5
python -m dualstar.cli score \
  --predictions runs/new_g0_n5/predictions.jsonl \
  --tasks tasks/g0_smoke_n5_opaque.csv \
  --public-root data/v3_public --truth-root data/v3_eval \
  --output runs/new_g0_n5/eval
```

预注册的两例 smoke 可在已有 screen 中运行：

```bash
screen -r shuangxing
bash scripts/run_g0_smoke.sh new_smoke_run_id
```

按 `Ctrl-A`、`D` 脱离 screen。日志在 `runs/logs/<run_id>.log`，单场景每 30 秒输出心跳。每个场景有独立子进程和时间/内存限制；子进程退出或输入异常仍产生终态。总预算配置为 60 秒，搜索预留 10 秒给候选重放和输出。该历史 G0 runner 的父进程核验与最终落盘计时仍有缺口，其成绩按历史软预算报告。下述 TCA 隔离入口单独管理包含核验与落盘的总预算。

逐场景结果在 `scenes/<opaque_id>.json`；汇总诊断为 `results.jsonl`；独立评分读取冻结的 `predictions.jsonl`。主进程记录公开输入、配置、源码、依赖版本和预测哈希。下列命令只在这些内容均未变化时继续未完成场景：

```bash
python -m dualstar.cli run-g0 --config configs/v3_g0_smoke_n5.yaml --output runs/new_g0_n5 --resume
```

已写终态的超时场景不会在 resume 时追加预算；增加预算应另建配置与输出目录。G0-exhaustive 只有所有映射的拟合包都运行完才设置 `discrete_exhaustive=true`，其中各局部优化仍可能达到 `max_nfev`；失败/收敛诊断随结果保留。beam 固定先对全部映射排序，再精化前 128 个。`top2_gap` 只比较已得到的不同映射候选，不能用作连续全域间隔。

## 人工例子

```bash
python -m dualstar.cli make-example --output runs/new_artificial_input
```

该命令生成一个独立的无噪声、负 z、非恒等映射小例子及其已知姿态。它用于接口和数值检查，与项目研究数据和其生成器分开。

当前状态和本轮后续工作见 `reports/项目进度_20261118.md`；首阶段记录保留在 `reports/实施进度_20261117.md`，技术约定以根目录主实施方案和 `docs/bound_spec.md` 为准。

## TCA exact candidate replay

`scripts/audit_tca_exact_candidates.py` 只读取已冻结 route_v3 incumbent、checkpoint 和公开输入，不调用关联 solver。它按已登记的 binary64 q/t proposal 重算 exact-normalized objective 上界与两列有向射线最小二乘深度；结果只证明候选上界和正深度，不构成完整 coverage 或 identity 证书。已登记 v2 运行和来源哈希见 `reports/20261118_tca_exact_candidate_v2_registration.json`、`runs/20261118_tca_exact_candidate_v2/audit.json`。

## TCA 局部质量和隔离执行

`scripts/audit_tca_quality.py` 先用 `--prepare-registration` 固定来源，再重读同一人工输入和三个既有 dev 输入，独立计算白化残差的五维局部雅可比和双射线深度系统的条件数界。四例均证明局部秩为 5，J/正深度与候选重放 v2 一致。三个 rank/condition 阈值全部留空，结果为 `QUALITY_THRESHOLDS_UNFROZEN`。首次证据在 `runs/20261118_tca_quality_v1/audit.json`。

`scripts/run_tca_supervised.py` 用两个 Bubblewrap worker 依次运行搜索和独立核验。两者只接收所需运行环境、只读源码、单个公开输入和各自的输出目录；核验还可读已冻结的搜索产物。默认要求 OS 隔离，且禁用 worker 网络。下例使用 60 秒总预算、40 秒核验预留、128 节点上限，在新目录复制人工验收；首次只登记，随后用同一组参数去掉 `--prepare-registration` 执行：

```bash
PYTHONPATH=dualstar_assoc python scripts/run_tca_supervised.py \
  --public-path runs/artificial_g0_input2/public/solver_input/artificial_permuted.jsonl \
  --output runs/new_tca_supervised_artificial \
  --registration reports/new_tca_supervised_artificial_registration.json \
  --wall-time 60 --verify-reserve 40 --max-nodes 128 --prepare-registration
```

结果以关联 `terminal.json` 的 `receipt.json` 为准。终态写完后才核对总耗时；写入超时、内存超限或核验未完成时不得发布候选。RSS 为父进程与发现的 worker 子树 RSS 之和的采样峰值；当前仅监控终止，不是 cgroup 硬限制。`--resume` 校验输入、配置、版本、产物及终态语义后只返回已有回执，不续跑或追加预算。当前人工验收见 `runs/20261118_tca_supervised_v2/receipt.json`；精确计算和计时边界见 `docs/bound_spec.md`。

## 分层开发诊断

`scripts/audit_tca_depth.py` 固定同一人工输入与三个既有 dev 输入，预登记后比较 `min_halfwidth=2^-8/2^-10/2^-12`。每次独立使用 60 秒端到端预算、10 秒核验预留和 1,024 个累计节点；局部候选路径另作有理求界，不用于全域搜索初始化。用新的运行 ID 执行：

```bash
PYTHONPATH=dualstar_assoc python scripts/audit_tca_depth.py \
  --run-id YOUR_NEW_RUN_ID --prepare-registration
PYTHONPATH=dualstar_assoc python scripts/audit_tca_depth.py \
  --run-id YOUR_NEW_RUN_ID
```

逐例结果、按深度的数值零边比例、汇总和局部证据保存在该运行目录。全域零边比例在使用快速角点见证时是保守下界。批量导入、局部试算和汇总开销不混入单场景 API 计时；完整代价另报。若给定预算下没有正全域竞争间隔，按预登记停止，不自动扩大预算或启动 pilot32。

全前沿有理重放入口为 `scripts/audit_tca_exact_coverage.py`，先用 `--prepare-registration` 固定来源和产物，再以同一参数执行。它独立检查当前与历史 epoch 的 24-root 分割及 incumbent 版本，对每个当前叶盒使用精确角点零下界见证或完整有理 B0/B1 回退；全域竞争界取全部当前叶盒的最小值。接口与零见证的适用条件见 `docs/bound_spec.md`。审计通过只表示证据重建一致，确认和剪枝仍关闭。

`scripts/run_g0_n7_subset_grid.sh` 比较同一 N7 dev 场景的 1/4 子集；
`scripts/run_g0_dev_stage2.sh` 包含 N6/N8 普通预算和独立 N6 高预算；
`scripts/run_g0_remaining_strata.sh` 跑其余 7 个预注册层首例。
各脚本接受新的运行 ID，并把日志写入 `runs/logs/`。

P3 新增 `epoch-vote-v1` 公共输入入口，可用
`python -m dualstar.cli run-epoch-vote --config configs/epoch_vote_artificial.yaml --output runs/new_epoch_example`
运行人工例子，之后用相同 `score` 命令独立评分。该方法的严格配置额外要求
`baseline.delta_vote`，并显式允许 K=1。它仍只输出候选。

`f16-inspired-fixed-pose-witness-v1` 目前只是固定 R,t 的角度见证和部分匹配
基数下界原语，尚未接入正式评测 CLI。实现范围、人工失败记录及缺口见
`docs/baselines/Epoch-vote_F16_原语状态.md`；原文对照规格和验收顺序见
`docs/f16_spec.md`。原生与轨迹适配的正式对照仍待验收。

人工 F16 搜索的六组结果已冻结。从工作区根目录（或复现包解包目录）在
`shuangxing` 环境中只读重放：

```bash
export PYTHONPATH=dualstar_assoc PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python scripts/audit_f16_search.py verify --run-id 20261119_f16_search_v1
```

如需重新执行人工对照，用未占用的运行 ID 依次调用 `prepare`、`run` 和
`verify`。`prepare` 冻结配置与源码摘要，`run` 只接受对得上的登记，旧证据
不覆盖。[验收记录](../reports/f16_search_validation_20261119.json)包含逻辑预算、
全域基数区间、身份竞争、计时口径和复现包；这些跑次不读取真实数据或身份真值。

人工搜索的资源限制与检查点恢复可用同一环境只读重放：

```bash
python scripts/audit_f16_resource.py verify --run-id 20261119_f16_resource_v1
```

[资源验收记录](../reports/f16_resource_validation_20261119.json)包含每例累计
60 秒截止、worker 的 2 GiB 与单任务 cgroup 限制、三组中断续跑及超时保留的界。
解包后可执行同一命令，`verify` 无需启动受限进程。重新执行 `prepare`、`run`
需新 ID 及已委派 memory 和 pids 控制器的 Linux 用户 systemd。人工输入合同
与 v3 公共对照分开，证据仍仅用于开发候选。

v3 公共输入对照已冻结三个既有开发场景的首历元和全历元结果。使用上述环境，只读复核：

```bash
python scripts/audit_f16_public.py verify --run-id 20261119_f16_public_v1
```

[公共输入验收](../reports/f16_public_validation_20261119.json)包含六次区间、各阶段见证、资源回执与仅含三个登记输入的复现包。搜索和独立重放共用每例 60 秒，实际为 1.793–13.216 秒。全历元没有找到共同位姿见证，未求界区域保留完整图，两种配置都只提供开发诊断。

新增 `g0-beam512-dev-v1` 是单独版本的宽 beam 开发诊断，配置为
`configs/g0_dev_n7_beam512_v1.yaml`。原 `g0-beam` 固定宽度 128。
二者均为候选模式，版本语义见 `docs/baselines/G0_开发方法版本.md`。

`scripts/diagnose_g0_beam.py` 只接受已冻结并评分的 dev 结果，独立重算
排序以定位 beam 截断；`scripts/summarize_g0_dev.py` 校验预测、输入、
配置、源码、任务分母和评分哈希，生成开发比较表。评测侧诊断可读取
已评分的真实身份标签，输出不得作为 solver 的输入。

TCA 的中心候选与竞争分配分阶段诊断可用新的运行 ID 执行：

```bash
bash scripts/run_tca_candidate_diagnostic.sh new_candidate_run_id
```

它先运行测试，再使用人工公共输入和 3 个预登记 dev 场景；结果仍是
`candidate_only`，不读取真值、不剪枝，也不接入生产 runner。当前审计只在
已评估 frontier cell 上提议中心 mapping，记录可行上界和固定 incumbent 的
竞争下界，并用独立 DP 重放。proposal、fresh replay、competition DP 和文件
I/O 不受 coverage/refinement 软预算约束；报告记录阶段总耗时，fresh replay
和文件 I/O 尚未分别计时。

TCA 数值组件接口位于 `dualstar.search`；非剪枝覆盖账本诊断入口为
`bash scripts/run_tca_coverage_diagnostic.sh new_run_id`。组件只用于数学/数值诊断，审计范围和已知舍入偏差见
`reports/P3原型进度_20261118.md` 与 `docs/bound_spec.md`；不得把组件下界用于剪枝或确认。

## F16 artificial adaptation replay

当前[人工对照](../reports/f16_artificial_adaptation_validation_20261119.json)分别改变位姿提议与全域满双射排除；验证器重建全域覆盖、逐历元点见证及严格有理排除证据。用本项目环境从根目录只读复放，不启动搜索、不读取 v3/v4：

```bash
PYTHONPATH=dualstar_assoc python scripts/audit_f16_adaptation.py verify \
  --run-id 20261119_f16_artificial_adaptation_v1
```

仅支持人工小规模合同，不进入正式 F16 调用链。资源、逻辑截止、未判定候选和仍待验收的工作见[规格](../docs/f16_spec.md#全历元人工改进对照)。
