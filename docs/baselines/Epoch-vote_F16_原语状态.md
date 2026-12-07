# Epoch-vote 与 F16 原语状态

## Epoch-vote-v1

`dualstar/baselines/epoch_vote.py` 使用公共 reader 和 opaque scene ID。每个 epoch 的公开派生输入使用 parent input hash 与 epoch 序号经 SHA256 得到独立输入标识；共同拟合包仍由该标识、映射、全局 seed 和共同 seed_family 决定，不加入 method ID。N≤6 枚举 N!，N7/N8 排序后拟合前 128 个。

该历元满足 `J_k <= J_{k,min} + delta_vote` 的可行数值映射进入候选集。每个集合按其大小归一后给 A/B 边投票。最大权双射给出代表映射；N 次禁边最大权分配计算不同映射的竞争票数，再显式枚举记录并列映射。共享 `objective_v1` 精化只检查代表映射，不反向修改投票集合。

总求解预算 80% 等分给各历元，余下时间用于投票和共享精化；runner 另预留数值重放与输出时间。未完成的历元、共享精化和 tie scan 保留原因码。配置必须显式允许 K=1，场景输入范围仍按配置门控。

当前接口只返回 `candidate_only`。局部候选集不是完整连续解集，票差不证明身份唯一。测试包含负 z、多历元、非连续 ID、并列投票与 K=1。一轮人工负 z 端到端原型运行只找到了 3/5 条正确边，结果保留，不能宣称基线通过性能门禁。

## F16 固定姿态 witness 原语

本地原文为 [Fredriksson 2016](../../文献/01_几何与未知对应/Fredriksson_2016_CVPR_unknown_correspondences.pdf)。Definition 1–2 和 Problem 2 定义双端角度可行点与最大一对一内点集合；§2.2–2.3 使用球面三角形和二分图匹配对平移求界，§3 扩展旋转搜索。本文相机符号转换按主方案采用 `X_B=R X_A+t`。

`dualstar/baselines/f16.py` 的方法 ID 为 `f16-inspired-fixed-pose-witness-v1`。`score_fixed_pose` 需要调用方给定 R,t。它尝试用两射线三角化产生局部三维 witness，仅接受两端重投影角均不超过 `lambda_ang*sigma_scene` 的 witness。不同边、不同历元使用各自局部点；全部历元模式对可行边取交集，再做最大基数匹配。

此实现只找充分可行见证，边集合可能漏掉实际可行边。因此 `cardinality` 显式标记为数值可行下界，`cardinality_upper_bound=None`。没有 witness 不能判边不可行；返回 `WITNESS_SEARCH_INCOMPLETE`、`POSE_SEARCH_UNIMPLEMENTED`、`UPPER_BOUND_UNAVAILABLE`，并保存局部点和两端角度供独立重算。

该原语不实现原文 wedge 上界、旋转/S² 覆盖、pose 搜索、竞争身份排除或正式区间保证，不能称作 `F16-native-epoch` 或完整 `F16-tracklet-adaptation`。当前不接入正式基线评测 CLI。

2026-11-18 已交付 [F16 原文对照规格](../f16_spec.md)，包括 `X_B=R X_A+t` 与原文平移坐标的转换、角度可行性、基数上下界、未闭合覆盖与身份排他合同。固定 pose 见证、球面 cell 界、旋转外层与竞争重放仍须分别验收；规格完成不等于完整方法已经实现。

## 2026-11-18 本地边界验收

按登记 [20261118_f16_local_v1](../../reports/20261118_f16_local_v1_registration.json) 增加了本地组件 `dualstar/baselines/f16_local.py` 和独立复核器 `dualstar/evaluation/f16_local_replay.py`。这不是原生 F16 的新方法 ID，也没有接入正式基线 CLI；它只接受调用方给定的四元数姿态和 A 坐标平移参数。

固定姿态组件同时保存两类证据：有限、非零的两端角度见证及其严格正裕量，和可独立重放的球面 cell 支持分离证书。固定姿态的见证图给出下界，未找到点继续保留为 `unknown`；球面三角形上界只在一个支持法向或两个支持法向的组合把三个生成元严格分离时删边，顶点采样不能删边。B 端放宽角度若小于原阈值会拒绝输入；达到或超过 `pi/2` 时不生成删除证书，候选边全部保留为 `unknown`。

独立复核器只使用 `Fraction`、整数四元数旋转和角度包络重建见证/删除证据。人工验收覆盖平移符号、负 z、姿态旋转、尺度、角度边界、零点、近平行/反平行、三角形内部相交、联合支持分离、跨历元交集及 `N≤5` 的穷举匹配；新增本地测试 52 项，工作区回归 **695 项通过**，日志为 [`20261118_f16_local_full_tests.log`](../../runs/logs/20261118_f16_local_full_tests.log)。

这一步只完成固定姿态和单个球面 cell 的局部验收，仍没有旋转盒/球面完整覆盖、pose 搜索、身份竞争排除、原生 F16 轨迹适配或 calibration/test 运行；这些缺项不能由本地组件测试替代。下一步是单独登记旋转覆盖、预算中断和恢复的完整性验收，再考虑接入正式比较。

## 2026-11-19 人工覆盖和恢复验收

[覆盖账本](../f16_spec.md#覆盖账本与恢复设计)和[独立恢复验收](../../reports/f16_coverage_validation_20261119.json)已完成。人工运行覆盖全部 8 个乘积根，94 次拆分后保留 146 个活动分块；五种运行路径的最终账本与检查点一致。几何边界核验独立检验了旋转中心误差、球面顶点包围和严格分离。本次无匹配求解、全域基数界或身份排他，未新增方法 ID 或正式 CLI 入口。
