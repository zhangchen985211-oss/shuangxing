# 数据划分 (splits)

权威文件是 `split_manifest.csv`；`manifest.csv` 与 `progress.jsonl`
末尾四列（`split`/`seed`/`parent_scene_id`/`scene_family`）是同一份
信息的镜像，三处必须一致（`proto/check_splits.py` 校验）。

## 划分口径

一个独立样本 = 一个完整双星观测窗口（一个 npz / 一个 scene），
**不是一帧、一个光点或一个置换**。同一原始场景的多个窗口必须以
相同的 `parent_scene_id` 归组，并落在同一 split。v1 中每个窗口都是
独立生成的，所以 `parent_scene_id == scene_id`（单元素组）；这在
未来引入裁剪窗口时必须改变。

## 六个 split

| split | 样本数 | 用途 | 阈值可否在此确定 |
|---|---|---|---|
| `dev` | 532 | 算法与生成器开发、查 bug；不用于任何结论 | 否 |
| `calibration` | 2109 | 只用于定拟合门、代价、状态边界与同步容限 | 是 |
| `test_id` | 7859 | 同分布但不同场景，用于报告主结论 | 否（用 calibration 冻结的） |
| `test_ood` | 1000 | 参数区间留出（两个噪声格 σ=1″/σ=5″），检验外推 | 否 |
| `challenge` | 5550 | 固定的几何模型失效案例（smooth/free 格） | 否 |
| `pressure` | 150 | 低视差压力格；只报搜索覆盖与失效模式 | 否 |

## 三条不可违反的规则

1. **阈值只在 calibration 上确定，然后冻结**，test 上只做施加。
   在 test 上调参会让报告的覆盖率失去意义。
2. **pressure 不与核心集合并**。`N_joint>=10`、部分匹配、搜索未完成
   的样本只能报"搜索覆盖"和"失效模式"，不能进入唯一性分母。
   `cert_status=inconclusive` 的行（3454 个）属此类。
3. **划分冻结后不因结果不理想重采样**。要改就新开 dataset_v3 并
   写明差异，否则"同分布"的声明无法成立。

## 划分是怎么来的

`test_ood` 与 `challenge` 按参数指认（噪声格 / 几何漂移格）；其余按
`blake2b("split:" + scene_id)` 的确定性哈希分配，比例为
dev 5% / calibration 20% / test_id 75%。用哈希而不是按标签分配，
是因为**按结果分配会把容易的样本全推到 test 去**，那正是划分要防的泄漏。
哈希用 blake2b 而非 Python 内建 `hash()`——后者每进程加盐，同一数据
两次运行会得到不同划分（`proto/degrade_curve.py` 曾被这个坑害过）。

## 已知的覆盖缺口

方案 §4.1 列了十二个场景族，v1 只实现了五个（`nominal`、
`correspondence_boundary`、`parallax_sweep`、`information_diversity`、
`pose_drift`）。缺的七个见 `configs/family_coverage.yaml`，其中
`timing_error`（曝光偏移轴）是进度记录里的 D3，
`partial_overlap` / `detector_failure` 生成器与 `proto/degrade.py`
已支持但网格没布格。**这些缺口不是"没差别"，是"没测"。**

## 冻结

版本、随机种子推导方式、源码与产物的 sha256 记在
`configs/freeze.json`。
