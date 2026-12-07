# V4 C/原始 UA 独立复验：生成后目录名审计勘误 v1.0

日期：2026-12-01（Asia/Shanghai）

## 背景与范围

批次 `v4_c_ua_independent_replication_v4` 已按原 v4 设计完成唯一一次 32 族名册生成，生成回执和 read-back QA 均通过；尚未运行该名册的 C/UA 求解器、锁定新名册预测或打开标签。

生成后，原冻结 `audit_v4_c_ua_independent_catalog_v4_20261201.py` 在审计 receipt 目录集合时把 `generation_receipt.json` 的父目录名（`20261201_v4_c_ua_independent_replication_v4`）与逻辑 batch ID（`v4_c_ua_independent_replication_v4`）当作同一个字符串，故在验证本批 receipt 内容前错误拒绝。其下游候选校验已经按日期目录访问该 receipt；独立复核确认属于目录名比较缺陷，而非新族与 508 个已知族发生碰撞。

## 唯一运行时修复

本勘误只适用于预测阶段的只读 catalog 审计调用：

1. 新的独立只读审计器分别使用 `RUN_DIR_NAME` 与 receipt 内的 `BATCH_ID`，逐批复核历史 508 族链、registration/receipt/lineage 摘要、当前 32 族 lineage、manifest、generation QA、公开文件数量及 no-replacement/no-conflict 条件；
2. 审计器返回的历史 catalog 摘要必须与冻结协议登记中的 `catalog_audit` 逐字段相等；当前批 receipt 另行检查，不增加到排除基数 508；
3. 一个短生命周期 wrapper 在进程内把该只读审计函数绑定到已冻结 runner 的 catalog 模块，然后要求重新计算的 execution contract SHA-256 与已冻结 engineering preflight 一致，且 presampling pins、generation receipt 及 solver job/resource contracts 全部一致；
4. wrapper 只可启动预测/锁定，不可生成、重抽、评分或访问真值。原 runner、生成器、solver、协议、presampling 文件、已生成 DATA、generation registration/receipt 均不修改。

这不是算法变更，不选择或更换族，也不改变 32 族设计、执行顺序、solver/资源、指标或停止门。wrapper、审计器、launcher 的摘要与原预检/预抽样/生成摘要一并写入独立的 `prediction_execution_amendment.json`，以说明这项发生在任何新名册求解与标签访问之前的工程勘误。

## 限制

该勘误**不**把全历史覆盖未知改写成全覆盖；508 只是已登记本地 lineage 的已知计数，`full_source_catalog_coverage=false`、`unknown_history_excluded=false` 继续有效。原始 v4 catalog 审计脚本保留不动，原预抽样登记不重写。评分仍需独立锁后授权；本勘误不授权评分。
