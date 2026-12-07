# V4 C/原始 UA：预测锁后评分执行勘误 v1.0

日期：2026-12-01（Asia/Shanghai）

## 状态与范围

v4 固定名册已生成并 QA；C/原始 UA 的 64 个预测终态均已完成，prediction lock SHA-256 为 `10dac9d842cbf9b1bed67287a54a5114e85fd81087aad58af28516969588e835`。原始 v4 只读预测核验在目录审计假阳性修正下通过，`truth_opened=false`，尚无 scoring directory、score authorization 或标签访问回执。

预测阶段目录名勘误由 `prediction_execution_amendment.json` 冻结。评分前再加一个**仅解决执行入口适配**的版本化 wrapper：它使用同一修正后的只读目录审计；并在评分程序请求独立 `verify` 子进程时，改为调用 `verify_v4_c_ua_independent_prediction_lock_after_audit_erratum_20261201.py`。这个子进程仍以原 v4 runner 的正式 `verify` 逻辑、相同执行合同和公开 worker 回放生成逐字节相同的 verification JSON；差别仅为注入修正后的 read-only catalog audit，以免原始 allowlist 再次把日期化 run 目录误拒。

## 固定不变项

- 固定既有 32 族 DATA、generation registration/receipt、lineage、预检和 presampling；禁止重新生成、补样、换族、修改图像输入或重新运行求解器。
- C 与原始 UA 算法、代码、作业资源、同批执行顺序、指标、停走门及 `candidate_only` 输出完全不变。正式 `select/check/test` 不修改。
- 原 registered scoring 逻辑、逐场景标签访问回执、初评和独立 replay 均不改；评分授权必须在 64 行预测锁独立核验后，由 `authorize` 步单独写入。
- 本勘误登记本身不打开 truth NPZ、不生成 truth manifest、不运行评分，也不授权正式 truth。

## 授权边界

只有 `scoring_execution_amendment.json` 与其摘要验证通过，预测锁/执行合同/预抽样登记/生成回执均与原件一致且没有 scoring 输出时，才能调用 `authorize`。授权之后方可调用一次初评 `score`；初评分数先锁定并逐景记录标签访问，再调用独立 `replay`。初评与 replay 不逐字节一致时停止，不调整算法或同批重算。
