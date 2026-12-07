# dataset_v3 — 隔离层（solver_input / secret_truth 分离）

本目录是 `dataset_v2` 的**评测隔离层**，不是另一份数据。同一个场景在
`dataset_v2/scene/<config_id>/<scene_id>.npz` 里是完整记录（观测 + 真值 + 标签），
在 `dataset_v3` 里被拆成两个文件：

```
solver_input/<opaque_id>.jsonl   求解器唯一可见的输入，共 6 个键
secret_truth/<opaque_id>.npz     全部真值与标签，评卷/审计方可见
scene_index.csv                  opaque_id -> source_scene_id 的映射（评卷方可见）
configs/file_hashes.csv          34,400 个文件的逐文件 sha256
```

**隔离的动机**：`dataset_v2` 的单个 npz 同时装着观测和答案，一个不小心就会把
`true_rows` 或 `label_match_b` 当特征喂进求解器。更隐蔽的是**行序恒等**——
在 `dataset_v2` 里，正确对应就是行号相等，于是「tracklet i 配 tracklet i」
这条假规则能拿到 100% 准确率却什么也没算。v3 用随机置换打掉这条捷径。

---

## 一、solver_input/<opaque_id>.jsonl

每行一个观测，键集恰好 6 个，**多一个都没有**（`validate_v3.py` 的 V1 断言）：

| 键 | 类型 | 说明 |
|---|---|---|
| `epoch` | int | 历元序号 0..K-1 |
| `camera` | str | `"A"` 或 `"B"` |
| `tracklet` | int | 该相机内的航迹编号。**A 为 `0..n_a-1`，B 为 `1000..1000+n_b-1`**，两个命名空间不相交 |
| `bearing` | [float,float,float] | 相机系单位视线方向 |
| `sigma_rad` | float | 单轴测角 1-sigma，弧度（全场景同值） |
| `frame_time_s` | float | 该观测的**真实曝光时刻**，秒。偏移格里 B 比 A 晚 `dt_s` |

行数 = K × (n_a + n_b)。**没有** `scene_id`、**没有**目标编号、**没有**任何
`*_gt`/`label_*`/`cert_*` 字段。顺序是 A 全部历元在前、B 在后交错，但
**不要依赖行的先后顺序**——只按 `(camera, tracklet)` 索引。

⚠ **`tracklet` 是随机置换后的编号，不是原始行号。** 两个相机的置换独立抽取，
所以「A 的 tracklet 3 对应 B 的 tracklet 3」这种猜法准确率是随机水平。

⚠ **两个相机的 tracklet 命名空间不相交（v3.1 起）**：A 用 `0..n_a-1`，B 用
`1000..1000+n_b-1`。v3.0 两侧都是 `0..n-1`，实测把同号配起来的准确率是
16.81%，随机基线 15.94% —— **不是答案泄漏，但让"同号配对"这个错做法在语法上
合法**，读者必须靠那条测量才敢放心。加了偏移之后它连候选都不是，不需要任何
测量就成立。偏移量 `1000` 不携带信息：每侧的航迹条数本来就能从 JSONL 数出来
（每个历元每条航迹一行），所以知道 B 从 1000 而不是 0 起算，对配对毫无帮助。

### 一.1 `solver_input/_meta.json`（v3.2 起）

这是 `solver_input/` 里**唯一一个不是场景的文件**（以 `_` 开头，所以数场景时
要跳过它）。它载两个全场景同值的常量：

| 键 | 值 | 为什么必须给 |
|---|---|---|
| `fov_half_deg` | `10.0` | 判"这个观测是否靠近视场边缘"（`F_NEAR_EDGE` / `F_BEYOND_FOV`）的唯一依据 |
| `window_s` | `1.0` | `F_SUB_SIGMA` 的判据输入；**不可从时间戳推导**——K=1 的 500 个场景 `frame_interval_s=0` |
| `schema_version` | `"v3.2"` | — |

给了六个逐行键加这两个常量，`bearing_cov_*`、`ang_rate_*`、`quality_flags_*`
都能**精确重建**（实测 18/18、20/20，用求解器自己手上的含噪视线也算得对）。
`sigma_rad` 已逐行给，不需要重复。

**`boresight_world` / `boresight_a_body` / `boresight_b_body` 故意不给**：
`quality_flags` 真正消费的是 epoch-0 视线的**极小极大包围轴**，那是视线本身的
纯函数，不需要生成器当时抽的那根轴。

### 一.2 `frame_time_s` 在偏移格上的含义（v3.2 修正）

v3.2 之前，两台相机在同一历元写**同一个** `t`，包括 3,050 个曝光偏移场景——
而那些场景里 B 实际晚 `dt_s` 曝光。真值最多差 **101σ**（1800″ 格、dt=100 ms 时
目标在窗口内移动 202″），而求解器被告知两台相机同时曝光。

**什么都不给是诚实的；给一个断言同步的值，是在求解器有权信任的字段里撒谎。**
现在 B 写 `t + dt_s`，A 写 `t`。偏移量本身仍在 `FORBIDDEN` 名单里——给的是两个
可以相减的时间戳，不是 `dt_s`。

由此可以自己做同步检查：同一历元内 `t_B - t_A` 就是实际曝光偏移。校验器新增
V9 断言这个差等于真值里的 `reported_exposure_offset_s`，并断言 A 侧相邻历元的
间隔等于 `frame_interval_s`（否则两边一起写垃圾也能骗过第一个断言）。

## 二、secret_truth/<opaque_id>.npz

81 个字段，含 `dataset_v2` 原 npz 的全部内容（**阵列保持原始行序**）加上
隔离层专有的字段。要点：

| 字段 | 含义 |
|---|---|
| `true_rows_solver` | **(n_a,) 求解器编号下的正确对应**，-1 表示无对端。**评分用这个** |
| `true_rows_orig` | 原始行序下的正确对应，用于和本文件里的阵列对照 |
| `true_rows` | `true_rows_solver` 的别名（历史名，保留兼容） |
| `true_rows_is_identity` | 仅当两侧完全共用、且置换恰好复合为恒等时才为 True；**H0 场景必须为 False** |
| `perm_a` / `perm_b` | 原始行 -> 求解器行的置换 |
| `perm_digest` | **两个置换的 sha256（v3.1 起）**，用于校验重导出用了同一批置换，而不必重跑 RNG |
| `anon_seed` | 该场景匿名化随机流的种子（uint64）。`perm_digest` 是从它推出的结果，两者都存：种子解释"同一次导出"，摘要可校验 |
| `tracklet_offset_b` | B 侧 tracklet 编号的起始偏移（v3.1 起为 1000；v3.0 文件无此字段） |
| `rows_are_in_original_order` | 恒为 True。**说明的是本文件里的阵列**（va/ub/depth/label 都是原始行序），**不是** solver_input |
| `source_scene_id` / `source_config_id` | 回溯到 `dataset_v2` 的原名 |
| `schema_version` | `"v3.1"`（v3.0 为旧版，两侧 tracklet 同号） |

### 为什么存种子**和**摘要

种子能解释"两个置换是怎么来的"，但它不是校验和——同一个种子喂给一个改过的
`anon_permutations`（比如改了重抽逻辑）会得到不同的置换而种子不变。摘要是两个
置换各自字节的 `sha256`，任何一侧变了它都会变。只存摘要则丢失了"能否复现"的
线索。两个一起存，才既能复现又能检出偏离。

**摘要在 `validate_v3.py` 里是独立重算的，不是 import 过来的**：校验器如果导入
被校验的模块，就无法发现那个模块里的 bug；两份实现不一致时每个文件都会报摘要
不匹配——一个很响的失败方向，正好是对的失败方向。

### 两套编号为什么必须分开

solver_input 是置换后的顺序（否则匿名化等于没做）；secret_truth 里的
`va`/`ub`/`label_*` 等阵列保持原始顺序（逐行重排二十个行索引字段是二十次
引入静默 bug 的机会）。两者之间的桥就是 `perm_a`/`perm_b`：

```
true_rows_solver[i] = inv_pb[ true_rows_orig[ pa[i] ] ]     （-1 保持 -1）
```

`validate_v3.py` 的 V6b 断言两套编号描述的是同一个配对，V6 断言配对合法
（无越界、无重复、与 `n_a`/`n_b` 一致）。**这行公式不是装饰**：v3 早期版本
里 `anon_permutations` 的"非恒等"判据写错了两次，就是因为没有从这条公式
反推判据，而是凭直觉比较了两个相机的新行号。

## 三、scene_index.csv

```
opaque_id,source_scene_id,source_config_id,n_lines
```

`n_lines` = 该场景 solver_input 的行数（= K × (n_a + n_b)），便于不打开文件
就核对行数。`opaque_id` = `blake2b(source_scene_id, digest_size=8).hexdigest()`，
是场景 ID 的确定性函数（不是随机 salt），所以同一 `scene_id` 每次导出得到同一个
`opaque_id`。**这意味着 opaque_id 只是去掉了语义，不是密码学意义上的不可逆**：
知道原 ID 就能算回来。它防的是"不小心看见"，不是"刻意逆推"。

## 四、规模（实测）

| 项 | 数量 |
|---|---|
| 场景对 | 17,200（与 `dataset_v2` 一一对应） |
| `solver_input` 文件 | 17,200 |
| `secret_truth` 文件 | 17,200 |
| 观测总行数 | 446,348 |
| 磁盘 | 403 MB |
| `configs/file_hashes.csv` | 34,400 行 |

`secret_truth` 的字段数 = `dataset_v2` 对应格的字段数 + 隔离层专有字段
（`true_rows*` 4 个、`perm_a`/`perm_b`、`perm_digest`、`anon_seed`、
`tracklet_offset_b`、`rows_are_in_original_order`、`source_*` 2 个、
`schema_version`）。因为 `dataset_v2` 六类格字段数不同（62/68/69/71/74/80），
`secret_truth` 的字段数也随格变化，**不要假设固定字段数**，用 `z.files` 判断。

## 五、使用约定

1. **求解器进程只能读 `solver_input/`**。`secret_truth/` 与 `scene_index.csv`
   属于评卷方。这是流程约定，不是技术强制——进程层面没有权限隔离（本机
   E: 盘为 WSL 9p 挂载，实测 `chmod 000` 后文件仍可读，见 DATASHEET 限制 14）。
2. **评分必须用 `true_rows_solver`**，并按求解器自己的输出编号解释。
   用 `true_rows_orig` 会得到系统性错误的分数。
3. **H0 场景（200 个，`source_config_id` 含 `pa6pb6`）的正确输出是"没有任何
   对应"**：`true_rows_solver` 全为 -1，`true_rows_is_identity=False`。
   一个从不输出"无对应"的方法在这些场景上会得到 0 分，这正是它们存在的理由。
4. **不要用 `dataset_v2` 的行序恒等做基线**。`naive_assoc` 在 v2 上的 92.3%
   就是这条捷径的直接结果（见 DATASHEET §5.3 警示）。
5. **两侧 tracklet 编号属于不同命名空间**。不要写「A 的 id 是否等于 B 的 id」
   这类判断；先按 `camera` 分桶，再在各自桶内按 `tracklet` 索引。
6. **`frame_time_s` 是真实曝光时刻，不是"第几个历元"**。偏移格里 B 与 A 的差
   就是曝光偏移，可以直接用它做同步；不要假设同历元内两相机同值。
7. **数场景时要跳过 `_` 开头的文件**：`solver_input/` 里除了 17,200 个 `.jsonl`
   还有一个 `_meta.json`。按扩展名过滤或排除 `_` 前缀均可。

## 六、复现

```bash
cd E:/harness/AB卫星调研
PYTHONUTF8=1 <python> proto/export_v3_split.py --apply     # 重新导出全部 34,400 个文件
PYTHONUTF8=1 <python> proto/validate_v3.py                 # V1-V10 + A9 全量校验
```

`export_v3_split.py` 的 `--apply` 默认关闭（draft 模式只报规模）。校验器的
出口判据有三行，**都必须看**：

```
U4 sidecar      : _meta.json (fov_half_deg=10.0, window_s=1.0, v3.2)
identity pairings in solver numbering: 0/17200 (0.00%)
permutation digest : 17200/17200 files carry one, 0 mismatch(es)
```

第一行缺失或报 `V10 FAIL` 说明 `_meta.json` 不在、残缺，或与 npz 里的常量不符
（v3.2 之前没有这一行）。
第二行不是 0 就说明匿名化失效，此时任何在 v3 上跑出来的准确率都不可信。
第三行报 `ABSENT from every file` 说明这是一份 v3.0 时代的旧导出（能跑但
无法与重导出对账），报 `mismatch` 说明置换与 `perm_a`/`perm_b` 自相矛盾。

## 七、版本

- **v3.2**（2026-11-09）：修 `frame_time_s`（偏移格 B 写 `t+dt_s`，此前两台
  相机写同一个 `t`，等于断言同步而真值最多差 101σ）；新增 U4 sidecar
  `solver_input/_meta.json`；`validate_v3` 新增 V9（时间自洽）与 V10（sidecar
  一致性）。实测 14,150 个非偏移场景的 JSONL **逐字节未变**、3,050 个偏移场景
  全部变化；置换与 v3.1 逐位相同
- **v3.1**（2026-11-09）：tracklet 命名空间 A/B 分离；`secret_truth` 新增
  `perm_digest`/`anon_seed`/`tracklet_offset_b`；`validate_v3` 新增 V8 与
  A9 摘要校验
- **v3.0**（2026-11-06 引入，2026-11-09 补齐本 README）
- 生成脚本：`proto/export_v3_split.py`；校验器：`proto/validate_v3.py`
- 已修复的三个真 bug（本目录的文件是在修复**之后**重新导出的）：
  - `truth_rows()` 把 `-1` 虚警当行号（numpy 负索引静默取到最后一个目标）
  - H0 场景的 `secret_truth` 曾携带虚构配对且 `true_rows_is_identity=True`
  - `anon_permutations` 的"非恒等"判据两次写错，导致 2 个场景的复合置换恒等
- v3.0 → v3.1 的置换**没有变**：`anon_seed_for()` 只是把原来内联的表达式
  提取成函数，同一 `scene_id` 抽到的 `pa`/`pb` 与 v3.0 逐位相同（实测 60/60）。
  变的只有编号命名空间和新增字段，所以更换版本的唯一影响是文件字节与哈希。
- v3.1 → v3.2 的置换同样**没有变**（`anon_seed_for` 未触及）。v3.2 改的是
  `frame_time_s` 的取值与新增的 sidecar，所以只有 3,050 个偏移场景的 JSONL
  与 17,200 个 `secret_truth`（其 `schema_version` 随导出变化）换了字节，
  其余 14,150 个 JSONL 与 v3.1 逐字节相同。
