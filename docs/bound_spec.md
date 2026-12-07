# TCA 下界原型与局部有理重放合同 v0.3

本合同对应主方案 §10.2–§10.5、§15.2。已实现姿态 chart、B0、B1 Bernstein 残差界、精确整数分配和不剪枝的持久化候选/竞争数值队列。数值界只决定排序，不用于剪枝或确认；浮点几何结果仍标记 `prototype_float64 / numerical_bound_only`。新增 evaluator-only 单 cell 有理区间重放路径，范围和未完成项见文末；局部重放不等于完整场景证书。

## 姿态域

四元数使用 (w,x,y,z)。旋转 chart j 固定原始四元数第 j 个分量为 +1，另三个分量按原坐标次序取 [-1,1]。将其归一化并重建 R。任意非零四元数可选一个最大绝对分量，必要时整体变号，使固定分量为正；其他分量除以它后都在 [-1,1]，因此四张图覆盖 SO(3)。

平移 chart 固定某坐标为 sign∈{-1,+1}，另外两坐标按原顺序取 [-1,1]，归一化为 t。最大绝对坐标及其符号给出六张图，覆盖 S²。两者笛卡尔积为 24 个 root，每个 root 的五维盒为 [-1,1]^5。边界保留重叠，不去重。

每个盒保存 chart 和五维端点。按最长边二分，等长时取最小维序号；两个闭子盒仅在公共切面重叠，其并集等于父盒。零宽或浮点中点无法再区分的维度不能强行细分。

中心为 x_c、半宽为 h。沿盒内线段，原向量固定有一个绝对值 1 的分量，其归一化映射的 Jacobian 算子范数至多 1。可得旋转角变化至多 min(pi,2‖h_R‖₂)，平移方向角变化至多 min(pi,‖h_t‖₂)。慢速原型使用不含 sin 的较松包络

    eta = min(2, 2‖h_R‖₂ + ‖h_t‖₂)
    ‖E(x)-E(x_c)‖op ≤ eta, E=[t]xR

这里截断到 2 依赖每个 E 的固定算子范数为 1。不能将仅中心 pose 的正深度检查用于删除整个盒。

## B0 与目标函数

对公开单位 bearing a、b 和场景共同 sigma，中心残差为 r_c=bᵀE_ca，两端切平面梯度为 g_A=T_aᵀE_cᵀb、g_B=T_bᵀE_ca。按单位向量和固定 E 尺度有

    a_B0 = max(0, |r_c|-eta)
    G_A = min(1, ‖g_A‖₂+eta), G_B = min(1, ‖g_B‖₂+eta)
    v_max = max(v_floor, sigma_A² G_A² + sigma_B² G_B²)
    c_lower[i,j] = Σ_k a_B0[k,i,j]²/v_max[k,i,j]

由 a_B0≤|r| 和 max(v,v_floor)≤v_max，逐历元下界不超过相应 objective_v1 代价；对 k 求和仍然成立。分母必须使用方差上界。不同边可各自选择最有利 pose，故对后续分配得到的是松弛下界。大盒通常全零，不能据 B0 宣称有效加速。

该证明是实数算术合同。float64 的归一化、范数、乘加尚未做向外舍入，所以本阶段不把浮点 B0 用于正式证书。数值测试需用独立切平面投影公式重算 cell 内 pose 的逐边代价，并检查下界没有超过样本代价；反例导致停止扩展并保存样本。

## B1 Bernstein 残差界

原始 chart 向量固定一项为 ±1，其平方范数满足

    Dq = ||q_bar||², Dt = ||t_bar||²
    r = P / (Dq sqrt(Dt))
    P = bᵀ [t_bar]x R_tilde(q_bar) a

其中 R_tilde=Dq*R(q_bar/sqrt(Dq))，使用主方案 §10.4 中展开的二次旋转矩阵。先将五个 cell 区间仿射映射为 s∈[0,1]^5，构造 P 的幂基系数，次数固定为 (2,2,2,1,1)；再按张量积公式转换为 108 个 Bernstein 系数。凸包性质给出 P∈[P_min,P_max]。令 dist0=0 若区间跨过零，否则取离零较近端点的绝对值，则

    Dq_max = 1 + sum_j max(l_j²,u_j²)  # 旋转自由维
    Dt_max = 1 + sum_j max(l_j²,u_j²)  # 平移自由维
    a_B1 = dist0 / (Dq_max sqrt(Dt_max))
    z2_lower_B1 = a_B1² / v_max

v_max 与 B0 使用同一方差上界。逐观测合并用 max(a_B0,a_B1)²/v_max。子盒的 Bernstein 张量可以沿最长边用 de Casteljau 二分；当前实现还会从子盒端点独立重建系数，交叉比较两条路径。

源码位于 dualstar.search.b1。幂系数、Bernstein 变换和 de Casteljau 均使用 float64，未向外舍入；因此即使实数公式成立，这份实现仍然只是数值原型，绝不能据此剪枝或发放 interval_certified。有限姿态抽样只能找出反例或检查数值一致性，不能证明整盒包含关系。

2026-11-18 的人工输入和 3 个预登记 dev 场景检查了 672 个 cell、5,376 个姿态样本。独立 SciPy 旋转/叉积路径、端点重建和整数 assignment DP 均在预登记容差内通过；零宽 cell 的最负相对 slack 约 -3.02e-15，非零宽 cell 没有负 slack。结果及哈希见 reports/tca_components_validation_20261118.json 和 reports/tca_b1_tightness_20261118.csv。这些结果不是区间有效性或搜索效率证明。

## 整数分配

普通分配最小化 Σ_i c_lower[i,π(i)]。排除 incumbent 时，每个不同双射至少缺少一条 incumbent 边，因此竞争分配等于 N 次各删一条 incumbent 边的最小分配值之最小值。禁边用结构删除，不用大数 sentinel；无完整双射返回 infeasible 结构状态。

将每个非负有限浮点值按其精确二进制表示做向下量化：k_ij=floor(2^32*c_ij)。实现不能先做可能向上舍入的浮点乘法再 floor，需用 `as_integer_ratio()` 的整数分子/分母计算。生产分配采用任意精度整数 Hungarian；独立核验使用位掩码动态规划。Hungarian 的原/对偶目标、允许边对偶不等式和选中边等式均用整数复核。

等成本解采用字典序最小的映射元组，次级整数 place value 编码严格小于一个主成本单位；返回的映射再以未扰动主成本和对偶证书复核。

整数最小和除以 2^32 得到对已给定浮点边矩阵的下界，量化损失严格小于 N/2^32。若转回 float，采用可核对的向下取整表示。这个整数步骤不能弥补上游 B0 浮点误差，也不能把数值几何包络升级成 interval_certified。

## 验收与缺口

测试包括任意四元数与平移方向的编码/解码、极点与 chart 交界、二分覆盖、cell 内 E 扰动、B0/B1 逐边代价独立核对、幂基与 Bernstein 评估、五维 de Casteljau 与端点重建、不同噪声/方差 floor、整数 Hungarian 与穷举/DP 对照、禁边竞争恒等式、无合法双射、并列映射、大整数及精确向下量化。

数值探索器和端点覆盖核验器位于 `dualstar.search.coverage`。它保存 24 个 root 的 active/unresolved/split 树、每个 cell 的 B0/B1 正下界边数、普通分配值、checkpoint 和覆盖前沿；resume 会校验 scene/input/task/source/bound 语义、节点内容、已发布账本与上次 summary 哈希。审计入口在恢复后从公开输入重新构造每个已计算 cell 的 bound，并用 evaluator 独立 DP 重放普通 assignment。数值下界只影响队列次序，不剪枝任何 cell；达到宽度或预算时保留 active/unresolved。它不是主 CLI 的候选搜索器，也没有 incumbent 或竞争下界。

2026-11-18 的覆盖诊断在 1 个人工输入和 3 个预登记 dev 父场景各执行 40→64 节点的恢复，核对了 4 个完整树、256 个节点重放、24 个 root 和 20 次二分/场景，最后每场景有 44 个 active cell、0 proven、0 pruned。结果见 `reports/tca_coverage_validation_20261118.json` 和 `reports/20261118_tca_coverage_v2_registration.json`。这是账本与恢复协议验证，不能说明下界已证明、姿态域已搜索闭合或算法有效。

## 单 cell 有理区间重放

`dualstar.evaluation.exact_bound_replay` 不导入 solver/search、几何矩阵实现或 v3 reader；只依赖标准库和 evaluator 的独立 bitmask DP。它从原始公开 JSONL 的 binary64 值、cell 端点和 v_floor 重新开始，针对实数定义的 `objective_v1` 建立保守下界：

1. 将每个原始 bearing 分量与 cell 端点按精确二进制表示转成 Fraction，按实数范数重新归一化。对非负有理数 x，用整数 `isqrt(floor(x * 2^(2p)))` 产生 dyadic 平方根包络；默认 p=192，完美平方保留相等端点。每次区间乘加、除法和系数运算均使用有理数端点，倒数的下端不严格大于 0 时拒绝。
2. 从 quaternion 向量恒等式 `R_tilde=(w²-v·v)I+2vvᵀ+2w[v]x` 重建 cell 单位盒上的幂系数，精确应用张量 Bernstein 变换。bearing 归一化不确定性贯穿系数区间；P_min 取全部系数下端的最小值，P_max 取全部上端的最大值。对 Dq_max、sqrt(Dt_max) 的上端相除，得到残差绝对值下端。
3. 在有理中点重建中心 E 的区间。eta 使用 `min(2,2*sqrt(sum(h_R²))+sqrt(sum(h_t²)))` 的上端。中心残差区间到零的距离给出 B0；切平面梯度平方使用 `||Eᵀb||²-r²` 与 `||Ea||²-r²` 的保守上端，再加 eta、封顶 1，得到方差上界，最后与 v_floor 取最大。大盒 eta=2 时使用合法的全局梯度上界 1。
4. 逐观测取 B0/B1 残差下端的最大值，平方后除以方差上界；先精确累加全部 K 个历元，再按 2^32 向下量化每条边。用独立 DP 求普通分配和显式排除 incumbent 的竞争分配。输出保留 B0/B1/combined 整数矩阵、完整 cell、input hash、incumbent/version、精度、scale 和 v_floor 的精确有理表示。

输入规范、零宽 cell、24 chart 边界、非零宽盒角点、gradient=0、方差 floor 起作用及 K 求和后量化由精确有理 Hamilton/objective oracle 交叉验证，不以浮点容差作为这些断言的依据。脚本 `scripts/audit_tca_exact_bounds.py` 按预登记 cell hash 和冻结 route checkpoint/ledger/summary 校验来源，不接受浮点边界缓存作为安全下界。

本轮人工与三个既有 dev 各一个预登记 cell 的重放全部通过，四个局部竞争下界均为正。证据为 `runs/20261118_tca_exact_cell_v1/audit.json`。这里只完成 cell 下界，不包含可行 pose 上界、正深度、全部 leaf 和 24-root 覆盖的精确重放；输出固定 `interval_certified=false`、`coverage_closed=false`、`confirmed_match=false`、`pruning=false`。完整场景 verifier 和正式区间确认仍待后续验收。

## 候选精确上界与有向深度

`dualstar.evaluation.exact_candidate_replay` 从原始公开 JSONL 重读 bearing 和显式 ID；候选映射必须是完整双射。冻结的浮点矩阵 R 只用于提出 binary64 四元数 `q_bar`，重放针对 `q_bar/||q_bar||` 定义的精确 SO(3) 点；平移同样针对 `t_bar/||t_bar||`。这避免把近似正交矩阵误作精确旋转。对原始 bearing `A,B` 记 `alpha=A·A`、`beta=B·B`、`u=R A`、`T=t_bar`、`d=T·T`，则 `E a=(T×u)/sqrt(alpha*d)`，`E^T b=R^T(B×T)/sqrt(beta*d)`。残差平方、两个单位球切平面梯度平方和每条 objective_v1 代价均为精确有理数；每项在 192 位 dyadic 网格上向上取整，再求和，得到 J 的封闭上界。输出同时保存精确分数端点和向外转换的 binary64 端点。

正深度独立求两列最小二乘系统 `[R a,-b] lambda=-t`。令 `c=u·B`、`D=alpha*beta-c²`，则视差 `sin²=D/(alpha*beta)`，

```text
lambda_A = sqrt(alpha/d) * (c*(B·T) - beta*(u·T)) / D
lambda_B = sqrt(beta/d) * (alpha*(B·T) - c*(u·T)) / D
```

平方根用整数有理包络，深度区间下端必须严格大于冻结的 `1e-9` margin。视差不大于 `1e-10` 或深度区间跨过 margin 时不判为失败映射；深度改用 384 位重试，仍不明确则为 `NUMERICAL_UNCERTAIN`。负深度明确失败。rank/condition 阈值尚未冻结，单候选重放也不推出身份确认或全局证书。

2026-11-18 的预登记 v2 对同一人工输入及三个既有 dev 输入的最终 route incumbent 完成 4 个精确重放、52 对历元射线复核，全部 objective 上界和严格正深度通过，记录见 `runs/20261118_tca_exact_candidate_v2/audit.json`。其中使用从冻结 R 提出的精确归一化姿态；路线中的 `upper_J` 只作为浮点诊断值，不作为被证明的上界。该结果仅是可行上界证据；数值全域竞争下界仍为 0，coverage 未闭合，仍禁止剪枝和确认。

## 全覆盖结构与当前前沿精确重放

`dualstar.evaluation.exact_coverage_replay` 独立读取冻结 checkpoint、公开 cell/candidate 账本和全部归档 epoch。它不导入 search 或 solver：从固定的 4×3×2 个 root 出发，将 binary64 端点转为精确有理数，逐次重建最长边二分，要求两个闭子盒恰好覆盖父盒、端点完全相等且深度/chart/parent 一致；节点必须全部可达，不能存在缺失、重复引用或孤立节点。current 与 archived 树分别绑定其 incumbent 版本，事件链、候选映射和归档顺序需要一致。历史 float64 bound 不成为精确下界；未评估盒必须保持 active 且其通用下界为零。

当前前沿的每个叶盒执行一次独立有理下界检查。加速路径在全部 32 个顶点用任意精度整数计算 raw `P=B·(T×R_tilde A)`。bearing、q、t 的归一化因子均严格为正，因此 raw P 的符号与实数残差符号相同。若一条边在每个历元都有非严格异号顶点，则其 Bernstein 凸包含零，B1 为零；连续性给出盒内零点，同一已验证 eta 的 Lipschitz 包络也使 B0 为零。只有由这些零边组成、并且不同于 incumbent 的完整分配存在，才可断言此盒 B0/B1 组合的竞争松弛下界恰为零。见证保存每历元的角点索引和整数 P 值；它不证明同一个 pose 同时实现所有零残差，也不宣称见证映射是完整矩阵上的字典序最优者。

不能用上述角点证出零的叶盒，回退到冻结的 `replay_cell_lower_bound`，完整重建 108 系数的 Bernstein 包络、B0 方差、K 历元求和和整数 DP。全域竞争下界取当前全部覆盖叶盒的下界最小值；历史 epoch 只做结构与版本核验，不能与当前 incumbent 的竞争下界混用。候选上界复用按哈希绑定的 exact-candidate-v2 证据。

入口 `scripts/audit_tca_exact_coverage.py` 要求先 `--prepare-registration`，冻结源码、测试、原始公开输入哈希、四份 route 产物、每个旧 epoch 和候选证据哈希后，才执行全叶盒审计。任一来源不一致、结构错误或叶盒缺失使审计失败。结构完整和精确下界可复算不等于竞争间隔闭合；输出仍保留 `interval_certified=false`、`coverage_closed=false`、`confirmed_match=false`、`pruning=false`。

首个预登记审计 `runs/20261118_tca_exact_coverage_v1/audit.json` 已通过：4 棵当前树、13 棵旧树共 10,648 个节点；当前 3,715 个叶盒全部重放，3,636 个角点零见证、79 个完整有理回退，63 个局部竞争下界为正。N7/K2 的 1 个先前未评估 leaf 补算为正，因此该场景正 leaf 为 10 个而非数值阶段已评估的 9 个。四例全域竞争下界仍恰为 0。该次独立审计耗时 132.88 秒，应单列在数值搜索耗时之外。

## 局部秩、条件数与质量门控

`dualstar.evaluation.quality_replay` 从公开 JSONL 和固定 `q_bar,t_bar,pi` 重算，不使用求解器的残差或雅可比。以左乘旋转微扰 `R(delta)=Exp([delta]x)R` 的三个轴和单位平移球面上两个正交单位切向量作为五个参数。选 `|t_i|` 最小的坐标轴，将其在平移切平面内投影后归一化为 `e1`，再取 `e2=t×e1`。雅可比行对应每个历元、每个显式映射射线对，求白化残差 `z=r/sqrt(max(v_floor,V))` 的导数。`V` 是 bearing 切平面梯度传播的不确定度；用原始输入的精确有理式判定 floor 分支。`V>v_floor` 时

```text
dz = dr/sqrt(V) - r*dV/(2*V*sqrt(V))
```

`V<v_floor` 时只有第一项，分母为 `sqrt(v_floor)`；相等时保守返回 `NUMERICAL_UNCERTAIN`，不选择有利导数。归一化与雅可比的每一步均作向外 dyadic 舍入，192 位未能给出所需证明时可提高到 384 位。

从雅可比区间构造 `G=J_z^T J_z`。浮点特征分解只提出矩阵 `Q`，将其 binary64 分量转为精确有理数；区间 Gershgorin 分别给出 `Q^T Q` 的谱界 `[q_lo,q_hi]` 和 `Q^T G Q` 的谱界 `[g_lo,g_hi]`。验证 `q_lo>0` 后，由 Rayleigh 商得到 `lambda_min(G)>=max(0,g_lo/q_hi)`、`lambda_max(G)<=max(0,g_hi/q_lo)`。开方形成奇异值安全端点；下端严格为正才证明秩 5，最大/最小安全谱界之比开方给出条件数上界。`condition_upper_enclosure` 包络的是该上界，普通浮点 SVD 仅作为对照。每对射线的深度矩阵 `[R a,-b]` 使用候选精确回放已有的 `sin²(theta)`，由 `(1+sqrt(1-sin²(theta)))/sqrt(sin²(theta))` 包络其条件数，取全部射线对上端的最大值。

三个门控分别比较 `sigma_min_lower > min_pose_singular_value`、`pose_condition_upper <= max_pose_condition`、`depth_condition_upper <= max_depth_condition`。任一阈值未提供时状态为 `QUALITY_THRESHOLDS_UNFROZEN`；包络不能证明全部比较成立时为 `QUALITY_NOT_PROVED`。此结果既不据局部满秩排除其他双射，也不把未证质量门控解释为映射不可行；输入运动判据及校准确认另行验收。`scripts/audit_tca_quality.py` 冻结三个阈值为空，哈希绑定既有候选和覆盖证据。首次四例、52 对射线的回放与原候选精确结果逐项一致，四例均证明局部秩 5，未改变全域竞争界或确认状态。

## 隔离 worker、资源终止和计时口径

`scripts/run_tca_supervised.py` 对单场景启动独立的搜索和核验子进程。默认以 `bwrap --unshare-all` 隔离：系统运行环境和项目源码只读，只挂载一个公开输入、工作配置及本阶段可写输出；核验另以只读方式挂载搜索结果。原项目根、任务名册及数据私有目录不可见，worker 网络隔离。缺少隔离程序时拒绝运行；显式协议模式仅作调试，记录为 `same_account_protocol_only`。

搜索子进程在核验预留开始前结束。核验重读公开输入和搜索产物，验证 checkpoint、所有 epoch 及当前前沿，独立重算候选上界/正深度、局部质量及每个当前叶盒竞争下界。只有两阶段正常结束且产物绑定和正深度通过，才可发布 `candidate_match`，仍无剪枝或确认。端到端用 `time.monotonic()` 从入口到 `terminal.json` 完成写入，含加载、子进程启动、搜索、核验、清理与终态写入；`receipt.json` 记录观测值及终态哈希，若此时超预算则回执降为 `undetermined/TIMEOUT`。计时不含 Python 启动至脚本入口的短间隔、回执文件自身写入与 stdout 打印。终态的原子替换并不承诺掉电持久性。恢复只核对并返回已有回执；未完成产物不被当作续跑入口。

父进程以 psutil 默认 20 ms 间隔采样自身、worker 及发现的后代 RSS，超限或超时时清理整组和已发现后代并保存终态。记录采样间隔实测值和子进程回收结果。当前 cgroup 只探测，未启用内核 RSS 限制；采样可能漏过短峰，逐进程求和会重复计入共享页，发送终止信号后回收也可能使实际结束时间超过预算。历史 G0 runner 的父进程验证和最终写盘未按这个口径验收，历史结果仍保留原口径。

v2 也检查搜索 worker 自己报告的内存、时间上限和终止原因。两阶段隔离记录须绑定同一公开输入，独立复算的正深度与候选映射须一致。恢复同时核对终态、回执、worker 状态和核验产物之间的关系；产物哈希一致但终态语义无效时拒绝返回缓存结果。

## 深度可达性诊断

`scripts/audit_tca_depth.py` 在运行前固定四个既有公开输入、源码、测试、三档最小半宽和每例资源预算。每档独立运行，禁止恢复追加预算。全域结果使用当前覆盖前沿的最小精确竞争下界；局部路径只沿冻结候选的 binary64 四元数/平移分量精确有理比值定位，在边界处选左子盒，不使用生成真值，也不作为搜索种子。五维最长边二分需要深度 40/50/60 才能分别达到 `2^-8/2^-10/2^-12` 的最大半宽；必须报告实际深度和未达到阈值的事实。

逐深度的零边比例来自已评估数值节点，不作为形式证书。精确前沿使用完整有理求界时，统计向下量化为零的边；使用快速角点零见证时只统计已证明为零的边，因此全域汇总给出零边比例下界。局部细盒的正竞争界不推出全域正间隔。单例 API 计时含搜索、子进程启动、核验和终态发布；批驱动导入、局部有理试算及汇总分别计费，不伪装为冷启动或整批总时间。
