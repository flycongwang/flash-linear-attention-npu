# RecurrentKda 设计方案

方案设计规则版本：V2（本轮涉及的 A5 路径）。接口约束见 [api.md](api.md)。

## 1. 背景

KDA recurrent 用于小步长 decode/MTP 场景，按 token 顺序更新 KDA 状态并生成输出。上游常用 API 支持
raw gate、`A_log/dt_bias/lower_bound/safe_gate`、`beta sigmoid` 和两种 state 布局。该实现的目标
是在一个 KDA 独立算子中完成这些语义，避免把 gate 预处理拆成 `KdaGateCumsum + recurrent` 两段公共实现，也不复用
GDN recurrent 的函数接口。

## 2. 目标与非目标

### 2.1 目标

- 提供 Ascend C 实现类型的 `recurrent_kda`，覆盖 `fla_npu.ops.ascendc`、aclnn 和 `<<<>>>` 入口；legacy 通路不属于支持范围。
- 对齐常用上游 API：`raw gate`、`A_log`、`dt_bias`、`lower_bound`、`safe_gate`、`beta sigmoid`、`allow_neg_eigval`。
- 支持 `BSND` 和 `TND`，支持 device `cu_seqlens` 变长序列、容量化 state pool 和 speculative slot 索引。
- 保持 KDA recurrent 与 GDN recurrent 接口解耦。

### 2.2 非目标

- 不提供内部 state 矩阵任意转置或步长采样的低性能 gather/scatter 路径。
- 不支持把 `KdaGateCumsum` 的输出流水作为公开前置步骤。
- A2/A3 通过第 17 节的时间窗口支持长序列；保持逐 token recurrent 公式和 AIV-only 路径。A5 仍限制每段长度 <=8。

## 3. 能力边界

实现类型：`ascendc`

支持范围以当前公共接口和实现约束为准，Shape 符号引用 [KDA 模型符号表](../../README.md#model-shape-symbols)。

| 维度 | 支持范围 |
| --- | --- |
| SOC | `ascend910b`、`ascend910_93`、`ascend950` |
| Layout | `BSND`、`TND` |
| Q/K/V dtype | BF16 |
| K/V | `K=128,V=128` 或 `K=128,V=256` |
| Heads | `1<=H_k,H_v<=256`，且 `H_v % H_k == 0` |
| Gate/Beta dtype | FP32/BF16/FP16，kernel 在 UB 中转为 FP32 计算 |
| State dtype | FP32/BF16 |
| Gate 模式 | 预计算 step log gate；kernel 内 raw gate |
| State layout | V-first `[state_capacity,H_v,V,K]`；K-first `[state_capacity,H_v,K,V]` |

## 4. 数学与接口语义

若 use_qk_l2norm_in_kernel=True，A2/A3 对每个 token/head 的 q/k 在最后一维
按 FP32 计算 x / sqrt(sum(x*x) + 1e-6)，随后仅 q 乘以 scale。
A5 保持现有无 epsilon 的实现。
关闭该属性时不执行归一化。

`use_gate_in_kernel=false` 时，`g` 已经是 step log gate。`use_gate_in_kernel=true` 时，kernel 内转换 raw gate：

```text
gate = -exp(A_log) * softplus(g + dt_bias)                 # safe_gate=False
gate = lower_bound * sigmoid(exp(A_log) * (g + dt_bias))   # safe_gate=True
```

`use_beta_sigmoid_in_kernel=true` 时：

```text
beta = sigmoid(beta)
if allow_neg_eigval:
    beta = 2 * beta
```

每个 token 的 recurrent 更新为：

```text
S = exp(gate_t) * S
delta = beta_t * (v_t - S @ k_t)
S = S + outer(delta, k_t)
o_t = S @ q_t
```

`H_v % H_k == 0`，每个 value head 通过 `floor(h_v / (H_v / H_k))` 映射到一个 query/key head。

## 5. 整体架构

- `op_host/op_api/aclnn_recurrent_kda.cpp`：校验 dtype、layout、shape、可选输入组合；不读取 device metadata 的值；
  对规则非连续 Q/K/V 保留 stride/storage offset，已验证布局回退连续化，token/head 置换或
  正 stride 重叠 descriptor 明确拒绝；非连续 state 以
  `CreateView` 保留真实存储信息；创建 L0 executor。
- `op_host/recurrent_kda_tiling.cpp`：读取 Q/K/V 与输入/输出 state stride、shape、属性和可选输入存在性，
  填充 `RecurrentKdaTilingData`，计算 block dim 与 UB 切分。
- `op_kernel/recurrent_kda.cpp`：单个 AIV kernel 完成 q/k normalize、raw gate 转换、state decay、delta 更新、输出和最终状态写回。
- `torch_custom/fla_npu/csrc/src/stable_recurrent_kda.cpp` + `fla_npu/ops/ascendc/_stable.py`：提供解耦的 Python 入口（Stable-ABI 适配层），不注册 legacy `torch.ops.npu`；纯 ctypes 执行后端及回退已删除。
- legacy `torch.ops.npu.npu_recurrent_kda` 不属于当前支持范围，不作为公共接口维护。

## 6. Tiling 设计

### 6.1 任务划分

Tiling 按逻辑序列和 value head 拆分任务。提供 `cu_seqlens` 时，`seq_num=len(cu_seqlens)-1`，使用与
fla-org 一致的累计边界语义，第 `i` 条序列范围为 `[cu_seqlens[i], cu_seqlens[i+1])`；未提供时，
BSND 按 batch 行划分序列，TND 视为一条序列。接口面向 decode / MTP 短序列：每个相邻 offset
的差值表示 varlen 每段长度；A2/A3 不再限制为 8，A5 每段与 dense 单序列仍须 <=8。提供 cu_seqlens 时，末项表示有效 token 数，可小于图捕获的
token capacity。

### 6.2 Tiling Data

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `vectorCoreNum` | `uint32_t` | 使用的 AIV core 数 |
| `ubCalSize` | `uint32_t` | 平台 UB 预算上限 |
| `ubRestBytes` | `uint32_t` | A2/A3 命名 scratch 实际字节数；A5 保持原剩余预算语义 |
| `t` / `seqLen` | `uint32_t` | token 总数与输入物理序列轴长度 |
| `nk` / `dk` | `uint32_t` | query/key head 数与 K 维 |
| `nv` / `dv` | `uint32_t` | value head 数与 V 维 |
| `sBlockNum` / `b` | `uint32_t` | state pool 容量与逻辑序列数 |
| `ssmStateStride` | `uint32_t` | 二维 speculative state 索引的行 stride；packed 一维索引时为 0 |
| `query/key/value TokenStride` | `uint64_t` | Q/K/V 相邻逻辑 token 的元素 stride |
| `query/key/value HeadStride` | `uint64_t` | Q/K/V 相邻 head 的元素 stride |
| `vStep` | `uint32_t` | 单次处理的 V 方向步长 |
| `stateOutBufferNum` / `attnOutBufferNum` | `uint32_t` | UB ring buffer 数 |
| `scale` / `lowerBound` | `float` | query scale 与 safe gate 下界 |
| `layout` | `uint32_t` | BSND/TND 编码 |
| `has*` | `uint32_t` | 可选输入存在性 |
| `use*` / `safeGate` / `stateVFirst` | `uint32_t` | 属性分支 |

### 6.3 模板化方案与 tiling key

当前 kernel 通过 `REGISTER_TILING_DEFAULT(RecurrentKdaTilingData)` 使用默认 tiling data，不引入额外 tiling key。
dtype 固定为 BF16 QKV，state dtype 由编译宏 `DTYPE_INITIAL_STATE` 实例化；layout、gate/beta 分支和可选输入存在性由
tiling data 驱动，避免把 runtime shape 组合扩张到 tiling key。

## 7. Kernel 设计

### 7.1 计算流程

1. 解析当前任务对应的逻辑序列、value head、query/key head 和状态槽。
2. 加载初始状态到 UB 工作区；Python 仅在非原位模式下允许 `initial_state=None`，并预先创建全零状态。
3. 按 Q/K/V 各自 token/head stride 计算 GM 首地址并二维搬运到紧凑 UB；随后按属性执行 q/k
   normalize、raw gate 转换和 beta sigmoid。
4. 对状态做 gate decay，计算 `S @ k`、delta 和 outer 更新。
5. 计算 `S @ q` 写回 `out`，并把状态原位写回命中的 state pool 槽。

### 7.2 内存规划

| 内存层级 | Buffer | 生命周期 | 用途 |
| --- | --- | --- | --- |
| GM | 输入/输出 tensor | kernel 全程 | q/k/v/g/beta/state/out 与 device metadata |
| GM | workspace | kernel 调用期间 | 无算法专用 GM 中转；按标准运行时预留 16 MiB system workspace |
| UB | state 工作区 | 单任务内复用 | 保存 `[V,K]` 局部状态片段 |
| UB | q/k/v/g/beta 临时区 | 单 head 内复用 | normalize、gate、beta 与输出计算 |

### 7.3 流水与同步

算子为 AIV-only recurrent 小步长 kernel，单任务内部按 token 串行维护状态依赖。调用侧保证不同活跃序列不共享写槽，
任务分配保证每个 `(seq/value head)` 的输出区域独立。`--cce-auto-sync=off` 保持不变，UB 复用由本 kernel 内顺序和
必要的 vector pipe barrier 维护，不依赖 GDN recurrent 的同步协议。

### 7.4 边界处理

- 提供 `cu_seqlens` 时，首项必须为 0，offset 必须单调不减，末项为有效 token 数且不得超过输入 token
  capacity。host 只检查 rank/dtype，device kernel 校验值。
- 相邻 offset 相等时表示空序列；该序列不产生 token 输出，也不读取 `ssm_state_indices/num_accepted_tokens` 或 state。
- 末项小于 capacity 时，仅 `[0,cu_seqlens[-1])` 的有效输出和 state side effect 有定义；padding tail 输出不作保证。
- 一维 `ssm_state_indices` 按 packed token 偏移读取；二维索引按 `[seq_idx,step]` 读取，第二维必须覆盖对应序列长度。
- `num_accepted_tokens` 只在提供 `ssm_state_indices` 时有效，用于定位 MTP decode 的初始状态槽。

## 8. 平台设计

| 平台 | SOC | 实现策略 | 分支差异 |
| --- | --- | --- | --- |
| A2 | `ascend910b` | 公共 AIV kernel | 无 |
| A3 | `ascend910_93` | 公共 AIV kernel | 无 |
| A5 | `ascend950` | arch35 特化 AIV kernel | RegBase/DataCopy 路径，并对 `K=128` 使用融合归约实现 |

## 9. 精度设计

Q/K/V 公开输入为 BF16，gate/beta 保持 FP32/BF16/FP16 输入 dtype，并在 kernel 的 UB 中转为 FP32 计算。state 可为 FP32 或 BF16；推荐 FP32 状态以降低小步长多 token 更新中的累计误差。

## 10. 性能设计

目标场景是 decode/MTP recurrent 小步长，主要瓶颈是状态矩阵读写和每 token 的 `S @ k`、`outer(delta,k)`、`S @ q`。
当前实现已使用输入/输出双缓冲，并在 arch35 的 `K=128` 路径采用融合归约和 repeat DataCopy；后续优化仍应以
状态搬运、向量流水和同步开销为重点。

### A5 批量归一化

每个 AIV 独立处理一个序列的一个 value head，工作总数为 seqNum × HV。
以单序列 HV=96、56 个可用 AIV 为例，第一轮 56 个任务，第二轮 40 个，
按核数步进，不跨核合并归约。Q/K 的 FP32 平方按连续 64 列分成两半，
先对应相加再做向量归约。复用状态工作区时，必须在首个状态片出队之前读完平方。
批量候选只合并多行归约的调度和 V→S 等待，保持逐行开方、条件倒数和 Q 缩放顺序。
空序列跳过，归一化关闭时不读范数。候选默认关闭，评审和实测见开发期验证记录。

- `FLA_RKDA_BATCH_NORM=1` 仅选择 A5 K=128 的内核归一化实验。其他值和未设置保持原路径。
  由测试进程启动前设置，进程结束后失效。私有 tiling 的 `useQkL2norm` 编码为 0 关闭、1 逐行、2 批量，
  沿用原字段宽度及全部偏移。A2/A3 不发出 2。不能将该实验的 host 与旧 kernel 混用。
- GVA 映射与状态所有权不变。
  在 Q/K cast 完成后、首片状态出队前，令 S=vStep、L=有效段长。S≥8，1≤L≤8。
  以 tmpBuff 首字节为 0，FP32 Q/K 范数分别占 [0,4L)、[4S,4S+4L)，对应 delta 和 attn。
  stateInUb 切片内 [0,512L) 依次存 Q/K 平方，容量 512S 字节。预取只写独立 stateInQueue。
  无新增 UB、GM、workspace、事件或计算阶段。
- 两次 Mul → ReduceSum128 → Sqrt 之间以 PIPE_V 串行复用平方区，然后一次 V_S 保护全部
  GetValue，沿用 norm>0 分支与标量倒数，最后单独乘 scale。FP32 平方溢出、下溢和零行
  行为与基线保持一致。保留 A5 原有无 epsilon 语义，CPU 标杆另加 1e-6，极小量必须单独核对。

选择批量归约而保留标量倒数，避免 FMA 或把 scale 合并进倒数导致舍入顺序变化。
对于 L=8，每任务 Mul、ReduceSumDispatch、Sqrt 各由 16 次调用降至 2 次，
范数同步从 16 次降至 1 次。平方运算量、GM 流量和状态递推次数不变。
短段可能受额外调度开销影响，测试应单列 L=1。由 aclnn tiling 在 DoOpTiling 选择，
直接启动沿用 0/1。开关和原有归约开关相互独立。

### A5 单槽状态写回

每个 V 片在 UB 中以 FP32 逐 token 更新，下一步始终读取 stateInUb。
没有 ssm_state_indices 时，同一序列的所有 token 都写 batchIdx 槽，只有最后一步对外可见。
因此在仍需写状态时只为末步分配、转换、入队和写出状态，注意力保持逐步写出。
带索引时仍逐步保存所有槽，包含重复槽和 speculative 模式。空序列不启动任务。
stateOutQueue 深度 1 时立即出队，深度 2 时仍由片尾排空最后一项。
不改变状态预取、转置、输入输出别名、队列容量或 BF16 舍入点。

每个有效序列每头的状态读为 K×V 个元素。无索引且需保存时，写从 L×K×V 减为 K×V，
L 为段长。Case A 的 96 头 FP32 状态写请求从 48 MiB 减至 6 MiB。
L=1 和有索引时写请求不变。无状态输出且非原位时仍为零次写。
不改变 K 维归约顺序、token 依赖或已有 NaN/Inf 行为。

### A5 低并发 V 切分

aclnn tiling 在 UB 规划完成后计算 N=seqNum×HV。满足 K=128、V=128/256 且
V 输入源行间隔能用 uint32 字节表示时，按平台可用 AIV 数选择 P=4、2、1 中满足
P×N 不超过核数的最大值。若 N 已超出核数则保持原 grid-stride。P>1 时以
blockDim=P×N 表达分片数，无新 tiling 字段。常规直调继续使用原核数。
启动前设置 FLA_RKDA_V_SPLIT=0 可禁用分片，未设置或 1 启用，其他值禁用。
仅 A5 aclnn host 读取，和归一化开关独立，使用新进程切换。

- 物理核 p 处理任务 floor(p/P)，片号 p%P，宽 W=V/P，首列 c=(p%P)×W。
  P>1 时每核最多一个任务，逻辑序列、GVA 与空段规则不变。每个片独立沿 T 递推，
  完整读取 Q/K、gate、beta 和元数据。以 56 AIV 为例，A 仍为 96 任务两轮，
  B/C/D 分别从 8/6/2 个任务变为 32/24/8 个单轮任务。
- 每行 V 读从原始 token/head 偏移加 c 开始，长度 W，UB 行距 W。
  attention 写起点为 (token×HV+hv)×V+c。状态读写在原 slot/head 基址上分别
  增加 (c+片内偏移)×strideV，V-first 用 stride2，K-first 用 stride3。
  状态行跨度保持原值。最窄 32 列，满足 16 行转置和 32 B 搬运对齐。
- Q/K/门控区与队列深度保持原规划。vStep 取原值和 W 的较小值，UB 中 V 输入队列
  与 FP32 V 工作区按 W 分配，状态区及队列随步长缩小，tmpBuff 预算不变。
  vStep≥8，归一化与 gate 临时区仍可覆盖 8 行。状态预取与队列释放按本片闭合。
  无新增事件、跨核依赖或 workspace。归约均覆盖完整 K，不改变舍入点。
- V、状态和 attention 总有效字节不变。每多一片重复读取 L×K×4 字节 Q/K
  和 L×(K×sizeof(g)+sizeof(beta)) 字节门控输入以及可选 A_log、dt_bias 和索引。
  P 上限取 4 以约束重复读，实际取舍待测。

## 11. 测试设计

测试工程作为本地开发资产保留，不纳入版本控制，远程仓库文档不依赖其目录结构。本地验收矩阵覆盖：

- BSND raw gate + unsafe gate + beta sigmoid。
- BSND safe gate + `allow_neg_eigval`。
- TND 预计算 log gate + 空 initial_state。
- Kimi/KDA 关键泛化 shape：GVA head 映射、`K=128,V=128` dense raw gate、`K=128,V=256` TND safe gate。
- Kimi K3 TP16：本地 head 数 6、`K=V=128`、BF16 Q/K/V、raw+safe gate、TND packed decode/MTP 1-8；
  覆盖 `[0,1,4,4,5]` 非等长序列、二维 slot 索引、容量化 state pool、非连续槽更新和未命中槽保持不变。
- 空序列覆盖 `[0,1,1,4,4,8]`，确认重复 offset 对应的空序列不读取索引或 state。
- Kimi H96/D128 smoke：`H=H_v=96,K=V=128,safe_gate=True`，运行时生成非等距 `cu_seqlens`，
  覆盖 cu_seqlens 长度和值泛化。
- Kimi 完整长上下文 stress target：`T_total=12288,H=H_v=96,K=V=128,safe_gate=True` 作为本地 stress case，
  因当前单 kernel 计算量较大，不纳入默认通过矩阵。
- 非连续 state 覆盖 V-first/K-first、FP32/BF16、原位/非原位、slot pool guard 与未命中槽。
- 负向参数组合：长序列、`safe_gate` 与 raw gate 组合、内部矩阵非稠密 stride 与外层重叠 stride。

## 12. 验证修复记录

A2/A5 精度验证过程中修复以下问题：

- `scale/lower_bound` 的 aclnn 公开参数为 `double`，AICore attr 为 `float`；L0 加入显式 cast，避免 tiling 读取到错误标量。
- A5 tiling 对 `GetOriginShape()` 返回对象生命周期更敏感；tiling context 改为持有 shape 副本，避免 optional/required shape 指针悬挂。
- q/k L2 normalize 后从 UB 标量读取 norm 前补充 V->S 同步，避免 scalar 读到旧值导致 raw/safe gate case 精度偏差。

## 13. 已知限制与演进计划

- 当前仅支持 BF16 QKV。
- Q/K/V 直接非连续访问仅支持 feature 致密、head/token 不重叠的正 stride；BSND `B>1` 还要求
  batch 维可按 `T * tokenStride` 扁平化。已验证的 feature-gap、zero-stride、batch-gap view
  自动回退连续化；token/head 置换或正 stride 重叠 descriptor 明确拒绝。
- 当前 `K/V` 仅支持 `K=128,V=128` 或 `K=128,V=256`。
- A2/A3 内部时间窗口容量为 8，支持多窗口序列；A5 每段仍限制为 <=8。
- state 最后两维必须为行主序稠密矩阵；slot/head 维可有间隔但不得重叠。
- 显式 slot 模式要求所有活跃序列的写槽互不冲突，且 slot 值位于 state pool 容量范围内。
- 后续若扩展长序列或更多 dtype，需要同步更新 op_host 校验、tiling、kernel、本地测试 case 和 API 文档。