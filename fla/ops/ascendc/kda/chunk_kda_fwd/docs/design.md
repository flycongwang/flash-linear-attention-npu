# ChunkKdaFwd 设计

方案设计规则版本：V2（本轮涉及的 A5 路径）。接口约束见 [api.md](api.md)。

## 目标

1. 顶层接口对齐非 CP 的 FLA `chunk_kda_fwd`。
2. 不新增公开算子原型；A5 快路径复用既有 `ChunkKdaFwd` 原型和外层 kernel 入口。
3. A2/A3/A5 使用同一数学定义；A5 保留 regbase 双发射特化。
4. 输入 layout 与输出 layout 解耦。
5. FwdH 同时服务 KDA 与 GDN，并支持可选 scalar gate、key-wise gate 和 `state_v_first`。

## L2 调度

```text
raw g -> ChunkKdaFwd[
    gate cumsum -> Prepare/Post-WU -> FwdH -> Finalize
] -> attn_out
```

`aclnnChunkKdaFwd` 做公开 layout 的连续化和必要视图转换。A5 的 BF16、chunk=64、K=V=128
dense 对齐快路径保持单次物理 `ChunkKdaFwd` L0；A5 其他多 chunk 场景将同一个私有 L0 按
Gate/Prepare、Post-WU、FwdH、Finalize 四个阶段依次提交，使阶段间通过物理 launch 边界重置事件状态。
A2/A3 和单 chunk 场景仍使用单次物理 L0。阶段选择仅使用私有 `stage` 属性，不增加公开属性、
接口字段或独立算子原型。

## 阶段职责

### KdaGateCumsum

将 raw/已激活 gate 转为 FP32 chunk-local log2 累计值：

```text
gk = cumsum(gate) / ln(2)
```

该算子同时保留独立 L2 接口供 GDN2 调用，输入和输出固定为 BNSD/NTD。

### Prepare

只读取 `q/k/v/gk/beta` 及变长元数据，产生：

```text
Aqk, Akk, qg, qg_scaled, w_seed, u_seed
```

矩阵计算和三角求逆使用 FP32 累积；公开中间量在写回时转为 q dtype。

### Post-WU

只读取 `k/gk/w_seed/Akk/u_seed`，产生：

```text
w, u, kg, v_new_seed
```

`Akk` 的 head 循环按 `H_v` 执行，GQA 映射只在读取 q/k head 时换算，避免按 `H_k` 重复或漏算。

默认路径的变长尾块中 `w_seed` 与 `w` 可复用同一段 GM。两个 AIV 按 K 维列区间独占写回，并从高行向低行
处理，保证下三角计算依赖的源行在最后一次读取前不会被原位覆盖。`u_seed` 与 `u` 使用独立存储，
仍按行区间并行。

#### A5 Post-WU 尾块驻留

V1 key 2 的每个 (chunk, hv) 仍由一个工作组处理。按 head-major 顺序分配连续区间，
区间长度为 ceil(总任务数 / blockDim)。单 chunk、96 个 value head、28 个工作组时，
每个活跃组 4 个任务，最后 4 组无任务。尾块由 AIV 独占，AIC 不写 W/U。
实验路径将 W、U 同时按列二分，两个 AIV 各读完整的有效 Akk 子矩阵及本片所有种子行，
在 FP32 下计算 W = Akk @ W_seed、U = Akk @ U_seed。写回前所有本片源行已在 UB，
因此 W 原位覆盖不依赖另一片的进度。沿用原 launch 或 SyncAll 边界交给 FwdH。
默认关闭，满块、key 1、V2 三算子组合不受影响。

- `FLA_KDA_TAIL_WU=1` 在启动进程前设置，作用于 A5 key 2 的 Post-WU，私有 tiling
  末尾记录开关。退出进程即结束该次实验。其他值、未设置、非两路 AIV 均走旧路径。
- 对有效长度 1≤L<64，AIV i 独占 W/U 的
  [64i,64i+64) 列。输入种子和输出均为连续的 128 列行，按 64 列间隔搬运。
  Akk 只读，两侧各取一份。
- vecBuf 内以 KiB 为单位，FP32 的 Akk、W seed、U seed、W、U 各 16，
  分别占 [0,16)、[16,32)、[32,48)、[48,64)、[64,80)。16 位的 Akk、W、U
  分别占 [80,88)、[88,96)、[96,104)。[104,128) 空闲。16 位种子在转换完成后可复用为输出。
  不新增 UB、L1、L0 或 workspace。KG 处理在尾块写回完成后复用 vecBuf。
- MTE2→V 后转换到 FP32，单次 VF 广播系数，按 j 递增依次 Mul、Add，
  只消费有效行列，保留 FP16 限幅和 CAST_RINT。V→MTE3 后二维写回，MTE3→MTE2
  和 MTE3→V 后允许复用。AIC 仍跳过尾块，无新增跨核事件。

旧路径每尾块的两路 AIV 合计读 2L² 行半宽 W 和 L² 行全宽 U，
共 512L² 字节。驻留后读 2L 行半宽 W 和 2L 行半宽 U，共 512L 字节。
Akk 从三份有效 L×L 子矩阵变为两份 L×64 物理行，只有前 L 列参与乘加。
L=63 时种子请求由 2,032,128 字节减至 32,256 字节。
这里统计 GM 请求的有效载荷，未考虑缓存命中和总线对齐。
保留全部 j 项和原累加顺序，不用 Cube 改写尾块，避免改变舍入顺序和引入跨核写冲突。
`CopyScratchWAndFinalizeKg` 的计算与跨任务事件沿用原路径。

### FwdH state propagation

读取 `kg/w/u/gk` 和可选 `initial_state`，计算 chunk 间递推：

```text
v_new = u - w @ h_prev
h_next = exp2(gk_last) * h_prev + kg^T @ v_new
```

arch35 路径复用与 `ChunkGatedDeltaRuleFwdH` 相同的数学实现；其他场景在 `ChunkKdaFwd` 内嵌
共享 FwdH 实现。独立 GDN L0 原型继续保留给其他调用方，key-wise `gk` 固定使用 `exp2`。

#### A5 V1 稠密 FwdH 原位更新

仅用于 arch35、BF16、BT=64、K=V=128、无变长且整块的 useDenseFwdH 路径。
每个工作组按原顺序处理 (batch, hv)，AIV i 独占状态行 [64i,64i+64)。
以 B=1、T=1024、HV=96、28 个工作组为例，每头 16 个 chunk，4 轮中最后一轮有
12 个工作组。两个 AIV 每次各更新 64×128 个 FP32 元素。

- VF 在本核读取 state（UB [0,32) KiB）、direct（[48,80) KiB）和已经取指数的
  gate（从 128 KiB 起 256 B）。按行广播 gate，以偶奇列分成两组 64 元素。
  先读整行再写回 state，同一行之后没有其它旧值读者。direct 不再暂存更新结果。
- 计算仍依次执行 FP32 Mul、Add 和 Adds(+0)，保留原加零操作对负零的处理。
  不合并乘加，不更改 exp、BF16 转换、初态、H 快照、最终状态或异常值处理。
  VF 后保留 PIPE_V，再发 DIRECT_FREE。AIC 的 Fixpipe 必须收到两侧 FREE 才能
  复用 direct。跨核 ready/free、L1、L0、GM 和 workspace 均不变。
- 每个 AIV 每 chunk 省去一次 direct 写和一次回读，合计 64 KiB 的 UB 访问。
  每头每 chunk 两侧共减少 128 KiB，GM 字节不变。收益取决于状态更新在流水中的占比。
- aclnn host 通过私有 tiling 末尾的 inplaceDenseState 选路。进程启动前设置
  FLA_KDA_DENSE_STATE=0 可回退；未设置或 1 默认启用，其他值回退。
  和 L0C、变长切分及尾块开关独立。V2 与独立 GDN 不使用这个 VF。

#### A5 V1 FwdH 的 V 维切分

`FLA_KDA_FWDH_V_SPLIT=1` 可启用变长 BF16 专用阶段的 V 切分，要求 `BT=64`、`K=V=128`，
且 `2 × seqNum × H_v` 不超过可用 AIC 工作组数。每个 `(sequence, value_head)` 形成两条
独立任务，分别负责 `[0,64)` 和 `[64,128)`，各自保持原 chunk 顺序和组内 AIC/AIV 同步。
两路 Cube 计算的 N 为 64。两片共享读取 W、K 和 gate，中间 workspace 按物理核与流水槽分配。

`h`、`v_new` 和 initial/final state 的 GM 行跨度仍为 128。每个工作组搬运自身的 64 列，
包括第一个 chunk 的状态快照与空序列的最终状态。未启用时使用整列调度。V2、V1 dense 和独立
GDN 调用也使用整列调度。

### Finalize

只读取 `qg_scaled/Aqk/v_new/h`，计算：

```text
attn_out = qg_scaled @ h + Aqk @ v_new
```

kernel 内直接按 BSND/TND 写出 `attn_out`。供反向使用的中间量保持 BNSD/NTD。

## 状态布局

内部递推统一使用 `[...,K,V]`。`state_v_first=true` 时，L2 在进入 FwdH 前转置 initial state。
V2 组合的内部 `hCompute` 由共享 FwdH 原生写为 NT-first，Finalize 直接消费；
公开 `hOut` 同样为 NT-first，无需 chunk/head 转置。旧融合路径的 prepare/post_wu/FwdH/Finalize
也原生使用 NT-first，导出仅在 `state_v_first` 时转换末两维。`final_state` 按序列排列，与 FLA 顶层
输出一致。

## 重计算策略

L2 不理解 autograd 重计算策略。`final_state/gk/w/u/qg/kg/v_new/h` 是相互独立的
`OPTIONAL_OUTPUT`；非空指针表示导出，空指针表示不公开该结果。单 launch 路径为隐藏输出传递
固定 ABI 占位，并由 tiling 在 kernel workspace 中承接实际中间结果。A5 四段 launch 路径将
阶段间依赖的 `gk/w/u/qg/kg/v_new/h/final_state` 和私有 `qg_scaled/u_seed` 物化为 executor 内部张量，
使后续 launch 不依赖前一 launch 的 kernel workspace。公开输出存在时直接作为内部目标使用。

Python/legacy 包装层对齐 fla-org `chunk_kda_fwd` 提交
`0f0f0c97af39343855b43bbbaddcedfda5cb9d77`：

- `Aqk/Akk` 始终返回。
- `disable_recompute=false` 时不保留 `w/u/qg/kg/v_new`。
- `disable_recompute=true` 或 `return_intermediate_states=true` 时保留公开 `hOut`。
- `use_gate_in_kernel=false` 或 `disable_recompute=true` 时保留 `gk`。
- `final_state` 只在 `output_final_state=true` 时创建公开输出。

内部 `hCompute` 与公开 `hOut` 是两个生命周期：`hCompute` 是 FwdH 到 Finalize 的必需
NT-first 阶段结果；`hOut` 为空时，单 launch 路径由 kernel workspace 承接，四段路径由 executor
内部张量承接。`hOut` 非空时，L2 直接导出 NT-first 张量，仅在 V-first 时交换末两维。
该规则对齐非 CP 的低层 12 返回值接口；
第 12 项 `initial_state` 由 Python 层原对象透传。

反向 L2 norm 保存值（`q_hat/k_hat/q_rstd/k_rstd/beta_eff`）不进入上述 12 项返回值，而是
组合入口尾部的 5 个独立可选输出：调用方传入张量即导出、传空即不产出，同一次调用中两种
情形的计算结果逐位一致，只有是否落公开 GM 的区别。组合路径用 `ReuseOrAlloc` 直接复用
调用方张量承载 Prepare 的对应输出，不再额外分配；未传时仍按 Prepare 档位要求分配内部
张量，保证前向链（FwdH/Finalize）可用。对应的档位约束（`none/forward/recompute/save`）
与 `ChunkKdaFwdPrepare` 的 outputMask 一致，详见 `chunk_kda_fwd_prepare/docs/design.md`。

## 模板化方案与 tiling key

`ChunkKdaFwd` 只有一个外层 `op_kernel/chunk_kda_fwd.cpp` 入口和一个私有 L0 类型。A5 实现位于
`op_kernel/arch35/*.h`，host 侧 A5 模板选择位于 `op_host/arch35/*.h`。Prepare、Post-WU、
Finalize 的内部实现头与统一 kernel 入口同属 `chunk_kda_fwd/op_kernel/`，不存在对应的独立 L0
原型或 `.cpp` 入口。A5 四段路径只是用不同私有 `stage` 属性连续调用该入口。

- `tiling key=1`：非 chunk=64、K=V=128 场景的通用模板族。
- `tiling key=2`：chunk=64、K=V=128 模板族，包括 dense、tail 和 varlen。

两个 key 是同一 L0 的编译期场景变体，不是平台编号、独立算子或独立接口。A2/A3/A5
均生成两个 key；同一个 key 内再由编译架构选择根目录通用实现或 `arch35/` 实现。host 的
`SetTilingKey` 只检查 chunk、K、V，不检查 SoC。

在 arch35 上，key2 的 dense 对齐场景使用单 launch 融合流水和 arch35 FwdH。A5 多 chunk 的
tail/varlen 以及 key1 泛化场景使用四段 launch，并在 FwdH 阶段复用共享实现。其他架构在同一
key2 下使用其对应单 launch 实现。tiling key 和私有 `stage` 均不改变公开算子原型、输出契约
或数学定义。

## 性能设计

- Prepare 的右矩阵在 L1 驻留，避免 K/K^T 重复搬运和重复转置。
- AIC 使用 L1/L0 双缓冲组织 MTE2、MTE1、Cube、Fixpipe。
- AIV 使用输入 staging ping-pong，使下一 tile MTE2 与当前 tile VEC 重叠。
- A5 VEC 路径使用 regbase 双发射；数值主计算仍保持 FP32。
- inter-sub-chunk 合并使用独立 workspace 区域，避免阻塞主 tile 流水。

性能结论只使用 `msopprof`。目标回归 case 定义在 `tests/op_cases/chunk_kda_fwd.json`。

## 验证矩阵

- 平台：A2/A3/A5。
- dtype：FP16/BF16。
- layout：BSND/BNSD/TND/NTD。
- gate：raw/已激活、safe true/false。
- Shape：`K=V=64` 或 `K=V=128`（两档且必须同档，混合档与其它取值由参数校验拒绝），
  chunk=64/128，dense/varlen/tail/GQA。
- 属性：final state、重计算策略、`state_v_first`。

## L0C ping-pong + Fixpipe 异步化（FwdH，来源：chunk_kda_fwd-最优优化方案.md）

### 依据与前提核实
外部方案基于 msopprof 流水图（E_t1024_h8_hv96，493.28us，Cube Scalar 52.09%）。
逐条核实源码后确认前提成立：
- 中间量（qk/kk/inverse/update/out）走 `PackedTileCopyTlaToUB`（L0C→UB），
  未落地 GM；方案修正了 profiling 报告"Fixpipe=L0C→GM"的误读。
- `hv96` 是 V head 数，arch35 前置 `kDim==vDim==128`，Fixpipe 128 列无浪费。
- Scalar 52% 的主体是 `WaitFlag<FIX_M>` 等 Fixpipe（在 PIPE_S 上计费），
  不是循环控制/地址计算。

### 改动
`ComputePostWuAic` / `ComputeStateProductsAic` / `ComputeVnewProductsAic`：
- L0C 由单缓冲改 2 slot（每 slot 64KB，A5 L0C 256KB），按 **MMAD 写入次数**
  经 `NextL0CSlot()` 交替（不是按 chunk 或 publish——PostWu 的两次子块 publish
  共享同一次写入，必须同 slot）。
- 下一次 MMAD 写 slot N+1 与 slot N 的 Fixpipe 排空重叠；删除调用点的
  `WaitFlag<FIX_M>`（改走 `WaitL0CFixDone()`）。
- 安全性：slot N 在复用前，必经下一次 publish 开头的 `WaitDirectFreeAic()`；
  它由 AIV 的 `SetDirectFreeAiv` 驱动，而后者只可能在 `SetDirectReadyAic`
  （PIPE_FIX，排在 `copyL0CToDst` 之后）之后发生，故 slot N 的 Fixpipe 已排空。
  **跨核 READY/FREE flag 协议一字未改**，不触碰任务游标/除法（R8/R9 回归雷区）。
- `SetFlag<FIX_M>` 随 `WaitFlag` 一起在 pingpong 模式跳过，避免残留未消费 event。

### A/B 开关
host 读 `RKDA_FWDH_L0C_PINGPONG`（缺省 1，=0 关闭），经 tiling 字段
`l0cPingpong` 下发。同一二进制：`=0` 完全恢复单缓冲 + `WaitFlag<FIX_M>` 基线
（`NextL0CSlot()` 恒返回 0、`SetFlag`/`WaitFlag<FIX_M>` 成对恢复）。

### 数值与验收
- 只改 L0C 缓冲 slot 与等待时机，零算术变化，逐位一致由构造保证。
- 验收口径：`msopprof` op_summary Task Duration（目标 493→370-410us）+
  Cube Scalar pipe 占比（目标 52%→30-35%）；A/B = 本改动 vs 父 commit，
  `RKDA_FWDH_L0C_PINGPONG` 0/1 同二进制对照。
- 边界：case 必须走 `useDenseFwdH`（dense 且 q 为 bf16）；否则走通用后端，本改动不生效。
- 本机无 CANN/NPU，**未编译未实测**；收益数字均为方案估算，以设备实测为准。
- 回退：`git revert` 单 commit 即可；或临时 `RKDA_FWDH_L0C_PINGPONG=0` 验证基线。
