# KDA 推理算子 Ascend A5（Ascend 950 / `dav_3510` / `arch35`）正交优化真机验证指南

本指南用于指导在 **Ascend 950（A5 / `ascend950` / `arch35`）真机环境**下，完整验证分支 `kernel_perf_improve_google` 上交付的 **11 个原子单机制性能优化提交**（覆盖 Decode `recurrent_kda` 与 Prefill `chunk_kda_fwd` V2 三算子 + V1 四阶段链路）。

- **分支基线**：`origin/kernel_perf_improve@ba1af415`
- **工作分支**：`kernel_perf_improve_google`
- **核心设计约束**：
  1. **与远端 5 个 `origin/perf/*` 分支零重叠、可干净叠加**（Prepare 高位 bit 预留低 8 bit 给 V3/V1/V0；`recurrent_kda` 独立字段与 `kfirstZeroCopyTranspose` / `batchL2NormFma` 正交）。
  2. **11 项优化全部严格逐位一致（`torch.equal`）**，不改变浮点结合律或舍入顺序。
  3. **全部支持同二进制环境变量 A/B 开关**（A5 默认开启 `=1`，设 `=0` 即回退基线，单次编译即可完成严谨 A1→B→A2 归因采数）。
  4. **A2 / A3（`arch22`）行为零改动**（Host 侧由 `NpuArch::DAV_3510` / `IsAscend950()` 隔离，Device 侧仅修改 `arch35/` 与 `__CCE_AICORE__ == 310` 分支）。
  5. **本机无物理 NPU 声明**：以下提交已在本地 CANN 9.2.1 环境通过 `bisheng` (`dav-c310-vec/cube`) 交叉编译、`g++` host tiling 编译与 ASan/UBSan 宿主机位精确/同步状态机测试；所有真机精度与性能指标须按本文在 Ascend 950 真机实测。

---

## 1. 11 项优化提交总览与回滚速查

| ID | Commit | 算子 / 阶段 | 核心优化机制 | 精度属性 | 同二进制 A/B 开关（A5 默认 `1`） | 主攻目标 Case | 独立回滚 |
| :-: | --- | --- | --- | --- | --- | --- | --- |
| `FN-1` | `366623ea` | `chunk_kda_fwd_finalize` | 始终生效修复：drain `kAivL1ReusableFlagId` 改至 `PIPE_MTE3` 消除尾步死锁；优化开关：AIC-only 4 条 72 KiB L1 lane 拆分独立 `Mutex(6..9)` + `CACHE_MODE_DISABLE`、移除 `UseAivInputMover=true` 死 `Mutex(0)`、`varlen` 4-head-group 尾块均摊（`T=16384/HV=96/28-AIC` 核间不均 `11.11%→0.46%`） | 严格逐位一致 | `FLA_KDA_FINALIZE_A5_OPT=1/0` | V2 Case E / varlen `H96/T16384` | `git revert 366623ea` |
| `FH-1` | `9e09738f` | `chunk_fwd_h` (Stage3) | `FwdHStage3Arch35Vf` 默认 K-first (`USE_GK=1, STATE_V_FIRST=0`) 将 `E(gkLast[0..127])` 从 128 行循环中提升至循环外（**128→2 次向量 `Exp`**），原址写回 512B `GateSlot` 后 `DIST_BRC_B32` 广播相乘 | 严格逐位一致 | `FLA_KDA_FWDH_HOIST_GK_EXP=1/0` | V2 Case E / `H96/T8192,16384` | `git revert 9e09738f` |
| `FH-2` | `6f335099` | `chunk_fwd_h` (Stage1→2) | A5 `KEY_GK` 模式下 Stage2 右操作数与 `v_new` 数学恒等：AIV Stage1 跳过第 2 次 BF16 Cast、`RightSlot` 存储与 16 KiB/head-chunk workspace 写，写完 `v_new` 立即按 head 发 `RIGHT_READY`；AIC Stage2 `LoadRight` 直读 GM `args_.vNew` | 严格逐位一致 | `FLA_KDA_FWDH_REUSE_VNEW=1/0` | V2 Case E / `H96/T8192,16384` | `git revert 6f335099` |
| `PR-1` | `87cac0f3` | `chunk_kda_fwd_prepare` (V0/V6) | `StageV6VfSinglePass` 单遍寄存器内 `CastFp32ToBf16Rint + CastHalf2Float` 舍入（省 64 KiB/head UB 往返、跨遍 `LocalMemBar`、非 `Save` 模式 `qg` UB 写与 `Adds(0.0F)`，提升尾行置零）；`StageV0Vf` 仅在 `outputRecomputeAux` 时写 `qRstd/kRstd`（`Forward` 模式省 128 次死 UB 写/head） | 严格逐位一致 | `FLA_KDA_PREPARE_V6_REGROUND=1/0`（`pipelineVariant` bit 8） | V2 Case E / ATK pos 7,8 | `git revert 87cac0f3` |
| `PR-2` | `691d5181` | `chunk_kda_fwd_prepare` (V6→C7) | `StageV6` 通过 `CopyScoreNdToL1`（`asc_copy_ub2l1`）将 `kBetaG/vBeta`（`m=32/64`）直写至已预留且与 C2/C4/C5 完全不相交的 `L1::kRhsLane[localHead]`（省 32 KiB/head workspace 写+读），并在 UB→L1 后立即发 `ready` 与 `qgScaled/kg` GM 写回重叠 | 严格逐位一致 | `FLA_KDA_PREPARE_V6_DIRECT_L1=1/0`（`pipelineVariant` bit 9） | V2 Case E / ATK pos 7,8 | `git revert 691d5181` |
| `RK-1` | `c11d15f3` | `recurrent_kda` (Decode) | A5 **V 轴多核切分（16 行对齐 `vSplitNum ∈ {1,2,4,8,16}`）+ 连续任务分配** + 按 `[vStart, vEnd)` 切片加载 V + UB `EvaluateBufferProfile` 收敛到 `shardV`。在 72-AIV 上将 Case D `2→16`、Case C `6→48`、Case B `8→64`、Case V256 `6→48`（8× 并发），Case A `96` 从 `2.0→1.5` 满 V/核（-25% 峰值） | 严格逐位一致 | `RKDA_A5_V_SPLIT=1/0`（亦支持手动 `2`/`4`/`8`/`16`） | Decode **A / B / C / D / V256** | `git revert c11d15f3` |
| `RK-2` | `f422736e` | `recurrent_kda` (Decode) | (1) 冷启动提前发 `PrefetchState` 到 `CopyInBeta/CopyInQKVGate` 之前掩盖首块 HBM 读延迟；(2) `realK_ == alignK_` 时移除 `CopyInGate` 无用 `Duplicate(0)+SyncVToMte2()`；(3) 移除 `ProcessHead` 1-step 延迟 `CopyOut`，解锁 depth-2 `VECOUT` 立即异步写回；(4) 始终生效修复错误路径提前返回 `stateInQueue_` 泄漏 | 严格逐位一致 | `RKDA_A5_PIPELINE_OPT=1/0` | Decode **A / B / C / D / V256** | `git revert f422736e` |
| `RK-3` | `645eb9d6` | `recurrent_kda` (Decode) | 无 `ssm_state_indices` 时同序列所有 token 覆盖同一 `batchIdx` 槽位，跳过中间 token 的 `stateOutQueue_` Cast/Copy、K-first `TransDataTo5HD`、`SyncVToMte3/SyncMte3ToV` 与 GM 状态写回，仅末 token (`seq_i+1==seq1`) 落盘（`T=8` 省 **7/8**，`T=2` 省 **1/2**，K-first/V-first 均适用） | 严格逐位一致 | `RKDA_A5_MERGE_STATE_WRITE=1/0` | Decode **A / B / C / D / V256**（`T>=2`） | `git revert 645eb9d6` |
| `RK-4` | `ec279799` | `recurrent_kda` (Decode) | `ApplyGateAndExp128` 合并 `aLog+dtBias` MTE2 加载与 6 寄存器 RegBase `__VEC_SCOPE__` 单遍融合 `ApplyGateInKernel+Exp`（消除 2× `SyncVToS` 与 8 遍 UB 往返）；`PrepareBetaSigmoidInUb` 将 `beta` sigmoid 提升至 `CopyInBetaTyped` 每 token 仅算一次 | 严格逐位一致 | `RKDA_A5_FUSED_GATE_VF=1/0` | Decode **A / B / C / D / V256** | `git revert ec279799` |
| `V1-1` | `f029abde` | `chunk_kda_fwd` (V1 `aclnn`) | A5 4-stage split (`safeGate, BT=64, K=V=128`) 下 Stage0 `StorePreparedQG` 已直出 `qgScaled` 且 Stage1-3 均不读 `qg`：`params.qgOut == nullptr` 时将 `qgCompute` 裁剪为 `placeholderShape`，免除整张 `qg` 分配/GM 写与 `StorePreparedQG` 同步 `MTE3_V` 停顿 | 严格逐位一致 | `FLA_KDA_V1_PRUNE_QG=1/0` | Prefill **V1 varlen / Case F** | `git revert f029abde` |
| `V1-2` | `d65c2901` | `chunk_kda_fwd` (V1 Stage0+Stage2) | (1) V1 Prepare `PrepareScoreFactorsBulk` 跳过被 `FinalizePrepareIntermediates` 100% 覆写的死 `finalKg_` 计算与 GM 写；(2) V1 Stage2 `GDNFwdHKernel` (`kGated=true`) 消除 `gmK→UB→gmKDecayWorkspace` 原样 memcpy，Cube2 与 `<16` 尾块直读 `gmK[wkOffset]` 并提前发 `vec1Done` 重叠 `v_new` 写回（独立 GDN `kGated=false` 零影响） | 严格逐位一致 | `FLA_KDA_V1_SKIP_REDUNDANT_KG=1/0` | Prefill **V1 varlen / Case F** | `git revert d65c2901` |

---

## 2. 真机编译、隔离安装与 MD5 核验

### 2.1 前置环境检查

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
# source "$ATK_ENV/bin/activate"   # 如真机使用独立 ATK venv

npu-smi info                       # 确认芯片为 Ascend950 且目标卡独占空闲
export ASCEND_RT_VISIBLE_DEVICES=0
which atk msopprof msprof
python3 -c "import torch, torch_npu, fla_npu; print(torch.__version__, fla_npu.__file__)"
```

### 2.2 编译 5 个受影响算子并隔离安装

```bash
git checkout kernel_perf_improve_google
git log --oneline origin/kernel_perf_improve..HEAD

# 一次编译全部 5 个受影响算子（也可按需只传单个算子名加快迭代）
OPS="recurrent_kda,chunk_kda_fwd_prepare,chunk_fwd_h,chunk_kda_fwd_finalize,chunk_kda_fwd"
bash build.sh --soc=ascend950 --pkg --vendor_name=fla_npu --ops="$OPS"

# 隔离安装到独立 OPP 目录，避免污染系统默认 OPP
RUN_PKG="$(ls -t ./build_out/fla_npu_linux-*.run | head -n 1)"
OPP_DIR="/tmp/fla_opp_google_a5"
rm -rf "$OPP_DIR" && mkdir -p "$OPP_DIR"
"$RUN_PKG" --install-path="$OPP_DIR" --quiet

# 必须校验 run 包内 libcust_opapi 与编译产物 MD5（全 [OK] 方可继续）
python3 scripts/verify_libcust_opapi_md5.py --run-package "$RUN_PKG"

# 在当前 shell 激活新 OPP（后续全部精度/性能命令须在同一 shell 中执行）
source "$OPP_DIR/vendors/fla_npu_transformer/bin/set_env.bash"
echo "ASCEND_CUSTOM_OPP_PATH=$ASCEND_CUSTOM_OPP_PATH"
```

---

## 3. 第 1 步：同二进制严格逐位一致（`torch.equal`）全量快检

> **验证原则**：全部 11 项优化均承诺 `torch.equal` 逐位一致。任何一项若出现 `max_abs_diff > 0` 或 `NaN/Inf`，立即停止并按表 1 的环境变量定位或 `git revert`。

### 3.1 Decode `recurrent_kda`（逐项隔离 + 4 项合开，`RK-1`..`RK-4`）

覆盖 Case A/B/C/D/V256、`state_v_first=False/True`、BF16/FP32 state、`safe_gate=True/False`、`allow_neg_eigval=True/False`、`T=1/2/8`、全零 Q/K 边界，以及 `ssm_state_indices` 投机解码槽位路径（验证 `RK-3` 在有 `ssm_state_indices` 时不会跳过中间写回）：

```bash
python3 - <<'PY'
import os, subprocess, sys, torch

ALL_VARS = [
    "RKDA_A5_V_SPLIT",
    "RKDA_A5_PIPELINE_OPT",
    "RKDA_A5_MERGE_STATE_WRITE",
    "RKDA_A5_FUSED_GATE_VF",
]

worker = r'''
import sys, torch, torch_npu
from fla_npu.ops.ascendc import npu_recurrent_kda

torch.npu.set_device("npu:0")
dev = torch.device("npu:0")

cases = [
    # name, B, T, Hk, Hv, K, V, state_dtype, vfirst, safe_gate, allow_neg, use_ssm_idx, zero_qk
    ("CaseA_FP32_Kfirst",     1, 8, 8, 96, 128, 128, torch.float32,  False, True,  False, False, False),
    ("CaseB_FP32_Kfirst",     2, 2, 2, 4,  128, 128, torch.float32,  False, True,  False, False, False),
    ("CaseC_BF16_Kfirst",     1, 8, 2, 6,  128, 128, torch.bfloat16, False, True,  False, False, False),
    ("CaseD_FP32_Kfirst",     1, 8, 1, 2,  128, 128, torch.float32,  False, True,  False, False, False),
    ("CaseV256_FP32_Kfirst",  1, 8, 2, 6,  128, 256, torch.float32,  False, True,  False, False, False),
    ("CaseA_FP32_Vfirst",     1, 8, 8, 96, 128, 128, torch.float32,  True,  True,  False, False, False),
    ("Softplus_AllowNeg",     2, 4, 2, 6,  128, 128, torch.float32,  False, False, True,  False, False),
    ("Speculative_SSMIdx",    2, 4, 2, 6,  128, 128, torch.float32,  False, True,  False, True,  False),
    ("Edge_T1_ZeroQK",        1, 1, 2, 4,  128, 128, torch.float32,  False, True,  False, False, True),
    ("Decode_B16_T1_HV6",    16, 1, 6, 6,  128, 128, torch.bfloat16, False, True,  False, False, False),
]

out_map = {}
for name, B, T, Hk, Hv, K, V, sd, vfirst, safe_gate, allow_neg, use_ssm, zero_qk in cases:
    gen = torch.Generator(device="cpu").manual_seed(20261214)
    q = torch.zeros(B, T, Hk, K) if zero_qk else torch.randn(B, T, Hk, K, generator=gen)
    k = torch.zeros(B, T, Hk, K) if zero_qk else torch.randn(B, T, Hk, K, generator=gen)
    v = torch.randn(B, T, Hv, V, generator=gen) * 0.5
    g = torch.randn(B, T, Hv, K, generator=gen)
    beta = torch.randn(B, T, Hv, generator=gen)
    cap = B * T if use_ssm else B
    s_shape = (cap, Hv, V, K) if vfirst else (cap, Hv, K, V)
    state = (torch.randn(*s_shape, generator=gen) * 0.1).to(sd).to(dev)
    ssm_idx = torch.arange(B * T, dtype=torch.int64).view(B, T).to(dev) if use_ssm else None
    a_log = torch.empty(Hv, dtype=torch.float32).uniform_(0.0, 0.6, generator=gen).to(dev)
    dt_bias = torch.empty(Hv * K, dtype=torch.float32).uniform_(-3.0, 0.0, generator=gen).to(dev)

    o, final_s = npu_recurrent_kda(
        q.to(torch.bfloat16).to(dev),
        k.to(torch.bfloat16).to(dev),
        v.to(torch.bfloat16).to(dev),
        g.to(torch.float32).to(dev),
        beta.to(torch.float32).to(dev),
        initial_state=state,
        ssm_state_indices=ssm_idx,
        A_log=a_log, dt_bias=dt_bias,
        layout="BSND", scale=K ** -0.5,
        output_final_state=True, inplace_final_state=True,
        use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True, allow_neg_eigval=allow_neg,
        safe_gate=safe_gate, lower_bound=-5.0, state_v_first=vfirst,
    )
    torch.npu.synchronize()
    out_map[name] = (o.cpu(), final_s.cpu())

torch.save(out_map, sys.argv[1])
'''

def run_cfg(overrides, path):
    env = os.environ.copy()
    for k in ALL_VARS:
        env[k] = "0"
    for k, v in overrides.items():
        env[k] = str(v)
    subprocess.run([sys.executable, "-c", worker, path], env=env, check=True)

run_cfg({}, "/tmp/rkda_all_off.pt")
base = torch.load("/tmp/rkda_all_off.pt")

configs = [(v, {v: "1"}) for v in ALL_VARS] + [
    ("RKDA_A5_V_SPLIT=2", {"RKDA_A5_V_SPLIT": "2"}),
    ("RKDA_A5_V_SPLIT=4", {"RKDA_A5_V_SPLIT": "4"}),
    ("ALL_RK_ON", {v: "1" for v in ALL_VARS}),
]

for label, cfg in configs:
    out_path = f"/tmp/rkda_{label.replace('=', '_')}.pt"
    run_cfg(cfg, out_path)
    opt = torch.load(out_path)
    for name in base:
        bo, bs = base[name]
        oo, os_ = opt[name]
        assert torch.isfinite(oo).all() and torch.isfinite(os_).all(), f"[NaN/Inf] {label} {name}"
        assert torch.equal(bo, oo), f"[OUT MISMATCH] {label} {name} max={(bo.float()-oo.float()).abs().max().item()}"
        assert torch.equal(bs, os_), f"[STATE MISMATCH] {label} {name} max={(bs.float()-os_.float()).abs().max().item()}"
    print(f"[BIT-EXACT PASS] {label} ({len(base)} cases)")
PY
```

### 3.2 Prefill V2 全链路（`PR-1`, `PR-2`, `FH-1`, `FH-2`, `FN-1` 逐项 + 合开）

同时覆盖独立 `chunk_kda_fwd_prepare`（全部 `backward_mode` + 尾块 `T=1/31/32/33/63/64/65`）与端到端 `chunk_kda_fwd`（V2 `Prepare → FwdH → Finalize` 串联，含满块/尾块/varlen/GVA/BF16+FP32 state/`state_v_first=False,True`）：

```bash
python3 - <<'PY'
import os, subprocess, sys, torch

V2_VARS = [
    "FLA_KDA_PREPARE_V6_REGROUND",
    "FLA_KDA_PREPARE_V6_DIRECT_L1",
    "FLA_KDA_FWDH_HOIST_GK_EXP",
    "FLA_KDA_FWDH_REUSE_VNEW",
    "FLA_KDA_FINALIZE_A5_OPT",
]

worker = r'''
import sys, torch, torch_npu
from fla_npu.ops.ascendc import chunk_kda_fwd_prepare, chunk_kda_fwd

torch.npu.set_device("npu:0")
dev = torch.device("npu:0")
out_map = {}

# 1. Prepare standalone (covering m=32 & m=64, Save/Recompute/None/Forward, use_exp2=T/F, GVA, varlen)
prep_cases = [
    ("Prep_BNSD_T64_Save",      "BNSD", 64,  4, 4, True,  "save",      False),
    ("Prep_BNSD_T31_Tail32",    "BNSD", 31,  4, 8, True,  "recompute", False),
    ("Prep_BNSD_T32_Exact32",   "BNSD", 32,  4, 4, False, "none",      False),
    ("Prep_BNSD_T33_Tail64",    "BNSD", 33,  4, 8, True,  "save",      False),
    ("Prep_BNSD_T1_MinTail",    "BNSD", 1,   4, 4, True,  "recompute", False),
    ("Prep_TND_T193_Varlen",    "TND",  193, 4, 8, True,  "save",      True),
    ("Prep_NTD_T256_Varlen",    "NTD",  256, 4, 4, False, "recompute", True),
]
for name, layout, T, Hk, Hv, use_exp2, bwd_mode, varlen in prep_cases:
    gen = torch.Generator(device="cpu").manual_seed(20261214)
    K, V = 128, 128
    if layout == "BNSD":
        q = torch.randn(1, Hk, T, K, generator=gen).to(torch.bfloat16).to(dev)
        k = torch.randn(1, Hk, T, K, generator=gen).to(torch.bfloat16).to(dev)
        v = (torch.randn(1, Hv, T, V, generator=gen) * 0.5).to(torch.bfloat16).to(dev)
        g = torch.randn(1, Hv, T, K, generator=gen).to(torch.float32).to(dev)
        beta = torch.randn(1, Hv, T, generator=gen).to(torch.bfloat16).to(dev)
    elif layout == "TND":
        q = torch.randn(T, Hk, K, generator=gen).to(torch.bfloat16).to(dev)
        k = torch.randn(T, Hk, K, generator=gen).to(torch.bfloat16).to(dev)
        v = (torch.randn(T, Hv, V, generator=gen) * 0.5).to(torch.bfloat16).to(dev)
        g = torch.randn(T, Hv, K, generator=gen).to(torch.float32).to(dev)
        beta = torch.randn(T, Hv, generator=gen).to(torch.bfloat16).to(dev)
    else:
        q = torch.randn(Hk, T, K, generator=gen).to(torch.bfloat16).to(dev)
        k = torch.randn(Hk, T, K, generator=gen).to(torch.bfloat16).to(dev)
        v = (torch.randn(Hv, T, V, generator=gen) * 0.5).to(torch.bfloat16).to(dev)
        g = torch.randn(Hv, T, K, generator=gen).to(torch.float32).to(dev)
        beta = torch.randn(Hv, T, generator=gen).to(torch.bfloat16).to(dev)
    a_log = torch.empty(Hv, dtype=torch.float32).uniform_(0.0, 0.6, generator=gen).to(dev)
    dt_bias = torch.empty(Hv * K, dtype=torch.float32).uniform_(-3.0, 0.0, generator=gen).to(dev)
    cu = [0, 31, 95, T] if (varlen and T > 95) else ([0, T] if varlen else None)
    out = chunk_kda_fwd_prepare(
        q, k, v, g, beta, K ** -0.5, 64,
        layout=layout, cu_seqlens=cu, safe_gate=True, lower_bound=-5.0,
        use_gate_in_kernel=True, A_log=a_log, dt_bias=dt_bias,
        use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True,
        use_exp2=use_exp2, backward_mode=bwd_mode,
    )
    torch.npu.synchronize()
    out_map[name] = [x.cpu() if x is not None else None for x in out]

# 2. End-to-end V2 chunk_kda_fwd (Prepare -> FwdH -> Finalize), large enough to guarantee V2 route
e2e_cases = [
    ("E2E_V2_NTD_Varlen_MultiSeq", "NTD", 8192, 32, 32, [0, 127, 2048, 4097, 8192], False),
    ("E2E_V2_TND_Varlen_GVA",      "TND", 4096, 16, 32, [0, 63, 1024, 4096],        False),
    ("E2E_V2_NTD_VFirst",          "NTD", 4096, 32, 32, [0, 4096],                  True),
]
for name, layout, T, Hk, Hv, cu, vfirst in e2e_cases:
    gen = torch.Generator(device="cpu").manual_seed(20261214)
    K, V = 128, 128
    if layout == "NTD":
        q = torch.randn(Hk, T, K, generator=gen).to(torch.bfloat16).to(dev)
        k = torch.randn(Hk, T, K, generator=gen).to(torch.bfloat16).to(dev)
        v = (torch.randn(Hv, T, V, generator=gen) * 0.5).to(torch.bfloat16).to(dev)
        g = torch.randn(Hv, T, K, generator=gen).to(torch.float32).to(dev)
        beta = torch.randn(Hv, T, generator=gen).to(torch.bfloat16).to(dev)
    else:
        q = torch.randn(T, Hk, K, generator=gen).to(torch.bfloat16).to(dev)
        k = torch.randn(T, Hk, K, generator=gen).to(torch.bfloat16).to(dev)
        v = (torch.randn(T, Hv, V, generator=gen) * 0.5).to(torch.bfloat16).to(dev)
        g = torch.randn(T, Hv, K, generator=gen).to(torch.float32).to(dev)
        beta = torch.randn(T, Hv, generator=gen).to(torch.bfloat16).to(dev)
    a_log = torch.empty(Hv, dtype=torch.float32).uniform_(0.0, 0.6, generator=gen).to(dev)
    dt_bias = torch.empty(Hv * K, dtype=torch.float32).uniform_(-3.0, 0.0, generator=gen).to(dev)
    out = chunk_kda_fwd(
        q, k, v, g, beta, K ** -0.5, 64,
        layout=layout, cu_seqlens=cu, safe_gate=True, lower_bound=-5.0,
        use_gate_in_kernel=True, A_log=a_log, dt_bias=dt_bias,
        use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True,
        use_exp2=True, output_final_state=True, state_v_first=vfirst,
    )
    torch.npu.synchronize()
    out_map[name] = [x.cpu() if x is not None else None for x in out]

torch.save(out_map, sys.argv[1])
'''

def run_cfg(overrides, path):
    env = os.environ.copy()
    for k in V2_VARS:
        env[k] = "0"
    for k, v in overrides.items():
        env[k] = str(v)
    subprocess.run([sys.executable, "-c", worker, path], env=env, check=True)

run_cfg({}, "/tmp/v2_all_off.pt")
base = torch.load("/tmp/v2_all_off.pt")

configs = [(v, {v: "1"}) for v in V2_VARS] + [("ALL_V2_ON", {v: "1" for v in V2_VARS})]
for label, cfg in configs:
    out_path = f"/tmp/v2_{label}.pt"
    run_cfg(cfg, out_path)
    opt = torch.load(out_path)
    for name in base:
        for idx, (a, b) in enumerate(zip(base[name], opt[name])):
            if a is None and b is None:
                continue
            assert a is not None and b is not None, f"{label} {name} slot {idx} None mismatch"
            assert torch.equal(a, b), f"[MISMATCH] {label} {name} slot {idx}: max={(a.float()-b.float()).abs().max().item()}"
    print(f"[BIT-EXACT PASS] {label} ({len(base)} cases)")
PY
```

### 3.3 Prefill V1 4-stage split（`V1-1`, `V1-2` 逐项 + 合开）

验证 V1 varlen（包含 `<16` 短尾块序列以覆盖 `gdn_fwd_h_kernel.hpp` 标量-向量尾块路径，以及 `use_qk_l2norm_in_kernel=False` 直走 V1 链路）：

```bash
python3 - <<'PY'
import os, subprocess, sys, torch

V1_VARS = [
    "FLA_KDA_V1_PRUNE_QG",
    "FLA_KDA_V1_SKIP_REDUNDANT_KG",
]

worker = r'''
import sys, torch, torch_npu
from fla_npu.ops.ascendc import chunk_kda_fwd

torch.npu.set_device("npu:0")
dev = torch.device("npu:0")
out_map = {}

# use_qk_l2norm_in_kernel=False + varlen guarantees V1 4-stage split path
cases = [
    ("V1_Varlen_Standard",   512, 4, 8, [0, 128, 300, 512], False),
    ("V1_Varlen_ShortTail7", 512, 4, 4, [0, 128, 135, 512], False),
    ("V1_Varlen_ExportQG",   256, 4, 4, [0, 96, 256],       True),
]
for name, T, Hk, Hv, cu, export_all in cases:
    gen = torch.Generator(device="cpu").manual_seed(20261214)
    K, V = 128, 128
    q = torch.randn(1, Hk, T, K, generator=gen).to(torch.bfloat16).to(dev)
    k = torch.randn(1, Hk, T, K, generator=gen).to(torch.bfloat16).to(dev)
    v = (torch.randn(1, Hv, T, V, generator=gen) * 0.5).to(torch.bfloat16).to(dev)
    g = torch.randn(1, Hv, T, K, generator=gen).to(torch.float32).to(dev)
    beta = torch.randn(1, Hv, T, generator=gen).to(torch.bfloat16).to(dev)
    a_log = torch.empty(Hv, dtype=torch.float32).uniform_(0.0, 0.6, generator=gen).to(dev)
    dt_bias = torch.empty(Hv * K, dtype=torch.float32).uniform_(-3.0, 0.0, generator=gen).to(dev)
    out = chunk_kda_fwd(
        q, k, v, g, beta, K ** -0.5, 64,
        layout="BNSD", cu_seqlens=cu, safe_gate=True, lower_bound=-5.0,
        use_gate_in_kernel=True, A_log=a_log, dt_bias=dt_bias,
        use_qk_l2norm_in_kernel=False, use_beta_sigmoid_in_kernel=False,
        output_final_state=True, disable_recompute=export_all,
    )
    torch.npu.synchronize()
    out_map[name] = [x.cpu() if x is not None else None for x in out]

torch.save(out_map, sys.argv[1])
'''

def run_cfg(overrides, path):
    env = os.environ.copy()
    for k in V1_VARS:
        env[k] = "0"
    for k, v in overrides.items():
        env[k] = str(v)
    subprocess.run([sys.executable, "-c", worker, path], env=env, check=True)

run_cfg({}, "/tmp/v1_all_off.pt")
base = torch.load("/tmp/v1_all_off.pt")

for label, cfg in [(v, {v: "1"}) for v in V1_VARS] + [("ALL_V1_ON", {v: "1" for v in V1_VARS})]:
    p = f"/tmp/v1_{label}.pt"
    run_cfg(cfg, p)
    opt = torch.load(p)
    for name in base:
        for idx, (a, b) in enumerate(zip(base[name], opt[name])):
            if a is None and b is None:
                continue
            assert a is not None and b is not None
            assert torch.equal(a, b), f"[MISMATCH] {label} {name} slot {idx}: max={(a.float()-b.float()).abs().max().item()}"
    print(f"[BIT-EXACT PASS] {label} ({len(base)} cases)")
PY
```

---

## 4. 第 2 步：ATK 官方全量精度与确定性回归

全部 11 项默认开启状态下，执行 5 个受影响算子的 ATK 精度与确定性回归：

```bash
# 1. Decode recurrent_kda
bash tests/atk/run_test_cpu.sh -op=recurrent_kda -soc=ascend950 -npu_device_id=0 -scope=accuracy
bash tests/atk/run_test_cpu.sh -op=recurrent_kda -soc=ascend950 -npu_device_id=0 -scope=determinism

# 2. Prefill V2 三算子独立回归
bash tests/atk/run_test_cpu.sh -op=chunk_kda_fwd_prepare -soc=ascend950 -npu_device_id=0 -scope=accuracy
bash tests/atk/run_test_cpu.sh -op=chunk_fwd_h -soc=ascend950 -npu_device_id=0 -scope=accuracy
bash tests/atk/run_test_cpu.sh -op=chunk_kda_fwd_finalize -soc=ascend950 -npu_device_id=0 -scope=accuracy

# 3. 端到端融合入口 chunk_kda_fwd（同时覆盖 V2 与 V1 链路）
bash tests/atk/run_test_cpu.sh -op=chunk_kda_fwd -soc=ascend950 -npu_device_id=0 -scope=accuracy
bash tests/atk/run_test_cpu.sh -op=chunk_kda_fwd -soc=ascend950 -npu_device_id=0 -scope=determinism
```

---

## 5. 第 3 步：同二进制 A1 (`=0`) → B (`=1`) → A2 (`=0`) 性能采数与分项消融

> **采数口径**：单卡独占、固定输入、`warm_up=5, active=10`、`torch_npu.profiler` 读取 `kernel_details.csv` 的 `Duration(us)`，要求 `|A1 - A2| / mean(A1, A2) <= 2%`。

### 5.1 Decode `recurrent_kda`（Case A / B / C / D / V256 全开对比 + 分项消融）

```bash
python3 - <<'PY'
import csv, glob, os, shutil, statistics, subprocess, sys

ALL_VARS = [
    "RKDA_A5_V_SPLIT",
    "RKDA_A5_PIPELINE_OPT",
    "RKDA_A5_MERGE_STATE_WRITE",
    "RKDA_A5_FUSED_GATE_VF",
]

cases = [
    ("CaseA_FP32_Kfirst",    1, 8, 8, 96, 128, 128, "fp32", 0),
    ("CaseB_FP32_Kfirst",    2, 2, 2, 4,  128, 128, "fp32", 0),
    ("CaseC_BF16_Kfirst",    1, 8, 2, 6,  128, 128, "bf16", 0),
    ("CaseD_FP32_Kfirst",    1, 8, 1, 2,  128, 128, "fp32", 0),
    ("CaseV256_FP32_Kfirst", 1, 8, 2, 6,  128, 256, "fp32", 0),
    ("CaseA_FP32_Vfirst",    1, 8, 8, 96, 128, 128, "fp32", 1),
    ("Decode_B16_T1_HV6",   16, 1, 6, 6,  128, 128, "bf16", 0),
]

worker = r'''
import os, sys, torch, torch_npu
from torch_npu import profiler
from fla_npu.ops.ascendc import npu_recurrent_kda

out_dir = sys.argv[1]
B, T, Hk, Hv, K, V = map(int, sys.argv[2:8])
sd = torch.float32 if sys.argv[8] == "fp32" else torch.bfloat16
vfirst = bool(int(sys.argv[9]))

torch.npu.set_device("npu:0")
dev = torch.device("npu:0")
gen = torch.Generator(device="cpu").manual_seed(20261214)
q = torch.randn(B, T, Hk, K, generator=gen).to(torch.bfloat16).to(dev)
k = torch.randn(B, T, Hk, K, generator=gen).to(torch.bfloat16).to(dev)
v = (torch.randn(B, T, Hv, V, generator=gen) * 0.5).to(torch.bfloat16).to(dev)
g = torch.randn(B, T, Hv, K, generator=gen).to(torch.float32).to(dev)
beta = torch.randn(B, T, Hv, generator=gen).to(torch.float32).to(dev)
s_shape = (B, Hv, V, K) if vfirst else (B, Hv, K, V)
state = (torch.randn(*s_shape, generator=gen) * 0.1).to(sd).to(dev)
a_log = torch.empty(Hv, dtype=torch.float32).uniform_(0.0, 0.6, generator=gen).to(dev)
dt_bias = torch.empty(Hv * K, dtype=torch.float32).uniform_(-3.0, 0.0, generator=gen).to(dev)

def step():
    npu_recurrent_kda(
        q, k, v, g, beta, initial_state=state,
        A_log=a_log, dt_bias=dt_bias,
        layout="BSND", scale=K ** -0.5,
        output_final_state=False, inplace_final_state=True,
        use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True, allow_neg_eigval=False,
        safe_gate=True, lower_bound=-5.0, state_v_first=vfirst,
    )
    torch.npu.synchronize()

for _ in range(5):
    step()

os.makedirs(out_dir, exist_ok=True)
with profiler.profile(
    activities=[profiler.ProfilerActivity.NPU],
    schedule=profiler.schedule(wait=0, warmup=0, active=10, repeat=1),
    on_trace_ready=profiler.tensorboard_trace_handler(out_dir),
) as prof:
    for _ in range(10):
        step()
        prof.step()
'''

def measure_case(c, overrides, tag):
    name, B, T, Hk, Hv, K, V, sd, vf = c
    out_dir = f"/tmp/prof_rkda_{name}_{tag}"
    shutil.rmtree(out_dir, ignore_errors=True)
    env = os.environ.copy()
    for k in ALL_VARS:
        env[k] = "0"
    env.update(overrides)
    subprocess.run(
        [sys.executable, "-c", worker, out_dir, str(B), str(T), str(Hk), str(Hv), str(K), str(V), sd, str(vf)],
        env=env, check=True,
    )
    csvs = glob.glob(os.path.join(out_dir, "**", "kernel_details.csv"), recursive=True)
    durs = []
    with open(csvs[0]) as f:
        for row in csv.DictReader(f):
            if "RecurrentKda" in (row.get("Name") or row.get("Op Name") or ""):
                durs.append(float(row.get("Duration(us)") or row.get("Task Duration(us)") or 0.0))
    return statistics.median(durs), statistics.mean(durs), (statistics.stdev(durs) if len(durs) > 1 else 0.0)

print("=== 1) Combined All-OFF vs All-ON (A1 -> B -> A2) ===")
for c in cases:
    a1_med, a1_mean, _ = measure_case(c, {}, "A1")
    b_med,  b_mean,  _ = measure_case(c, {k: "1" for k in ALL_VARS}, "B")
    a2_med, a2_mean, _ = measure_case(c, {}, "A2")
    base = 0.5 * (a1_med + a2_med)
    drift = abs(a1_med - a2_med) / base * 100.0
    print(f"  {c[0]:22s} Base={base:7.2f} us  Opt={b_med:7.2f} us  Speedup={base/b_med:6.3f}x  drift={drift:4.2f}%")

print("\n=== 2) Per-Optimization Ablation (single toggle =1 vs All-OFF) ===")
for v in ALL_VARS:
    print(f"  [{v}=1]")
    for c in cases[:5]:
        base, _, _ = measure_case(c, {}, f"ab_base_{v}")
        opt,  _, _ = measure_case(c, {v: "1"}, f"ab_opt_{v}")
        print(f"    {c[0]:22s} Base={base:7.2f} us  Opt={opt:7.2f} us  Speedup={base/opt:6.3f}x")
PY
```

### 5.2 Prefill V2 全链路（Case E `T=65536/H=32` + varlen `H=96/T=16384`，按 Stage 拆分 + 总耗时）

```bash
python3 - <<'PY'
import csv, glob, os, shutil, statistics, subprocess, sys

V2_VARS = [
    "FLA_KDA_PREPARE_V6_REGROUND",
    "FLA_KDA_PREPARE_V6_DIRECT_L1",
    "FLA_KDA_FWDH_HOIST_GK_EXP",
    "FLA_KDA_FWDH_REUSE_VNEW",
    "FLA_KDA_FINALIZE_A5_OPT",
]

worker = r'''
import os, sys, torch, torch_npu
from torch_npu import profiler
from fla_npu.ops.ascendc import chunk_kda_fwd

out_dir, layout = sys.argv[1], sys.argv[2]
T, H, HV = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
torch.npu.set_device("npu:0")
dev = torch.device("npu:0")
K, V = 128, 128
gen = torch.Generator(device="cpu").manual_seed(20261214)

if layout == "NTD":
    q = torch.randn(H, T, K, generator=gen).to(torch.bfloat16).to(dev)
    k = torch.randn(H, T, K, generator=gen).to(torch.bfloat16).to(dev)
    v = (torch.randn(HV, T, V, generator=gen) * 0.5).to(torch.bfloat16).to(dev)
    g = torch.randn(HV, T, K, generator=gen).to(torch.float32).to(dev)
    beta = torch.randn(HV, T, generator=gen).to(torch.bfloat16).to(dev)
elif layout == "TND":
    q = torch.randn(T, H, K, generator=gen).to(torch.bfloat16).to(dev)
    k = torch.randn(T, H, K, generator=gen).to(torch.bfloat16).to(dev)
    v = (torch.randn(T, HV, V, generator=gen) * 0.5).to(torch.bfloat16).to(dev)
    g = torch.randn(T, HV, K, generator=gen).to(torch.float32).to(dev)
    beta = torch.randn(T, HV, generator=gen).to(torch.bfloat16).to(dev)
else:  # BNSD
    q = torch.randn(1, H, T, K, generator=gen).to(torch.bfloat16).to(dev)
    k = torch.randn(1, H, T, K, generator=gen).to(torch.bfloat16).to(dev)
    v = (torch.randn(1, HV, T, V, generator=gen) * 0.5).to(torch.bfloat16).to(dev)
    g = torch.randn(1, HV, T, K, generator=gen).to(torch.float32).to(dev)
    beta = torch.randn(1, HV, T, generator=gen).to(torch.bfloat16).to(dev)

a_log = torch.empty(HV, dtype=torch.float32).uniform_(0.0, 0.6, generator=gen).to(dev)
dt_bias = torch.empty(HV * K, dtype=torch.float32).uniform_(-3.0, 0.0, generator=gen).to(dev)
cu = [0, T]

def step():
    chunk_kda_fwd(
        q, k, v, g, beta, K ** -0.5, 64,
        layout=layout, cu_seqlens=cu, safe_gate=True, lower_bound=-5.0,
        use_gate_in_kernel=True, A_log=a_log, dt_bias=dt_bias,
        use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True,
        use_exp2=True, disable_recompute=False,
    )
    torch.npu.synchronize()

for _ in range(5):
    step()

os.makedirs(out_dir, exist_ok=True)
with profiler.profile(
    activities=[profiler.ProfilerActivity.NPU],
    schedule=profiler.schedule(wait=0, warmup=0, active=10, repeat=1),
    on_trace_ready=profiler.tensorboard_trace_handler(out_dir),
) as prof:
    for _ in range(10):
        step()
        prof.step()
'''

def parse_stages(out_dir):
    csvs = glob.glob(os.path.join(out_dir, "**", "kernel_details.csv"), recursive=True)
    by_name = {}
    with open(csvs[0]) as f:
        for row in csv.DictReader(f):
            name = row.get("Name") or row.get("Op Name") or "unknown"
            dur = float(row.get("Duration(us)") or row.get("Task Duration(us)") or 0.0)
            by_name.setdefault(name, []).append(dur)
    return {k: statistics.median(v) for k, v in by_name.items()}

shapes = [
    ("CaseE_NTD_T65536_H32",  "NTD",  65536, 32, 32),
    ("CaseE_TND_T65536_H32",  "TND",  65536, 32, 32),
    ("ATK0064_BNSD_T16384_H96", "BNSD", 16384, 96, 96),
]

for label, layout, T, H, HV in shapes:
    print(f"\n===== {label} (A1 -> B -> A2) =====")
    res = {}
    for tag, val in [("A1", "0"), ("B", "1"), ("A2", "0")]:
        out_dir = f"/tmp/prof_v2_{label}_{tag}"
        shutil.rmtree(out_dir, ignore_errors=True)
        env = os.environ.copy()
        for k in V2_VARS:
            env[k] = val
        subprocess.run([sys.executable, "-c", worker, out_dir, layout, str(T), str(H), str(HV)], env=env, check=True)
        res[tag] = parse_stages(out_dir)
    all_names = sorted(set(res["A1"]) | set(res["B"]) | set(res["A2"]))
    tot_a, tot_b = 0.0, 0.0
    for name in all_names:
        a = 0.5 * (res["A1"].get(name, 0.0) + res["A2"].get(name, 0.0))
        b = res["B"].get(name, 0.0)
        tot_a += a
        tot_b += b
        if a > 0 and b > 0:
            print(f"  {name:46s} Base={a:9.2f} us  Opt={b:9.2f} us  Speedup={a/b:6.3f}x")
    drift = abs(sum(res["A1"].values()) - sum(res["A2"].values())) / tot_a * 100.0
    print(f"  {'TOTAL_V2':46s} Base={tot_a:9.2f} us  Opt={tot_b:9.2f} us  Speedup={tot_a/tot_b:6.3f}x  drift={drift:.2f}%")
PY
```

### 5.3 Prefill V1 4-stage split（`FLA_KDA_V1_PRUNE_QG` + `FLA_KDA_V1_SKIP_REDUNDANT_KG`）

```bash
python3 - <<'PY'
import csv, glob, os, shutil, statistics, subprocess, sys

V1_VARS = ["FLA_KDA_V1_PRUNE_QG", "FLA_KDA_V1_SKIP_REDUNDANT_KG"]
worker = r'''
import os, sys, torch, torch_npu
from torch_npu import profiler
from fla_npu.ops.ascendc import chunk_kda_fwd

out_dir = sys.argv[1]
torch.npu.set_device("npu:0")
dev = torch.device("npu:0")
T, H, HV, K, V = 8192, 32, 32, 128, 128
gen = torch.Generator(device="cpu").manual_seed(20261214)
q = torch.randn(1, H, T, K, generator=gen).to(torch.bfloat16).to(dev)
k = torch.randn(1, H, T, K, generator=gen).to(torch.bfloat16).to(dev)
v = (torch.randn(1, HV, T, V, generator=gen) * 0.5).to(torch.bfloat16).to(dev)
g = torch.randn(1, HV, T, K, generator=gen).to(torch.float32).to(dev)
beta = torch.randn(1, HV, T, generator=gen).to(torch.bfloat16).to(dev)
a_log = torch.empty(HV, dtype=torch.float32).uniform_(0.0, 0.6, generator=gen).to(dev)
dt_bias = torch.empty(HV * K, dtype=torch.float32).uniform_(-3.0, 0.0, generator=gen).to(dev)
cu = [0, 2048, 4096, 6144, 8192]

def step():
    chunk_kda_fwd(
        q, k, v, g, beta, K ** -0.5, 64,
        layout="BNSD", cu_seqlens=cu, safe_gate=True, lower_bound=-5.0,
        use_gate_in_kernel=True, A_log=a_log, dt_bias=dt_bias,
        use_qk_l2norm_in_kernel=False, use_beta_sigmoid_in_kernel=False,
        output_final_state=True, disable_recompute=False,
    )
    torch.npu.synchronize()

for _ in range(5):
    step()

os.makedirs(out_dir, exist_ok=True)
with profiler.profile(
    activities=[profiler.ProfilerActivity.NPU],
    schedule=profiler.schedule(wait=0, warmup=0, active=10, repeat=1),
    on_trace_ready=profiler.tensorboard_trace_handler(out_dir),
) as prof:
    for _ in range(10):
        step()
        prof.step()
'''

def total_us(out_dir):
    csvs = glob.glob(os.path.join(out_dir, "**", "kernel_details.csv"), recursive=True)
    by_name = {}
    with open(csvs[0]) as f:
        for row in csv.DictReader(f):
            n = row.get("Name") or row.get("Op Name") or "unknown"
            by_name.setdefault(n, []).append(float(row.get("Duration(us)") or row.get("Task Duration(us)") or 0.0))
    return sum(statistics.median(v) for v in by_name.values())

vals = {}
for tag, v in [("A1", "0"), ("B", "1"), ("A2", "0")]:
    d = f"/tmp/prof_v1_caseF_{tag}"
    shutil.rmtree(d, ignore_errors=True)
    env = os.environ.copy()
    for k in V1_VARS:
        env[k] = v
    subprocess.run([sys.executable, "-c", worker, d], env=env, check=True)
    vals[tag] = total_us(d)
base = 0.5 * (vals["A1"] + vals["A2"])
print(f"V1 CaseF (T=8192, H=32, 4-seq varlen): Base={base:.2f} us  Opt={vals['B']:.2f} us  Speedup={base/vals['B']:.3f}x")
PY
```

### 5.4 `msopprof` 微架构流水核验命令（可选深挖）

```bash
# 示例：采集 Prepare (PR-1+PR-2) 在 ATK 大 shape pos 7/8 上的 PipeUtilization & MemoryUB
cd tests/atk/chunk_kda_fwd_prepare
for TAG_VAL in "A1:0" "B:1" "A2:0"; do
  TAG="${TAG_VAL%%:*}"; VAL="${TAG_VAL##*:}"
  env FLA_KDA_PREPARE_V6_REGROUND=$VAL FLA_KDA_PREPARE_V6_DIRECT_L1=$VAL msopprof \
    --application="atk node --backend npu --devices 0 task -c ./atk_chunk_kda_fwd_prepare_perf.json --task run -p ./executor_chunk_kda_fwd_prepare.py -s 7 -e 9 -sp -to 60" \
    --output="./atk_output/prof_google_prep_${TAG}" \
    --aic-metrics=PipeUtilization,MemoryUB,Memory \
    --launch-count=10 --warm-up=5 --kill=off
done
cd ../../..
```

---

## 6. 与远端 5 个 `origin/perf/*` 分支叠加说明

本分支 `kernel_perf_improve_google` 已预先隔离全部协议位与数据结构，可直接 cherry-pick 或 merge 任意实测收益为正的远端 `origin/perf/*` 分支：

1. **Prepare (`chunk_kda_fwd_prepare`)**：
   - 本分支 `PR-1` / `PR-2` 使用 `pipelineVariant` 的 **bit 8 (`0x100`) / bit 9 (`0x200`)**，完全保持 `PrepareTilingWire == 72 B`；
   - 远端 3 个 Prepare 分支（`45b180f3` V3、`ed74bbb1` V1、`378f2860` V0）仅修改 V3/V1/V0 与低位 bit（`0..7`），合并时只需把三者按 bit 0 / bit 1 / bit 2 编入 `pipelineVariant` 即可实现 **V0 + V1 + V3 + V6 + V6→C7 Direct-L1 全阶段叠加**。
2. **Decode (`recurrent_kda`)**：
   - 本分支在 `RecurrentKdaTilingData` 末尾使用 `vSplitNum` 与 `a5OptFlags`，与远端 `cb38380d`（`kfirstZeroCopyTranspose`）及 `37befae0`（`batchL2NormFma`）字段不冲突；
   - **特别注意**：叠加 `cb38380d`（零拷贝 K-first 转置）+ 本分支 `RK-1..RK-4` 时，两者完全互补（`RK-1` 释放 8× 核心并行度、`RK-3` 省 7/8 状态写回、`cb38380d` 消除最后 1 次写回的 `SyncMte3ToV` 与 `stateTransposeBuf_` UB 占用）。

---

## 7. 真机实测结果记录表（待真机回填）

| 优化组 / Case | 基线 A1 (us) | 候选 B (us) | 基线 A2 (us) | 漂移 (%) | 实测加速比 | `torch.equal` | ATK 精度/确定性 | 结论 |
| --- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | --- |
| Decode Case A (`B1/T8/H8/HV96 FP32`) | | | | | | | | |
| Decode Case B (`B2/T2/H2/HV4 FP32`) | | | | | | | | |
| Decode Case C (`B1/T8/H2/HV6 BF16`) | | | | | | | | |
| Decode Case D (`B1/T8/H1/HV2 FP32`) | | | | | | | | |
| Decode V256 (`B1/T8/H2/HV6 V256`) | | | | | | | | |
| Prefill V2 Case E (`NTD T65536 H32`) | | | | | | | | |
| Prefill V2 Case E (`TND T65536 H32`) | | | | | | | | |
| Prefill V2 ATK 0064 (`T16384 H96`) | | | | | | | | |
| Prefill V1 Case F (`varlen T8192 H32`) | | | | | | | | |
