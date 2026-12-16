# A5 V1 FwdH V 维切分验证

## 同二进制对照

在 Ascend 950 上构建并安装同一套算子包。每轮启动新进程，以隔离 executor 和 tiling 缓存。

```bash
bash build.sh --pkg --soc=ascend950 --vendor_name=fla_npu --ops=chunk_kda_fwd
```

| `FLA_KDA_FWDH_V_SPLIT` | FwdH tiling 调试日志 | case F 的活动工作组 |
| --- | --- | --- |
| 未设置或 `0` | `splitFwdHValue=0` | 2 |
| `1` | `splitFwdHValue=1` | 4 |

case F 为 BF16、BNSD、B=1、T=16384、Hk=1、Hv=2、K=V=128、chunk size=64、
`cu_seqlens=[0,16384]`。每个工作组递推 256 个 chunk。诊断运行核对四段 kernel 序列与
tiling 日志。计时使用 `0 → 1 → 0`，固定其他环境变量、输入和输出档位。每轮预热 5 次，
采集 10 次，报告 FwdH 和四阶段合计的 `op_summary.Task Duration(us)`，同时记录两次基线波动。

## 本机验证

- 使用宿主 C++ 编译真实 scheduler，按 AIC 和两侧 AIV 的入口模拟调度。518 组覆盖 F 的
  工作组数、1 到 127 token 的序列、空序列、final state 开关、不同序列和 head 的覆盖、
  GM 列偏移、workspace 槽位，以及未启用切分时的 dense 和 ping-pong 路径。
- 256 组宿主搬运模拟使用实际状态拷贝函数生成的 GM/UB 参数，覆盖 1 到 64 行、16/32 位元素、
  整列和双片，检查两片合并以及单片写回时的边界。
- 按实际 tiling 条件检查 117,600 组组合，覆盖开关和架构、阶段、BF16、维度、变长与工作组容量的回退。
  三项宿主测试均通过 ASan 和 UBSan。
- 使用 Clang C++17 编译测试实际分派条件，覆盖 A5 key 1、key 2、未指定 key 和非 A5 四种配置。
  切分模板只进入 A5 key 2 的 BF16 特化。macOS 的打包脚本停在 `/proc/cpuinfo` 检查，
  本机也没有 `bisheng`，仍需在 Linux CANN 环境中完成设备编译。

## 设备验收

1. 在相同输入下逐位对照开关两档的 `attn_out`、`h`、`v_new` 和可选 `final_state`，
   再对照 ATK CPU 标杆。精度用例确认进入 V1 专用 FwdH 阶段，覆盖两个及更多 chunk、
   1/15/16/63 行短尾、混合变长和空段，以及 initial/final state 有无、`state_v_first` 两种布局。
2. 对 case F 测量局部和整条 forward 时延。若 FwdH 改善偏小，使用时间线比较最慢工作组，
   检查窄 N 的 Cube 耗时、W/K/g 的重复读和跨行 GM 搬运。使用 E（V2）、G（V1 dense）及
   独立 GDN FwdH 回归共用路径。

设备编译、NPU 精度与性能待验收。

## A5 V1 Post-WU 尾块驻留实验

基线 `kernel_perf_improve@ba1af415`。macOS 缺少 Linux /proc/cpuinfo、CANN 和 ATK，
暂无本版本实机基线，候选默认关闭，待实测及确认。开发参考 CHUNK_DEPENDENT V1
（a14961e9），本次只涉及递推前的独立 Post-WU，不改变跨 chunk 同步。

| 模型 case | 轮次 / 状态 | 触发证据或预计关键路径 | 结构决策或候选与唯一主要变量 | 精度结果 | 性能前后值 | 瓶颈变化 | 依据或结论 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| V1 尾块，含 #440 的 63 行 | 待实测 | ComputeTailWuRow 反复取种子并逐项同步 | AIV 按列驻留 W/U 种子 | 待测 | 待测 | 检查 MTE2 和 Scalar | 满块和 V2 不变 |

地址与生命周期见 [设计方案](design.md#a5-post-wu-尾块驻留)。实验开关为 `FLA_KDA_TAIL_WU`。

宿主机将 `ComputeTailWuUb`、`TailWuProducts`、实际偏移和二维读取函数提取后用
Clang C++17、ASan 和 UBSan 编译。以同步 CPU 实现模拟 VF 和搬运，252 组覆盖
L=1–63、FP16/BF16、两种 AIV 先后顺序、非零 batch/head/start、W 原位写以及
Akk 无效列填 NaN。与原倒序 W、独立 U 逐位一致。模拟无法证明设备异步流水和时延。

- 每个尾块两路合计的种子读取量由 512L² 降至 512L 字节。Akk 读取宽度、
  两路写回步长及短尾开销需用设备数据核对。按上文相同口径实测 Post-WU 和 V1 总和，
  不把满块 E/F/G 的回归结果算作尾块收益。对照 1、15、16、31、32、63 行和混合长短段，
  比较 w、u、v_new、h、attn_out、final_state，执行 ATK accuracy/all 及 #440 确定性回归。

构建、安装、开关核对、逐位对照和 msprof 采集共用
[A5 两项实验的复现入口](../../recurrent_kda/docs/validation.md#a5-两项实验的复现入口)。
`python scripts/kda_a5_ab.py --profile mixed` 可单独发起 5+10 次 V1 混合尾块调用。
脚本默认比较模式自动切换开关，profile 模式使用进程外部设置的 `FLA_KDA_TAIL_WU`。

## A5 V1 稠密 FwdH 状态更新

与 1df17543 或同包 FLA_KDA_DENSE_STATE=0 对照。确认日志 inplaceDenseState=1，
V1 单 launch、无 cu_seqlens，覆盖仅输出、导出中间量、有无初始状态、末态开关、
多工作轮以及多次 L1 槽回绕。对照 attention、h、v_new、final_state 和其它公开输出。
同一输入分进程 0→1→0，预热 5 次后采 10 次 ChunkKdaFwd 的 Task Duration(us) 均值。
关注 VEC、Fixpipe 等待和寄存器溢出，另测 V1 尾块、变长和 V2 回退。板上待测。

提取 UpdateDenseStateInPlace 和 tiling 分支，以 Clang C++17、ASan、UBSan 模拟
64 路成对读写。1,024 轮连续 FP32 更新与分步乘、加、加零的参考逐位一致，
含零门、单位门、负零和极小值。检查 direct 只读。6,400 组平台、属性、stage
及开关分派检查通过。无法代替设备 VF 编译和真实跨核时序检查。
