# RecurrentKda A5 批量归一化实验

基线为 `kernel_perf_improve@ba1af415`。本机为 macOS arm64，构建缺少 Linux
`/proc/cpuinfo` 和 CANN，精度脚本缺少 ATK。无本版本实机基线，候选默认关闭，待实测及确认。
开发参考为 CHUNK_DEPENDENT V1（a14961e9），仅沿用状态依赖检查，计算仍在单 AIV 内完成。

| 模型 case | 轮次 / 状态 | 触发证据或预计关键路径 | 结构决策或候选与唯一主要变量 | 精度结果 | 性能前后值 | 瓶颈变化 | 依据或结论 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 仓内 A/B/C/D | 待实测 | NormalizeRows 逐行 V→S | 同一 head 批量归约 Q/K | 待测 | 待测 | 检查 Scalar 等待 | 只在开启 L2 时生效 |

## 设计与验证

归一化的内存边界与同步见 [设计方案](design.md#a5-批量归一化)。实验开关为 `FLA_RKDA_BATCH_NORM`。

`ComputeRowNorms` 和 `NormalizeQkBatch` 在宿主机用 Clang C++17、ASan 和 UBSan
编译，AscendC 指令用同步 CPU 运算模拟。2,048 组（L=1–8，各 256 组）包含普通值、
小量和混合零行，对照原 NormalizeRows 的 Q/K 逐位相同，保护范数的 V_S 从 2L 次减为 1 次。
模拟未覆盖实际设备归约树、异步执行或编译器指令选择。

- A5 构建安装及 MD5 通过后，分别用 0/1 运行 ATK accuracy/all。默认 ATK case 未开启 L2，
  须另对照开启 L2 的输出和全部状态。覆盖段长 1–8、零行、空段、V=128/256、两种状态布局和 dtype。
  使用仓内 A5 指南 Decode 输入，0→1→0 分进程测 RecurrentKda，预热 5 次、采样 10 次，
  比较 msprof op_summary 的 Task Duration(us) 均值与两次基线差异。禁止以同步次数推算加速比。

## A5 两项实验的复现入口

在已安装完整 wheel 的独立环境中，从仓库根目录重新构建。只对本轮新生成的 run 包执行安装，
确认校验全部返回 `[OK]`。同一安装包支持两项独立实验。需要使用本分支的 host 和 kernel 配套版本。

```bash
set -e
bash build.sh --pkg --soc=ascend950 --vendor_name=fla_npu --ops=recurrent_kda,chunk_kda_fwd
pkg=$(ls -t ./build_out/fla_npu_linux-*.run | head -n 1)
"$pkg" --install
python scripts/verify_libcust_opapi_md5.py --run-package "$pkg"
python scripts/kda_a5_ab.py --device 0
```

脚本分两个进程设置两项开关为 0 和 1，对同样的输入逐位比较全部非空输出，并检查有限性。
每次调用只涉及其中一个算子。先核对 tiling 调试日志中 RecurrentKda 的 `useQkL2norm`
从 1 变为 2，以及 ChunkKdaFwd 的 `useTailWuUb` 从 0 变为 1。日志只能证明候选允许执行，
还需要有实际尾块。逐位一致本身不能证明分支命中。计时前关闭调试日志。

- Decode 使用 A/B/C/D、V256、全零单 token 和 V-first。每次调用传入单独克隆的状态池。
- Prefill 使用 V1 的 tail1、tail15、tail16、tail63、fp16、mixed 和 full。tail63 为 Hk=2、
  Hv=96 的 #440 同形状探针。mixed 的段长为 95 和 32。full 为 128 token 满块对照。
  这些探针用于开发期诊断，未替换 ATK 正式模型 case 或 CPU 精度验收。
- 本机已对 14 组输入绑定 Stable 接口签名并直接执行仓内 FP64 CPU 标杆函数，形状符合预期，
  输出有限。仅模拟了设备调用与脚本比较流程。宿主机还编译了两处 tiling 选择表达式，
  61,536 组覆盖平台、开关取值、归一化、维度、stage、变长和对齐条件，均符合预期。

以下示例在同一块空闲卡上分别测 Decode A 和 Prefill tail63。替换 case 名可测其它输入。
每个子进程发起 15 次调用，丢弃前 5 次，按后 10 次的目标 kernel 耗时取均值。
单 launch 按单个 kernel 统计，V1 四段 launch 按每次调用的四段之和统计，同时单列第二段 Post-WU。
只使用 `op_summary` 的 `Task Duration(us)`。比较两轮基线波动后再判断收益。

```bash
set -e
out=$(mktemp -d)
echo "$out"
for test in A tail63; do
    flag=FLA_RKDA_BATCH_NORM
    if [ "$test" = tail63 ]; then flag=FLA_KDA_TAIL_WU; fi
    for run in base candidate repeat; do
        value=0
        if [ "$run" = candidate ]; then value=1; fi
        env "$flag=$value" msprof --output="$out/${test}_$run" \
            --application="python scripts/kda_a5_ab.py --device 0 --profile $test"
    done
done
```

## A5 单槽写回

与 af9eef9c 对照，关闭归一化实验。检查 ProcessHead 每个 V 片的末步与 Compute 中的
stateOutQueue 入队条件相同，且初始状态预取与全部 attention 写回次数不变。
板上待比较 A/B/C/D 与 V256 的全部输出，另测单 token、空段、索引换槽和连续重复槽，
两种状态布局、状态 dtype、队列深度以及不请求状态的路径。按上文 5+10 口径记录
RecurrentKda 的 Task Duration(us)，结合 MTE3 字节数检查写回下降。尚无设备结果。

宿主机 Clang C++17 + ASan/UBSan 提取实际 ProcessHead，模拟队列和搬运，1,344 组
覆盖 L=1–8、两种 V、七种 vStep、深度 1/2、保存开关及无索引、独立槽、重复槽。
输出各写一次、末态与逐步写参考一致、队列排空。未模拟设备并发和状态转置指令。

## A5 低并发 V 切分

基线为 7a772d0f。固定 FLA_RKDA_BATCH_NORM=0，分别在独立进程设置
FLA_RKDA_V_SPLIT=0、1、0，按上文 5+10 口径测 B/C/D、V256，A 作为不切分对照。
检查日志 valueSlices 和 vectorCoreNum。比较全部有效 token、状态池以及空段和未命中槽。
另测两片、四片、非连续 QKV/state、K-first/V-first、单步和混合长度。关注重复的
Q/K 与 gate 读取是否抵消收益。编译、NPU 精度和 msprof 待验证。

宿主机提取 SelectValueSlices、InitValueSlice 和 ProcessHead 运行 Clang C++17
ASan/UBSan 模拟。245,760 组分派覆盖核数、序列数、HV、V、开关和源步长上界。
4,032 组调度检查覆盖 1/2/4 片、段长 1–8 和单槽/多槽写回，检查片区互斥、有效
attention 写覆盖、末态与队列排空，均通过。模拟不包含真实 DMA、转置或设备事件。
