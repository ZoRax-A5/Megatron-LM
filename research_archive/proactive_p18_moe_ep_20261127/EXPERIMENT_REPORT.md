# P18：MoE EP All-to-All 与 FC1 主动重计算资源竞争

## 1. 核心摘要（Executive Summary）

本阶段在单机 8×A100 上，以 EP8 前向 Combine All-to-All 和真实早层 `moe_fc1` checkpoint Replay 为对象，研究已有真实 GPU 并发的成本来源及 Replay 数量变化的影响。**Gate A、B、C 均通过：全 rank 完整数值对照无差异；C2 在稳态 trace 中重复观察到 Combine NCCL Kernel 与 Replay GEMM 同设备交叠；并发和串行控制的 Kernel 变化及正常训练步时已按 N=1/3、三次独立采集量化。**小模型上的步时效应不随 Replay 数单调变化，0.43B 复核也没有稳定的端到端加速证据。因此本阶段结论为 **P18 PASS（受限于当前负载与测量口径）**；**P19 GO（继续受控扩大 Replay 工作量并验证关键路径，不将当前结果视为调度器或训练加速证明）**。

- 全张量确定性比较覆盖 8 rank、12 个配置比较、全部记录元素；所有梯度、Loss、路由、输出、参数和更新后参数差异为零，生命周期检查 528 个实例无错误。
- 轻量 NSYS 稳态 trace 中 N=1 C2 有 84/240 rank-step、N=3 C2 有 118/240 rank-step 观察到同一 GPU 上目标 NCCL Kernel 与 Replay GEMM 相交；串行对应为 0/240。交叠比例随 N 增大，但每个 Replay 本身仍很短。
- 匹配的 240 个 rank-step 中，C2 相对 C1serial 的 NCCL Kernel 驻留中位变化为 N=1 +0.031 ms、N=3 +0.081 ms；GEMM 驻留中位变化分别约 +0.00003 ms、+0.00019 ms。NCCL 驻留包含排队与 rank 偏斜，不能解释为纯网络服务时间。
- 正常无 profiler 性能下，小模型 C2 对独立 Replay Stream 串行控制的三运行均值差异为 N=1 +2.14%、N=2 −0.04%、N=3 +0.39%；0.43B 复核 N=1 −0.61%、N=3 +0.22%。没有稳定加速或随 Replay 数单调恶化的证据。

## 2. 实验环境与方法

| 项目 | 配置 |
|---|---|
| 硬件 | 单机 8×NVIDIA A100 SXM4 80GB；GPU-to-GPU NVLink 拓扑沿用 P17 环境记录 |
| 软件 | PyTorch 2.7.0a0+79aa17489c.nv25.04、Transformer Engine 2.2.0+c55e425、NCCL 2.26.3、NSYS 2025.2.1 |
| 模型 | 6 层、8 experts、Top-2、TE GroupedMLP、BF16；small 约 0.11B，large 约 0.43B |
| 并行 | TP1/PP1/CP1/EP8，单机 8 ranks；Dense DP=1、Expert DP=1；EP group 为 ranks 0–7 |
| 训练负载 | mock tokens，Seq=2048、MBS=1、GBS=32；每个 global batch 4 micro-batch；固定初始化、输入和路由随机状态 |
| 通信与运行 | Megatron 原生 `MoEAlltoallTokenDispatcher`、TE GroupedMLP；关闭 CUDA Graph、FP8、offload；`CUDA_DEVICE_MAX_CONNECTIONS=2` |
| 性能测量 | 每模式 3 次独立 50-step 运行，前 20 step warmup，后 30 step 统计；不启用 profiler；各 rank 记录 step，关键路径时间取每步最慢 rank |
| 诊断测量 | 另行 12 份 NSYS trace：N=1/3 × C1serial/C2 × 3 runs；每 trace 30 steps，提取稳态 step 20–29；`cuda,nvtx`，关闭 CUDA event completion tracing |

C0 为 native 按需重计算，Cnoop 为无计算钩子，C2noop 为 Replay Stream/Event 空路径；C1serial 在 Compute Stream 串行执行 Replay，C2serial-stream 在独立 Replay Stream 等 Combine 后串行执行；C2 在独立 Replay Stream 尝试与 Combine 并发。N 表示同一 micro-batch 中真实 FC1 checkpoint 数，N=1/2/3 的 FC1 均由后续对应 Backward 消费。

步时以所有 rank 同步训练 step 区间中的最大 rank 值统计；Token/s 按 65,536 tokens 除以平均最大 rank step time。内存分别报告 CUDA peak allocated 和 reserved 的跨 rank 最大值。NSYS Kernel 区间只描述 GPU Kernel 驻留与同设备时间相交，不等同网络服务时间或端到端隐藏量。

## 3. 正确性与观测完整性验证

以固定初始化和输入的 C0 首步完整张量快照为参考，比较全部 8 rank 的初始化状态及观测 step。small 与 large 的主动 Replay 模式均在 3 个训练 step 中运行，检查 loss、有效梯度、输入梯度、expert 输入梯度、路由、输出、更新后参数和参数版本。

| 覆盖项 | 结果 |
|---|---|
| 完整配置比较 | 12 组：C0/Cnoop/C2noop 控制及 C1serial、C2、C2serial-stream 的 N=1/2/3 |
| rank 和元素覆盖 | 8 ranks；每组完整快照。观测梯度约 20.49M 参数梯度元素/rank，expert 输入梯度约 50.33M 元素/rank；其余输出、Loss、路由、参数各张量完整覆盖 |
| 数值结果 | 所有比较全部元素零差异、零 violation；沿用既定逐字节确定性协议，未放宽容差 |
| 生命周期 | 528 个 checkpoint 实例；全部按预期消费并释放，消费后缓存字节为 0；主动模式每实例一次 Forward/Prefetch/Backward 消费，无重复 Replay |
| 大模型复核 | 0.43B 的 C1serial/C2、N=1/3 完整 8-rank 对照均零差异、无 NaN/跳步 |

## 4. 性能评估与定量测量

以下均为 3 次独立运行的 run-mean 均值 ± 标准差；性能计时没有 profiler。百分比相对表中同模型 C0，或明确注明的 C2serial-stream 基线。显存列为跨 rank 最大 peak。

| 模型 / 模式 | N | step ms（均值 ± SD） | 相对基线 | Token/s | Allocated / Reserved GiB |
|---|---:|---:|---:|---:|---:|
| small C0 | 1 | 333.22 ± 1.43 | 基线 | 196,680 | 1.071 / 1.377 |
| small Cnoop | 1 | 332.20 ± 6.11 | −0.31% vs C0 | 197,320 | 1.070 / 1.396 |
| small C2noop | 1 | 333.12 ± 2.27 | −0.03% vs C0 | 196,743 | 1.072 / 1.396 |
| small C1serial | 1 | 329.30 ± 4.01 | −1.18% vs C0 | 199,033 | 1.074 / 1.412 |
| small C2serial-stream | 1 | 330.42 ± 1.92 | −0.84% vs C0 | 198,349 | 1.073 / 1.412 |
| small C2 | 1 | 337.48 ± 2.81 | +1.28% vs C0；+2.14% vs C2serial-stream | 194,203 | 1.073 / 1.414 |
| small C1serial | 2 | 337.08 ± 2.65 | +1.16% vs C0 | 194,428 | 1.093 / 1.441 |
| small C2serial-stream | 2 | 335.68 ± 4.37 | +0.74% vs C0 | 195,258 | 1.093 / 1.477 |
| small C2 | 2 | 335.53 ± 3.22 | +0.69% vs C0；−0.04% vs C2serial-stream | 195,330 | 1.093 / 1.477 |
| small C1serial | 3 | 339.18 ± 3.72 | +1.79% vs C0 | 193,235 | 1.115 / 1.484 |
| small C2serial-stream | 3 | 333.94 ± 4.75 | +0.22% vs C0 | 196,278 | 1.115 / 1.514 |
| small C2 | 3 | 335.25 ± 4.11 | +0.61% vs C0；+0.39% vs C2serial-stream | 195,505 | 1.113 / 1.531 |
| large C0 | 1 | 339.82 ± 4.12 | 基线 | 192,873 | 2.925 / 5.572 |
| large C1serial | 1 | 343.51 ± 3.07 | +1.09% vs C0 | 190,794 | 2.931 / 5.604 |
| large C2 | 1 | 341.40 ± 5.81 | +0.46% vs C0；−0.61% vs C1serial | 191,999 | 2.930 / 5.654 |
| large C1serial | 3 | 346.30 ± 2.09 | +1.91% vs C0 | 189,251 | 3.034 / 5.758 |
| large C2 | 3 | 347.07 ± 6.32 | +2.13% vs C0；+0.22% vs C1serial | 188,870 | 3.034 / 5.873 |

- N1 small C2 的步时高于 C2serial-stream；N2 接近持平，N3 差异小且方向相反于 N1。运行间波动与差值同量级，不能据此宣称加速或单一成本来源。
- 从 C0 到小模型 N3，peak allocated 增加约 44 MiB；0.43B N3 对照较 C0 增加约 0.11 GiB。提前图确有可测显存成本。
- 目标 Combine 路由非退化：输入 tokens/rank-step 均值 4,096、最大 5,399；每步 rank 最大/平均 token 数比均值 1.229、最大 1.318。每 rank 平均发送约 4.19 MiB，EP group 为 8 ranks。

| N / 模式 | 有重叠 rank-step / 240 | NCCL residency 中位数 | Replay GEMM 中位数 | C2−C1serial 配对差：NCCL residency 中位数 | C2−C1serial 配对差：GEMM residency 中位数 |
|---|---:|---:|---:|---:|---:|
| N=1 C1serial | 0/240 | 0.646 ms | 0.05325 ms | — | — |
| N=1 C2 | 84/240（35.0%） | 0.674 ms | 0.05331 ms | +0.031 ms（均值 +0.085 ms） | +0.00003 ms（均值 +0.00127 ms） |
| N=3 C1serial | 0/240 | 0.714 ms | 0.15922 ms | — | — |
| N=3 C2 | 118/240（49.2%） | 0.791 ms | 0.15981 ms | +0.081 ms（均值 +0.200 ms） | +0.00019 ms（均值 +0.00244 ms） |

交叠时长的 rank-step 中位数为 0（多数样本没有交集）；配对差值的交叠时长 P95 为 N1 0.064 ms、N3 0.166 ms。所有 NSYS 百分位与配对分布都在机器可读摘要中保留。

## 5. 深度分析与机制探讨

**直接观测：**C2 的真实 NCCL 与 FC1 GEMM 在设备时间线上相交，且 N3 的 rank-step 交叠比例与交叠时长尾部大于 N1。C1serial 没有稳定交叠。Replay GEMM 本身的中位总驻留从 N1 约 53 μs 增至 N3 约 159 μs；NCCL Kernel residency 的配对中位增幅也从约 31 μs 增至 81 μs。该现象与增加 Replay 工作量伴随通信侧更长驻留相符，但其均值和尾部分布离散，不能仅凭时间相关性断言因果资源争用。

**正常训练关键路径：**C2 相对 C2serial-stream 没有稳定改善。并发本身也没有造成随 N 增长的单调整步惩罚。小模型 N1 的约 7.06 ms 均值差异与 53 μs Replay GEMM 驻留不在同一数量级，说明不能把端到端差值归为 GEMM GPU 时间；C2noop 接近 C0，表明单独建立空触发路径的成本很小。可能因素包括 rank 尾部、运行间波动、CPU 发射/同步及 Stream 排队，但当前证据无法唯一分解。

**通信等待与消费者边界：**NSYS 输出识别到 NCCL、Replay GEMM、CUDA Event/Stream Wait API，以及部分 trace 中的 Combine 后消费者。修复 correlation ID 跨设备误关联后，仅有带消费者标注的两组 N1 trace 和六组 N3 trace有可用局部样本；其 rank-step 完成到首个标注消费者 Kernel 的中位间隔约为 N1 0.61–0.75 ms、N3 2.93–3.27 ms。消费者 NVTX 覆盖并不完整，这些间隔不能外推为全矩阵结果或整步关键路径暴露量。当前确认存在通信完成后的局部间隔，但不能证明它全部是 GPU 空闲，也不能证明 Replay 能在不争用、不阻塞消费者的条件下合法填满。

**机制解释（待验证）：**随 N 增加的 residency 中位增幅可能来自通信与 GEMM 争用，也可能来自 NCCL rank 等待、调用启动偏斜、Kernel 排队及 trace 中的运行状态差异。GPU SM、HBM、NVLink 硬件计数器未采集，纯网络服务时间不可辨识。P19 应以同一负载成对比较、设备级时间线和 rank 尾部为基础，补充低负载到窗口饱和的工作量点，而不是将 residency 直接解释成可隐藏容量。

## 6. 局限性、决策建议与后续工作

- 训练使用 mock tokens，负载受固定随机 Router 和固定模型限制；专家 token 数已验证非退化，但不代表自然语料的长期路由分布。
- 主要模型为 0.11B；0.43B 仅做有限 N1/N3 性能和正确性复核，没有相应 NSYS trace。
- 正常性能每配置 3 次运行，稳态仅 30 steps；对偶发长尾敏感。step25/28 出现过重复长尾，原始值保留在数据中，未从主统计剔除。
- NSYS 每条件 3 traces、每 trace 10 个稳态 step；Profiler 结果用于 Kernel 与时间线归因，不用于推断正常训练吞吐。`ncclDevKernel_SendRecv` GPU residency 不是纯链路传输时间；未采集 SM 活跃度、显存带宽、NVLink 流量。
- 初次启用 CUDA event completion tracing 的诊断尝试失败：一份 trace 需 SIGINT 才完成，另一份 C2 在 step28 长时间停滞后终止。后续关闭 event completion tracing 后，12 份轻量 trace 均完整退出；失败样本留存但不混入统计。
- Combine 消费者 NVTX 插桩并非所有 trace 都完整，GPU 空闲与关键路径暴露只能部分观测；本阶段不能给出可隐藏 Replay 的关键路径上界。
- 所有配置为短程训练正确性与性能实验，不支持完整收敛等价、通用拓扑推广或训练加速声明。

**决策：P18 PASS，P19 GO（限受控资源竞争特征测量）。**理由是正确性、生命周期、真实并发和 N=1/3 资源时间变化均有重复证据；不代表当前并发策略已带来吞吐收益。P19 优先级：

1. 使用同一大模型和确定输入，对 N=1/2/3/更高真实 checkpoint 数量做交错顺序 C2serial-stream/C2 对照，增加至少 5 次 run，以缩窄正常步时差的不确定区间。
2. 对所有目标 Combine 消费者统一加 NVTX，并在少数 rank 追踪 Event/Stream 等待与首个消费者，确认等待是否位于关键路径；不扩展到全模型张量生命周期跟踪。
3. 若硬件工具允许，在独立诊断中采集 SM/HBM/NVLink 指标，区分设备资源争用与 rank/通信偏斜；同时保留无 profiler 端到端对照。
4. 只有在证实通信等待处于关键路径且 Replay 在消费期限前合法完成时，再测试调度策略；若该条件不成立，停止主动重叠开发。

## 7. 附录：数据溯源与档案索引

| 内容 | 归档数据 / 原始位置 | 关键字段与范围 |
|---|---|---|
| P18 源码与运行器 | 本目录 `p18_entry.py`、`correctness_entry.py`、`p18_launch.sh`、`run_*.sh` | 模式、N checkpoint 选择、rank 计时、路由/生命周期记录、确定性验证 |
| 正确性摘要 | `data/correctness_summary.json`；完整快照位于 `/mnt/si002365wekc/zwx/code/recom/qwen3_bench/results/p18_20261127/correctness/` | 12 份 compare；初始/观测张量 section、元素数、violation；生命周期 JSONL |
| 性能与路由 | `data/performance_summary.json`、`data/communication_summary.json`；原始日志与 telemetry 位于 `/mnt/si002365wekc/zwx/code/recom/qwen3_bench/results/p18_20261127/performance/` | `critical_step_max_rank_ms`、Token/s、peak allocated/reserved、Loss/grad norm、rank token/split/bytes |
| P17 长尾重分析 | `data/p17_step_distributions.json` | 历史每步分布与长尾敏感性；历史没有逐 rank/时钟/功率记录 |
| NSYS 归因 | `data/nsys_analysis_summary.json`；逐 trace JSON 位于 `/mnt/si002365wekc/zwx/code/recom/qwen3_bench/results/p18_20261127/nsys_analysis/` | `nccl_kernel_residency_ms`、`replay_gemm_kernel_ms`、`overlap_ms`、rank start/completion skew、wait API |
| 大型 trace | `/mnt/si002365wekc/zwx/code/recom/qwen3_bench/results/p18_20261127/nsys/` | 12 个稳态 trace；每份 `.nsys-rep` 约 174–175 MB、SQLite 约 432–434 MB；未提交 |
| Profiler 失败尝试 | `/mnt/si002365wekc/zwx/code/recom/qwen3_bench/results/p18_20261127/nsys/small_N1_C1serial_r1_eventtrace_issue/` 与 `small_N1_C2_r1_eventtrace_issue/` | 首份 SIGINT 后 trace 可读；第二份过久停滞并终止；不用于定量汇总 |
| 实验环境 | P17 环境归档及各运行目录的命令/日志 | 环境版本见第 2 节；执行时固定 `CUDA_DEVICE_MAX_CONNECTIONS=2` |
| Git 基线 | P17 `96809ce0a4e63dddc5cc6e4838c510383fcf09ee`；P18 独立分支 `research/p18-moe-ep-replay-20261127` | P18 报告的完整提交哈希及 GitHub 链接见阶段交付记录 |

NSYS 输出经 `analyze_nsys_trace.py` 从 SQLite 按 NVTX rank/step 范围关联 Runtime launch 与 GPU Kernel。分析器对 launch 前出现的 correlation 候选及非目标 GPU Kernel 做了过滤；修正前的消费者负间隔不作为证据。完整梯度/参数张量快照未上传，原始路径见上表。报告中未记录的链路服务时间、硬件计数器和跨数据集结果均为未测量。
