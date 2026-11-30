# P20：MoE EP Dispatch 与 Activation Recomputation 依赖及执行窗口研究

日期：2026-11-30
分支：`research/p20-moe-ep-dispatch-20261130`
阶段结论：**P20 PASS（仅对本配置的依赖与执行窗口验证）；P21 NO-GO（暂不开发调度器）**

## 1. 核心摘要（Executive Summary）

本阶段在 8×A100、EP8、6 层 BF16/TE MoE 训练中，追踪了 layer 3/micro-batch 0 的两条原生 Dispatch All-to-All，从消息、进程组、张量存储到 Expert FC1 首个 GEMM，并验证同一 micro-batch 的 layer 1 FC1 Replay 可在主线程合法触发。Cdispatch 的 Replay GEMM 与 token-payload NCCL Kernel 在 3 条独立 NSYS trace 中共 161/240 个 rank-step 样本发生真实交叠，然而 Replay 的主机准备区间约 1.2 ms，远长于约 53 μs 的 Replay GEMM；当它插入两条 All-to-All API 之间时，会把 routing-probability A2A 的主机提交推后。五组无 Profiler 配对训练未显示稳定整步收益。因此 P20 对窄范围依赖与并发验证判为 PASS；P21 不进入调度策略开发，先改变可移动工作量或通信候选。

- **消息依赖闭环成立：**全部 8 rank、80 个稳态 rank-step 中，两条 A2A 的 split 向量匹配，Dispatch 输出与 TEGroupedMLP 输入 storage 一致；payload 对应 FC1 输入。
- **真实并发成立：**Cdispatch 与 payload NCCL 交叠，三次 trace 共 161/240 rank-step；Cserial 与 Cdispatch-noop 均为 0/240。
- **提交时机有代价：**Cdispatch 的两条 A2A NVTX 调用区间之间中位空档约 1.34 ms；Cdispatch-noop 为 0.105 ms。概率 A2A 的 NCCL residency 中位数均值分别约 0.811 ms 与 0.227 ms。
- **端到端加速未证明：**五组交错配对中 Cdispatch 比 Cserial 平均快约 1.59 ms（约 0.49%），描述性配对 95% t 区间为 −6.82 至 +3.63 ms，包含零。

## 2. 实验环境与方法

| 项目 | 配置 |
|---|---|
| GPU | 8× NVIDIA A100-SXM4-80GB，80 GiB/卡，驱动 570.172.08 |
| 软件 | PyTorch 2.7.0a0+79aa17489c.nv25.04、CUDA 12.9、NCCL 2.26.3、Transformer Engine 2.2.0+c55e425、NSYS 2025.2.1 |
| 模型 | 6 层、Hidden 512、Expert FFN 2048、8 Experts、Top-2、BF16、TE Grouped GEMM，约 0.11B 参数（沿用 P17 small 模型口径） |
| 训练 | Seq 2048、MBS 1、GBS 32、学习率 1e-4→1e-5、mock tokens、seed 42、确定性模式 |
| 并行 | TP1/PP1/CP1/EP8；Megatron 运行时组为 Dense DP=8、Expert DP=1；每 rank 每步 4 个 micro-batch |
| 通信 | 原生 `MoEAlltoAllTokenDispatcher`；metadata All-Gather 和 payload/probability 两条 EP NCCL All-to-All |
| C0 | 原生按需 checkpoint，无 Proactive prefetch |
| Cdispatch-noop | 建立 Replay Stream/ready-done Event 路径，不执行 Replay GEMM |
| Cserial-dispatch | 完成两条 Dispatch A2A 提交后，在同一实验 Stream 路径执行 layer 1 FC1 Replay |
| Cdispatch | payload A2A API 返回后、probability A2A 提交前，在 Replay 路径执行 layer 1 FC1 Replay |

TP、PP、CP、Dense DP、Expert DP 成员、rank 输入 token 数及 micro-batch 数来自训练运行时记录，不由 EP Size 推断。GPU 互联拓扑没有在 P20 采集，未记录 NVLink/NVSwitch 拓扑计数。

运行时各 rank 的 Dense DP 与 EP 组成员均为 `[0…7]`；Expert DP 为各自 rank 的 singleton。目标 metadata gather 使用 NCCL ProcessGroup 名称 72，TP group 大小为 1（名称 64）；两条 All-to-All 使用 EP ProcessGroup 名称 63。PP/CP degree 均为 1。

正常性能运行关闭 NSYS 与 cProfile，每次 50 步，前 20 步预热、后 30 步统计。每步 tokens 为 GBS×sequence length，即 65,536。步时取 Megatron 训练日志的 `elapsed time per iteration`；此处是单个 logger 输出值，并非单独捕获的逐 rank max。NSYS 独立采集 3 次 Cdispatch、3 次 Cserial-dispatch、3 次 Cdispatch-noop trace，每 trace 分析 10 个稳态步骤。NSYS 的 rank-step 观测只用于 trace 内描述，独立 trace/run 才是重复单位。

## 3. 正确性与观测完整性验证

| 对照 | Rank 覆盖 | 初始状态元素 | 更新后观测元素 | 不同元素/容差违规 | Replay 实例生命周期 |
|---|---:|---:|---:|---:|---|
| Cdispatch vs C0 | 8/8 | 327,807,872 | 868,106,248 | 0 / 0 | 24 个实例均消费并释放 |
| Cserial-dispatch vs C0 | 8/8 | 327,807,872 | 868,106,248 | 0 / 0 | 24 个实例均消费并释放 |
| Cdispatch-noop vs C0 | 8/8 | 327,807,872 | 868,106,248 | 0 / 0 | 24 个实例均消费并释放 |

比较覆盖模型初始参数、优化器状态、输入、输出、Loss、Router 结果、Expert 输入梯度、有效梯度、更新后参数和 RNG。容差规则为 `absdiff > 1e-5 + 1e-2 × abs(reference)` 时记为违规；本次所有比较元素逐位相同，不需要调整容差。每种模式 3-step correctness run 中，8 rank 的 layer 1/micro-batch 实例均只触发一次对应主动图并由 Backward 消费；后续 50-step 训练在每步结束执行 live-checkpoint 断言且无残留。

观测覆盖方面，NSYS 对 Cdispatch/Cserial-dispatch 每条 trace 的 10 个稳态 step ×8 rank 建立了消息与 kernel 映射；Cdispatch-noop 也有三条 trace。C0 只有一条短 Gate A trace（3 个 step），用于原生消费者参考，不作为独立性能重复。

## 4. 性能评估与定量测量

| 模式 | 独立正常运行 | 步时均值 ± 运行间 SD | 每运行 P95 的均值 | Tokens/s 均值 | 相对 C0 步时 |
|---|---:|---:|---:|---:|---:|
| C0 | 3 | 323.36 ± 0.75 ms | 342.57 ms | 202,672 | 基线 |
| Cdispatch-noop | 3 | 325.91 ± 3.89 ms | 348.90 ms | 201,106 | +0.79% |
| Cserial-dispatch | 5 | 325.07 ± 5.50 ms | 353.88 ms | 201,651 | +0.53% |
| Cdispatch | 5 | 323.48 ± 3.29 ms | 348.06 ms | 202,616 | +0.04% |

Cdispatch 与 Cserial-dispatch 采用 5 组交错顺序独立配对。Cdispatch−Cserial 的各组步时均值差为 +4.78、−4.46、−0.43、−6.14、−1.73 ms；配对均值 −1.59 ms、配对 SD 4.21 ms、描述性配对 95% t 区间 [−6.82, +3.63] ms。运行间波动大于均值差，不能据此宣称加速。

| NSYS 模式 | 独立 trace 数 | Payload NCCL residency 中位数均值 | Probability NCCL residency 中位数均值 | Replay GEMM 中位数均值 | 有 Replay/payload Kernel 交叠 |
|---|---:|---:|---:|---:|---:|
| Cdispatch | 3 | 0.755 ms | 0.811 ms | 0.0533 ms | 161/240 rank-step |
| Cserial-dispatch | 3 | 0.800 ms | 0.155 ms | 0.0532 ms | 0/240 |
| Cdispatch-noop | 3 | 0.766 ms | 0.227 ms | 0 ms | 0/240 |

此表的 residency 是 GPU Kernel 的 start/end 驻留区间，并非纯网络传输时间。跨 trace 的 Replay/payload Kernel 交叠时长中位数均值约 0.043 ms。Cdispatch 相比 Cdispatch-noop 的 probability A2A NCCL Kernel 启动偏斜中位数均值约 0.953 ms 对 0.232 ms；完成偏斜分别约 0.0012 ms 与 0.0011 ms。

| 目标 Dispatch 消息 | Process Group | 输入规模 | 输出规模（观测范围） | 消费关系 |
|---|---|---|---|---|
| metadata gather | NCCL PG，rank 0–7；本地 PG 名称 72 | `[8] int64`，64 B | `[64] int64`，512 B | 路由 split 元数据 |
| token payload A2A | EP NCCL PG，rank 0–7；本地 PG 名称 63 | `[4096,512] BF16`，4 MiB/rank | 2,176–5,743 rows（2.23–5.88 MB） | 输出 storage 与 dispatch 后 TEGroupedMLP 输入 storage 在 80/80 rank-step 相同；FC1 首 GEMM 消费者被识别 |
| routing probability A2A | 同一 EP NCCL PG | `[4096] BF16`，8 KiB/rank | 2,176–5,743 values（4.35–11.49 KiB） | 不作为 FC1 GEMM 的矩阵输入；后续 Expert 输出加权/Combine 路径使用 |

80/80 rank-step 中 payload 与 probability 两条调用的 send/receive split 向量完全一致，source split 总和均为 4,096。采样路由下，跨 8 个 EP rank 的 routed assignment 最大值/均值中位数为 1.278，最大为 1.402；每一步的专家负载 CV 中位数为 0.244。Dispatch split 总和与实际输出行数一致，本实验配置未观察到 Token Dropping。

| Replay 主机/显存测量 | Cdispatch | Cserial-dispatch | 口径 |
|---|---:|---:|---|
| Prefetch wall 中位数 | 1.148 ms | 1.142 ms | 5 次正常运行的稳态 rank-step 汇总 |
| 主线程 CPU 中位数 | 1.146 ms | 1.141 ms | 同上；不是 Python self-time |
| wall−thread CPU 中位数 | 0.00051 ms | 0.00053 ms | 线程 off-CPU 粗略估计，非纯等待时间 |
| NSYS CUDA Runtime API duration 总和中位数 | 0.0461 ms | 0.0465 ms | 3 次独立 trace；嵌套在 wall 区间内，不可与之相加 |
| Replay graph saved tensors | 22.97 MB 中位数 | 22.97 MB 中位数 | 4,000 个实例日志；不是相对 C0 的峰值显存净收益 |
| 缓存存活时间 | 50.6 ms 中位数 | 50.6 ms 中位数 | 同上 |

每次 50-step 正常运行的最终 Loss 和 grad norm 均相同，分别为 0.4798779 与 0.341。实际每步显存峰值的 C0 对照没有采集，故不报告净峰值显存节省。

## 5. 深度分析与机制探讨

**直觉上，Dispatch 窗口是否有用，取决于两件事：数据消费者还在等什么，以及 Replay 触发过程是否会推迟后续消息提交。**本实验中的两条 All-to-All 是顺序发起；把 Replay 插在二者之间，即使 GEMM 与第一条 NCCL Kernel 交叠，也会让主线程晚些提交第二条消息。

**直接实测结果**

- 源码调用顺序为 metadata gather、token payload A2A、routing probability A2A、dispatch postprocess，再进入 TEGroupedMLP。NSYS 识别 metadata NCCL Kernel 为 `ncclDevKernel_AllGather_RING_LL`，两条 A2A 均为 `ncclDevKernel_SendRecv`。目标 GPU stream ID 分别为 metadata 47、A2A 51；Replay GEMM 与 layer 3 首个 Expert FC1 GEMM 均在 TE GEMM stream 157。stream ID 是每个进程上下文中的观测值。
- Cdispatch 将同一线程的 `prefetch()` 放在 payload API 与 probability API 之间。两条 API 对应 NVTX 区间间隔中位数均值为 1.340 ms；Cdispatch-noop 为 0.105 ms，Cserial-dispatch 为 0.045 ms。Cdispatch 中 Replay GEMM 确实和 payload NCCL 有交集，但没有和 probability NCCL 交集。
- Cdispatch 的首个 layer 3 Expert FC1 GEMM 在 probability NCCL 完成后约 0.019 ms 启动；Cdispatch-noop 约 0.019 ms。Cserial-dispatch 中该间隔约 0.942 ms。原生 C0 单 trace 的 payload 完成到首 GEMM 中位数约 0.170 ms。
- 三条 Cdispatch trace 中，目标 Replay GEMM 均在 `prefetch()` NVTX 主机区间结束前完成；Kernel 完成到该区间结束的中位数约 0.55 ms。此观测说明当前小 GEMM 的设备工作在触发函数返回前已结束，不保证更大算子或不同 TE stream 实现具有相同次序。
- Replay GEMM 的主机区间中位数约 1.2 ms。独立 NSYS trace 中，区间内 CUDA Runtime API 调用时间总和中位数约 46 μs，主要是 Kernel launch 和 Event API；没有捕获到与该 1.2 ms 相称的长 CUDA Runtime API 阻塞。

**机制解释与边界**

- 同一 rank 的 stream ID 表明 Replay GEMM 与后续 TE Expert FC1 GEMM 落在同一 TE GEMM stream，CUDA stream 顺序会使后者排在 Replay 之后；Replay 与通信并发不等于 Replay 也能与 Expert GEMM 并发。
- Cdispatch 的 probability NCCL residency 与 rank 启动偏斜均高于 Cdispatch-noop，而完成偏斜仍约 1 μs。结合 1.2 ms 的同步主机准备以及调用顺序，这与部分 rank 较晚提交第二条 A2A 相符；但 Kernel residency 还包含 NCCL 内部调度和等待，现有 trace 不能把其增量全部归因给 rank 到达延迟或 GPU 资源竞争。
- Cdispatch 把部分主机准备放到了 payload NCCL 执行期间，因而 FC1 消费者不再像 Cserial 那样在 probability NCCL 完成后长时间等待；但它也推迟 probability A2A 提交。五组正常配对没有显示这两种影响合起来缩短整步时间。
- P20 没有捕获底层 NCCL communicator 指针、NVLink 字节计数或 CUDA Event 对象身份到具体 consumer 的完整句柄映射。可确认的是 Megatron ProcessGroup 名称、成员、NCCL backend、Kernel identity 和 Kernel 时间线；对更细的网络传输服务时间与 Event handle 闭环保持未知。

## 6. 局限性、决策建议与后续工作

- 结论只适用于本机、EP8、Top-2、mock tokens、小模型、layer 1 FC1 Replay × layer 3 Dispatch；不覆盖不同真实数据、序列长度、专家数、节点拓扑或更大 FC1。
- 训练 step time 来自 Megatron 单 logger 输出而非逐 rank max；独立运行 n=5 的配对区间较宽。NSYS n=3 是机制诊断，profiler 结果不作为吞吐数字。
- `prefetch()` 的线程 CPU 和 CUDA Runtime API 时间已分开测量，但纯 Python、Autograd、TE/PyTorch C++ 的 CPU self-time 未分离。`wall−thread_cpu` 不能直接解释成同步等待。
- C0 只有一次短 NSYS trace；其中 24 个 rank-step 有 23 个 probability NCCL Kernel 成功关联。C0 vs 主动 Replay 的正式独立配对性能区间没有建立。Cdispatch-noop 有 3 次诊断 trace 和 3 次正常运行。
- `saved_tensor_bytes` 与缓存寿命有测量，但没有匹配的 C0 allocated/reserved 峰值，因此显存净收益未知。GPU 硬件计数器、NVLink traffic 和底层 communicator pointer 未采集。
- 第一次 Cdispatch 功能启动因 P20 harness 的 `replay_stream` 作用域错误在训练前失败；修正作用域后，全量正确性与其余实验通过。失败项保留在归档数据中。

**决策：P20 PASS（范围受限）；P21 NO-GO（暂不进入策略开发）。**本轮已证明同线程 Replay 能合法形成短暂 NCCL/GEMM 并发，但该 Replay 的 GPU 工作仅约 53 μs，主机准备约 1.2 ms，并推迟第二条 A2A 的提交；没有稳定整步收益，也没有足够证据把通信 residency 增量归因成可利用的 GPU 资源窗口。

后续按优先级：

1. 先在更大的 Expert GEMM 或较重 payload 下复验，验证可移动 GPU 工作能否覆盖主机准备成本；如窗口仍不够，停止本 Dispatch 路线。
2. 若继续做时间线归因，补采低扰动 CPU sampling、逐 rank A2A host submit timestamp 与 NCCL/stream Event handle 关系，并单独采集 NVLink 计数；不得再用 cProfile wall 直接估计 Python self-time。
3. 只有新负载同时显示可观 Replay 计算量、低提交延迟、可归因的关键路径等待及重复训练收益潜力，才建议重开 P21 调度研究；否则评估其他通信原语。

## 7. 附录：数据溯源与档案索引

| 证据 | 仓库归档或本地原始位置 | 用途 |
|---|---|---|
| 分支基线 | `research/p20-moe-ep-dispatch-20261130`，基于 P19 `a5a638a3dc14883b0f309c23cdf8337a1cd814bb` | 研究隔离与复现基线 |
| 运行环境 | `data/environment.json` | 软件、GPU 与 driver 版本 |
| 完整正确性逐 rank 比较 | `data/correctness_layer1_Cdispatch.json`、`Cserial-dispatch.json`、`Cdispatch-noop.json`；汇总 `data/correctness_summary.json` | 全元素与容差结果 |
| Dispatch 消息身份、split、storage | `data/dispatch_records_r3_summary.json` | 80 个稳态 rank-step 的消息与 Tensor 对应 |
| GPU kernel/API 分析 | `data/nsys_analysis/layer1_C*.json`、`.summary.json`、`dispatch_analysis_summary.json` | 每 rank-step Kernel、CUDA Runtime API、Stream 和依赖间隔 |
| GPU 时间线图 | `figures_dispatch_timeline.svg` | rank 0/step 20 的 Cdispatch/Cserial Kernel 时间线 |
| 正常性能统计 | `data/performance_paired_summary.json` | 5 组配对及 C0/noop context runs |
| 主机时间拆分 | `data/host_cost_attribution.json`、`data/prefetch_cost_summary.json` | wall、thread CPU、CUDA Runtime API、扰动说明 |
| 缓存显存记录 | `data/prefetch_memory_summary.json` | saved tensor bytes 与存活时间；不代表净峰值收益 |
| 失败记录 | `data/failed_attempts.json` | 初次 harness 启动失败及修正 |
| 核心实验入口 | `p20_dispatch_entry.py`、`p20_launch.sh` | P20 本地插桩和实验开关；Megatron 默认源码路径未修改 |
| 复现脚本 | `run_correctness_pair.sh`、`run_dispatch_profile_matrix.sh`、`run_paired_performance.sh`、`run_context_performance.sh`、`run_prefetch_cpu_probe.sh` | 正确性、NSYS、正常性能和主机计时 |
| 分析脚本 | `analyze_dispatch_trace.py`、`summarize_dispatch_analysis.py`、`summarize_dispatch_records.py`、`summarize_p20_performance.py`、`summarize_prefetch_cost.py`、`plot_dispatch_timeline.py` | 从原始 trace/log 生成统计与图表 |
| 本地大型 NSYS 证据 | `/mnt/si002365wekc/zwx/code/recom/qwen3_bench/results/p20_20261130/nsys_dispatch/`；C0 Gate A 在 `/mnt/si002365wekc/zwx/code/recom/qwen3_bench/results/p20_20261130/gate_a_dispatch/ep8_dispatch_r1/` | `.nsys-rep`、SQLite、逐 rank 日志未上传 |
| 本地正常性能与张量快照 | `/mnt/si002365wekc/zwx/code/recom/qwen3_bench/results/p20_20261130/performance/`、`/mnt/si002365wekc/zwx/code/recom/qwen3_bench/results/p20_20261130/correctness/` | 训练日志、逐 rank CPU 计时、完整张量快照未上传 |
| 初始主机计时 probe | `/mnt/si002365wekc/zwx/code/recom/qwen3_bench/results/p20_20261130/prefetch_cpu_probe/` | 10-step、无 Profiler 的 wall/thread CPU 计时 |
| 独立观察记录 | `research_archive/observations/replay_host_gpu_cost_20261130.md` | P19/P20 Replay 主机与 GPU 成本长期观察 |

仓库只保存机器可读汇总、分析脚本和图表。原始 trace/SQLite 及完整张量快照保留在本地路径；P20 新增代码位于归档入口，没有修改 Megatron 常规训练源码。
