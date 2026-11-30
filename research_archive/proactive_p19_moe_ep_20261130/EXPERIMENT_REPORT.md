# P19：MoE EP All-to-All 与主动重计算关键路径及资源竞争归因

## 1. 核心摘要（Executive Summary）

本阶段在单机 8×A100、EP8、BF16/TE 的真实 Megatron MoE All-to-All 路径上，审计 P18 配置并以同 Replay Stream 的串行控制重新比较前向 Combine 与真实 FC1 Replay。**确认了真实 GPU Kernel 并发，但没有测到稳定的通信减速或整步收益；更关键的是，Combine 完成至下游消费者启动之间存在约 3.3 ms 的局部间隔，N=3 的 Replay 通常在消费者启动前约 0.59 ms 已结束。当前负载下，提前执行并发并未显示可减少的关键路径。时机移动实验因后台线程与全局 RNG 状态不安全而未通过正确性门槛，因此 P19 判为 PARTIAL，P20 不进入 Combine 调度器开发。**

- 同 Stream 五组无 Profiler 配对中，N=1 的 C2−串行步时差为 `+0.36±4.62 ms`，N=3 为 `−4.67±7.12 ms`；两组描述性 95% 配对区间都跨过零。
- 12 条独立稳态 NSYS trace 中，C2 出现 NCCL/FC1 Kernel 交叠，串行流为 0；N=3 的交叠主要来自 layer 1 FC1，layer 2 仅少量交叠，目标 layer 3 FC1 未观察到交叠。
- N=3 的 Combine Kernel 完成至首个下游消费者 Kernel 启动中位间隔约 3.32–3.40 ms；Replay 与 Combine 都完成后，消费者仍约晚 0.59 ms 启动。此区间中未观测到的 Kernel 时间不能直接称作 GPU 空闲或可隐藏容量。
- 新增异步时机候选在完整 8-rank 对照中改变路由、梯度及更新后参数；原因与 Replay 在线程中读写进程级 RNG 状态一致。所有未验证的时机变体已停止。

## 2. 实验环境与方法

| 项目 | 配置 |
|---|---|
| 硬件 | 单机 8×NVIDIA A100 SXM4 80GB；EP ranks `[0..7]` |
| 软件 | CUDA 12.9、PyTorch 2.7.0a0+79aa17489c.nv25.04、Transformer Engine 2.2.0+c55e425、NCCL 2.26.3、NSYS 2025.2.1.130 |
| 模型 | 6 层、8 experts、Top-2、TE GroupedMLP、BF16；small MoE，P18 报告记为约 0.11B 参数 |
| 并行 | TP1/PP1/CP1/EP8；运行时 Dense DP=8、Expert DP=1。P18 报告所写 Dense DP=1 与源码/运行时不符 |
| 训练工作量 | Seq=2048、MBS=1、GBS=32；每 rank 每 step 4 micro-batches；每层每 step 前向 4 次 |
| 输入与确定性 | 固定初始化、seed=42、mock tokens、固定 Router 与确定性设置；不启用 CUDA Graph、FP8、offload |
| 通信/连接 | `CUDA_DEVICE_MAX_CONNECTIONS=2`、`NCCL_ALGO=Ring`、`NVTE_ALLOW_NONDETERMINISTIC_ALGO=0`、`CUBLAS_WORKSPACE_CONFIG=:4096:8` |
| N=1 / N=3 | N=1：layer 1 FC1；N=3：layers 1、2、3 FC1。N=3 包含目标 layer 3 Combine 所属层的 FC1，不是三个严格早于目标层的 checkpoint |
| C2serial-stream | Replay Stream 等待目标 Combine 完成后执行相同真实 checkpoint Replay |
| C2 | 同 Replay Stream、相同 checkpoint 和事件路径；允许 Replay 与目标 Combine 的 GPU Kernel 并发 |
| 性能测量 | 每个 N、每种模式 5 次独立 50-step 运行；20 step warmup、30 step稳态；无 Profiler。配对 run-mean 是推断重复单位 |
| NSYS 诊断 | 每个 N、每种模式 3 条独立 trace；每条 30 steps，分析 step 20–29，共 80 rank-step/trace；独立于性能测量 |
| 轻量观测 | 正常训练两模式均开启 GC/topology 日志回调与外部 host/GPU 遥测；不启用 NSYS。该开销在配对两侧一致，但小差值仍需谨慎解释 |

性能 step time 采用各 rank 的同步 step interval，统计每个 run 的均值、中位数、P95 和最大值；Token/s 按每步 65,536 个输入 token 计算。NSYS Kernel 驻留、同设备 Kernel 时间相交、NVTX 主机区间和端到端 step time 是不同口径，不相加推导整步关键路径。

P18 的 checkpoint 选择由 `selected_layers = set(range(1, n_replays + 1))` 确定；目标 Combine 是 layer 3、micro-batch 0。配置审计还确认每 rank 的 Dense DP group 包含全部 8 ranks，Expert DP group 是单 rank。P18 报告中“Dense DP=1”的表述在本报告中更正。

## 3. 正确性与观测完整性验证

| 验证项 | 覆盖与结果 |
|---|---|
| 同 Stream 正常训练对照 | N=1/3 各 5 组配对；每组两模式 50 步。Loss 与 grad norm 各 50/50 步逐值相同，无 NaN 或 skipped iteration |
| 路由与消息输入 | 每组 400 个 rank-step 配对；EP group、input/output splits、shape、dtype、bytes 全部匹配 |
| Cache 生命周期 | N=1 每种模式每次 run 400 个实例；N=3 每种模式每次 run 1,200 个实例；所有既有 C2/串行 run 生命周期检查无错误 |
| 异步时机候选 | `C2serial-async`, N=1, delay=0；初始 8-rank 参数/RNG/优化器状态全匹配。观测时 8 rank 的有效梯度及更新后参数均出现差异，部分 rank 的 output/route 也不同；Loss 与输入梯度匹配。24 个缓存实例均消费并释放 |
| 既有确定性协议 | P18 已对标准 C2 与串行模式完成完整张量协议；P19 对这些模式只增加观测钩子，未改变计算路径。新的异步调用路径未通过上述对照，不能纳入性能候选 |

异步失败的触发路径在后台 Python 线程调用 `ProactiveCheckpoint.prefetch()`；该调用经 `_fork_rng()` 保存并恢复 CPU、CUDA 与 TE RNG tracker 状态，同时主训练线程继续执行模型前向。两线程并发操作进程级随机状态会改变 Router 结果，故此机制被判为不正确。后续 phase-shift 运行在首个配置失败后停止。

## 4. 性能评估与定量测量

### 无 Profiler 的端到端性能

步时单位为 ms。均值、run 内中位数及 run 内 P95 均为 5 个独立 run 统计量的均值 ± 跨 run 标准差；最大值列是 5 个 run 内最大 step 的均值。所有长尾样本均保留。

| N / 模式 | step 均值 ± SD | 每 run 中位数均值 ± SD | 每 run P95 均值 ± SD | 每 run 最大 step 均值 | Token/s | 相对同 N 串行控制 |
|---|---:|---:|---:|---:|---:|---:|
| 1 C2serial-stream | 333.21 ± 4.09 | 321.57 ± 2.77 | 356.12 ± 11.44 | 641.63 | 196,680 | 基线 |
| 1 C2 | 333.57 ± 3.33 | 323.29 ± 3.30 | 355.61 ± 19.12 | 598.84 | 196,470 | +0.11% |
| 3 C2serial-stream | 343.49 ± 5.43 | 325.47 ± 0.76 | 546.83 ± 96.95 | 637.18 | 190,796 | 基线 |
| 3 C2 | 338.82 ± 7.72 | 322.13 ± 5.89 | 492.58 ± 123.18 | 626.72 | 193,425 | −1.36% |
| 1 C0 native replay | 330.47 ± 1.41 | 318.79 ± 0.73 | 344.73 ± 10.03 | 606.32 | 198,311 | 参照 |

| N | 五组配对的 C2−C2serial-stream 差（ms） | 配对差均值 ± SD | 描述性 95% 配对 t 区间（ms） | 判断 |
|---:|---|---:|---:|---|
| 1 | +3.46, +4.53, −0.28, −7.21, +1.29 | +0.36 ± 4.62 | [−5.39, +6.10] | 未见稳定变化 |
| 3 | −13.85, −9.48, +0.41, +3.64, −4.06 | −4.67 ± 7.12 | [−13.51, +4.17] | 均值偏快但区间跨零 |

- N=1 两种模式的 run 均值几乎相同；N=3 的方向虽偏向 C2，但 run 间差异明显，不能声称训练加速。
- P95 的跨 run 波动在 N=3 尤其大。step 21/24/25/28 长尾均保留在计算中，未做异常值删除。
- 遥测显示 N=1 有一组串行 run 的平均 GPU 时钟约 933 MHz，而对应 C2 run 约 1,107 MHz；其余配对大多约 1,110–1,138 MHz。设备状态漂移可能影响小于数毫秒的 mode 差值。

### 独立 NSYS 诊断

下表中 rank-step 比例仅用于描述每条 trace 的观察频率；跨运行结论以每条件 3 条 trace 的 run-level 汇总为单位。

| N / 模式 | 交叠 rank-step（各独立 trace） | 每 trace 交叠率 | trace 内 NCCL 驻留中位数（n=3 均值 ± SD） | trace 内 Replay GEMM 中位数（n=3 均值 ± SD） |
|---|---|---:|---:|---:|
| 1 C2serial-stream | 0/80、0/80、0/80 | 0%、0%、0% | 0.750 ± 0.062 ms | 0.05325 ± 0.00004 ms |
| 1 C2 | 45/80、20/80、9/80 | 56.3%、25%、11.3% | 0.706 ± 0.083 ms | 0.05329 ± 0.00002 ms |
| 3 C2serial-stream | 0/80、0/80、0/80 | 0%、0%、0% | 0.677 ± 0.044 ms | 0.15963 ± 0.00007 ms |
| 3 C2 | 36/80、28/80、20/80 | 45%、35%、25% | 0.684 ± 0.025 ms | 0.15970 ± 0.00001 ms |

三次独立 trace 的 C2−串行驻留 run-mean 差分别为：N=1 `−0.214, −0.023, −0.112 ms`，均值 `−0.116±0.096 ms`；N=3 `−0.091, −0.043, +0.210 ms`，均值 `+0.026±0.162 ms`。Replay GEMM 驻留差均值分别为 N=1 `+0.00080±0.00071 ms`、N=3 `+0.00106±0.00034 ms`。这些 run-level 数量级及符号不支持可重复的通信侧减速结论。

## 5. 深度分析与机制探讨

### 直接观测

目标 Combine 的 NCCL Kernel 位于 CUDA stream 51，Replay GEMM 位于独立 stream 157。NSYS 识别到 `cudaStreamWaitEvent`、`cudaEventRecord`、`cudaEventSynchronize` 和 `cudaStreamSynchronize`；C2 与串行控制都等待 FC1 输入就绪，串行模式还通过事件等待 Combine 完成。SQLite 未保留可直接读取的 Event handle 身份，因此具体 Wait API 与某个 Event 的映射仍有限。

**真实交叠集中在最早层 FC1。**在 N=3 的 240 个 C2 rank-step 中，layer 1 FC1 与目标 NCCL Kernel 相交 84 次；layer 2 相交 14 次；目标 layer 3 FC1 相交 0 次。串行控制所有层交叠为 0。N=1 的 layer 1 相交 74/240 次。P18 中 N=3 包括目标 layer 3 自身 FC1，这一点不应误写成三层都在目标 Combine 前完成。

各 trace 的 rank 间 NCCL Kernel 启动偏斜中位数约 0.62–0.88 ms，而完成偏斜约 0.011–0.018 ms。C2 下 Replay GEMM 的 API 到 GPU 启动中位延迟约 0.009–0.010 ms；NCCL 的该延迟多数约 0.010 ms，个别 N=1 trace 更高。较大的 rank 到达偏斜与各 rank 接近同时完成，说明 NCCL Kernel 驻留可能包含对端到达等待；这不是链路服务时间的直接测量。

P18 派生 trace 曾因 correlation ID 跨主机线程复用而把后续 NCCL Kernel 误接到较早 Combine。本报告用“同进程最近的先行 launch API”重新关联全部 12 条 trace。更正后的驻留分布用于本报告；更新后的逐 trace JSON 保留了每个 GPU Kernel 的时间戳、stream、launch API 与 NVTX 身份。

### Combine 消费者与局部关键路径

真实下游 Tensor 消费者由 Combine 后的 `combine_postprocess` NVTX 范围定位，并关联其首个 GPU Kernel。按独立 trace 计算，每条 trace 的 rank-step 消费者间隔中位数再取均值 ± SD：N=1 C2 为 `0.764±0.124 ms`、串行为 `0.746±0.062 ms`；N=3 C2 为 `3.351±0.042 ms`、串行为 `3.417±0.052 ms`。间隔中未观测到 Kernel 的时间在 N=3 约 `3.18±0.06 ms`（C2）与 `3.23±0.06 ms`（串行），但它只表示 Kernel 时间线未见已关联 Kernel，不等同设备整体空闲。

把 Replay 的最后一个相关 Kernel 也纳入后，N=3 C2 的 NCCL 完成至 Replay 最后 Kernel 结束 pooled 中位数约 2.70 ms；但 Replay 与 NCCL 都完成后，首个消费者仍有 `0.592±0.005 ms` 才启动。串行控制的对应余量为 `0.595±0.002 ms`。N=1 两模式的余量分别为 `0.625±0.014 ms` 与 `0.618±0.029 ms`。**C2 并发没有缩短下游消费者时刻；观察到的 Replay 通常已在消费者启动前完成，且串行控制也留有近似的余量。**

### Replay 资源与主机发射成本

FC1 GEMM GPU 执行时间约 53 μs/层；N=3 三个 GEMM 合计约 0.160 ms。与之相比，NVTX 包围的每个 `prefetch()` 主机 wall range 均值约 1.19–1.31 ms；N=3 三次调用累计约 3.8 ms。该 wall range 包含 Python/Autograd/TE 调用及可能的主机等待，不能当作纯 CPU self-time，但它显示计算任务在 GPU 上很短，提交图和发射所占的同步窗口更长。

这也解释了为什么 layer 1/2/3 的 Replay GEMM 在 GPU 时间线上分散出现：它们不是连续的 0.16 ms 工作，而是由训练线程顺序调用三次 Prefetch，中间隔着约毫秒的主机调用间隔。C2 与 C2serial-stream 都经过同一组主机调用，所以两者的整体性能接近；单独改变 Combine 完成事件门控并未改变这些调用成本。

### 长尾来源及因果边界

P19 的 C0 复核中，三次运行都在记录 step 28 出现 575–628 ms 的同步 step interval；每个 rank 同步记录到 generation-2 Python GC，单次 231–274 ms。step 25 的 N=1 C2/串行以及 step 21/24 的 N=3 多次出现相同量级 GC；在可靠记录的运行里，长尾跨多个 rank 同时出现，rank timer spread 小于 0.2 ms。

这与 P18 重复的固定长尾位置及其量级一致，说明 Python GC 与多个长尾高度吻合。它不是 C2 特有：C0、C2 和串行控制均出现。计时器、Python host-step 与 GPU 工作的区间有重叠，GC 回调的毫秒数不能直接与 GPU kernel 驻留简单相加。

### 机制判断

- **实测：**C2 有真实 GPU Kernel 时间交集；C2−串行 NCCL 驻留差在 N=1 为负、N=3 正负混合；Replay GEMM 差值约 1 μs。
- **实测：**N=3 下 Replay 与 Combine 都结束后，消费者仍有约 0.59 ms 才启动，且串行与并发余量相近。
- **推测：**部分 NCCL 驻留可能来自 rank 到达不齐，而非 GPU 资源服务变慢；现有 Nsight 数据不能分离传输、对端等待与设备调度。
- **推测：**N=3 Prefetch 的主机发射间隔使后两层难以进入约 0.7 ms 的主要 Combine Kernel 窗口；但 Replay 已在消费者前完成，当前负载缺少可证明的关键路径收益。

硬件 SM、HBM 与每次 EP All-to-All 的 NVLink 流量计数未获得。整机累积 NVLink Tx/Rx 计数会混合模型所有通信，不能归因到目标 Combine。

## 6. 局限性、决策建议与后续工作

- 负载使用固定 mock tokens 和固定 Router，不能代表自然语料训练中长期专家分布。
- 只覆盖单机 8×A100、TP1/PP1/CP1/EP8、一个小模型与前向 Combine；未测其他拓扑或通信原语。
- NSYS 的“Kernel 未观测区间”不证明设备 idle；Kernel 驻留不是纯网络时间，Event handle 级映射也未保留。
- NSYS 每条件只有 3 条独立 trace、每条 10 个稳态 step；rank-step 数据是 trace 内重复测量，不作为独立样本推断。
- 性能对照每条件 5 次运行、30 个稳态 step；设备时钟存在运行间变化。所有长尾保留，P95 对偶发停顿敏感。
- 异步 Replay 时机候选未通过完整 8-rank 数值协议。不能进行 early/mid/late/after timing sweep，也不能宣称已验证这些启动时机。
- P18 曾用 C2 与 Compute Stream 上的 C1serial 比较。P19 的严格同 Replay Stream 对照不复现稳定的 C2 步时惩罚，因此 P18 的约 4.2% 差异仍没有被唯一归因。
- 有一次 N=3 C2 rep3 启动遇到源码读取时的语法错误，日志保留；统计使用成功的 retry1。NSYS 12 条 trace 均成功完成。

**阶段判断：P19 PARTIAL。**P18 配置修正、五组同 Stream 性能对照、真实 Kernel 交叠及 Combine 后消费者局部分析均完成；时机变化因 RNG 竞争未通过正确性，资源竞争对关键路径的因果实验未完成。

**P20：NO-GO（针对 EP8 Combine × FC1 自动/主动调度器）。**当前没有显示 Combine 期间稳定的通信减速，也没有显示并发能缩短消费者时刻；Replay 已在消费者前完成，且串行控制保留相似余量。建议在单独规划的窄范围阶段重新审查前向 Dispatch 的真实依赖和消费者时刻，再决定是否进入调度策略研究；不沿用未经正确性验证的后台线程路径。

## 7. 附录：数据溯源与档案索引

| 证据 | 仓库内文件或本地原始路径 | 字段/范围 |
|---|---|---|
| 基线提交及配置更正 | P18 基线 `5670a37dc3a0bea07cf88f0ede870ccaf3ba8da4`；`data/p18_configuration_audit.json` | 8 ranks、进程组成员、Dense DP/Expert DP、更正后的 N1/N3 层号 |
| P18 性能与长尾重分析 | `data/p18_performance_reanalysis.json`、`data/p18_step_tail_analysis.json` | 全部历史 run step 分布、P95/max、长尾步号；未删除异常样本 |
| P19 正常性能 | `data/performance_paired_summary.json`；原始 run 位于 `/mnt/si002365wekc/zwx/code/recom/qwen3_bench/results/p19_20261130/performance/` | N=1/3 五组配对、30 稳态样本/run、run-level mean/median/P95/max、时钟/功耗、GC 回调 |
| 路由与训练日志 | `data/route_lifecycle_validation.json`、`data/training_log_validation.json` | 400 rank-step 路由输入匹配/组；50-step Loss/grad norm 差异数 |
| 异步时机失败 | `data/phase_schedule_failure.json`；张量快照目录 `/mnt/si002365wekc/zwx/code/recom/qwen3_bench/results/p19_20261130/phase_correctness/C2serial-async_N1/` | 8-rank 全张量 violation section、24 缓存实例；其余 phase sweep 在失败后停止 |
| 12 条 NSYS 关联数据 | `data/nsys_analysis/summary.json` 与同目录 `small_N*_{C2,C2serial-stream}_r*.json`；原始 trace/SQLite 位于 `/mnt/si002365wekc/zwx/code/recom/qwen3_bench/results/p19_20261130/nsys/` | 每 trace 80 rank-step；NCCL/Replay Kernel 时间、交叠、stream、API→GPU 启动延迟、rank skew、消费者 gap 与下游 Kernel |
| Replay 主机区间 | `data/replay_cpu_ranges.json`；同上 NSYS SQLite | 每 layer `P18_REPLAY` NVTX host wall range，按三条独立 trace 汇总；不是 CPU self-time |
| 代表性局部时间线 | `figures/representative_ep8_combine_timeline.svg`；生成器 `plot_event_window.py` | small N3、C2、rank 0、step 20；GPU Kernel 与 Replay host NVTX 分开画出 |
| 分析与实验脚本 | `p18_entry.py`、`run_paired_performance.sh`、`run_performance_resume.sh`、`run_c0_tail_diagnostics.sh`、`run_nsys_matrix.sh`、`analyze_nsys_trace.py`、`summarize_nsys_matrix.py`、`summarize_replay_cpu_ranges.py`、`run_phase_correctness.sh` | 默认训练模式不启用异步 Replay；P19 观测逻辑与实验开关只在本档案副本中 |
| 大型原始材料 | `/mnt/si002365wekc/zwx/code/recom/qwen3_bench/results/p19_20261130/` | NSYS traces/SQLite、各 rank 完整张量快照、运行日志；未提交 Git |
| 软件环境与源码状态 | P18 报告和运行目录；本分支从 P18 commit 创建 | P19 工作树 `Megatron-LM-p19`，分支 `research/p19-moe-ep-critical-path-20261130`；其他 worktree 未改动 |

逐 trace 分析先按 Nvtx rank/step 窗口过滤，再把每个 GPU Kernel 关联到同进程中最近的先行 launch API，以避免跨线程重复 correlation ID 将后续 Kernel 错挂到目标 Combine。NSYS JSON 保留全部目标 Kernel 时间戳；统计中的 GPU “未观测 Kernel”间隔只代表被采集的 CUDA Kernel 区间并集之外的时间。
