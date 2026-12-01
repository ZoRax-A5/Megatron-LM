# Megatron-LM 主动重计算 × 通信重叠：P0–P20 综合研究报告

## 1. 核心摘要（Executive Summary）

本研究构建了从细粒度按需重计算到主动 Replay 的 Megatron-LM 实验链，并在 Dense DP、TP 与 MoE EP 真实训练路径中分别验证了正确性、GPU Kernel 并发和性能结果。**截至 P20，最扎实的成果是可被后续 Backward 消费的主动计算图，以及 QKV/Expert FC1 在真实分布式训练中的受控验证；尚未建立稳定、可归因的整步训练加速。**对 P21 自动调度器维持 NO-GO。下一项优先实验建议先用低扰动 CPU 采样拆分 Replay 主机准备成本，再以一次适度增大的真实 Expert FC1 负载检验 GPU 工作量是否足以覆盖合法通信窗口。

- 分层选择性重计算覆盖 Dense QKV/FC1 等边界，并扩展到 MoE `moe_fc1`；BF16/TE 的若干配置通过全 rank 数值和缓存生命周期检查。
- P10–P12 证明 QKV Replay 能与真实 DP Reduce-Scatter Kernel 并发，但 P12 显示目标重放与终端 Reduce-Scatter 没有交叠，空钩子及整步差异没有形成可靠加速证据。
- Dense TP 路线在 P13–P15 未闭合候选张量的消费者和合法插入窗口；PP2 的身份追踪也有限，不能据此判断 PP Replay 的可行性。
- P17–P20 在 EP8 证明真实 Dispatch/Combine NCCL 与 FC1 GEMM 可并发；当前小 GEMM 约 53 μs，而 `prefetch()` 主机 wall 约 1.15 ms。P20 将其放在两次 Dispatch API 之间时，后续 probability All-to-All 提交被推迟，五组配对训练未显示稳定收益。

## 2. 实验环境与方法

本报告按科学问题归纳历史阶段，不重新执行实验。只有对应阶段报告已记录的设备、统计口径和结果才列入；缺失数据标记为未测量。历史实验覆盖真实 Qwen3-4B Dense 训练和可控 mock-token MoE，模型规模、并行策略与统计设计并不完全相同，跨阶段数值只作各自负载下的证据，不作为横向性能排名。

| 研究范围 | 代表配置 | 统计边界 |
|---|---|---|
| Dense 细粒度重计算 | Qwen3-4B，8×A100 80GB，TP2/DP4/PP1，BF16/TE，Seq8192/MBS2 的阶段 C 成本测试 | 正常性能多为每配置 3 次独立运行、20 warmup + 30 稳态步；NSYS 独立采集。MBS4 仅容量外推后跳过，非实测。 |
| Dense DP/TP 主动 Replay | Qwen3-4B TP2/DP4，BF16/TE，原生 PP1；DP RS 与 TP All-Reduce 分别诊断 | P10/P11 性能重复较少；P12 每模式 5 次独立运行、每次 10 步。依赖诊断与正常吞吐分开。 |
| MoE EP 基线与并发 | 单机 8×A100 SXM4 80GB，TP1/PP1/EP8，8 experts、Top-2、BF16/TE GroupedMLP、mock tokens；约 0.11B small 与约 0.43B 放大模型 | P17 建立 EP2/4/8；P18–P20 重点为 EP8。性能运行不启用 Profiler，NSYS 只用于时间线与 Kernel 归因。 |
| 软件 | Megatron-LM、PyTorch 2.7 系列、Transformer Engine 2.2、NCCL 2.26.3、NSYS 2025.2.1（适用时） | 具体 patch、启动参数和确定性设置按各阶段附录；不同阶段环境不能假定完全相同。 |

整步耗时、Token/s、CUDA peak allocated/reserved、GPU Kernel 驻留、Kernel 时间交集、CPU NVTX wall 和 CUDA Runtime API 时间是不同测量口径。Profiler 结果不用于替代无 Profiler 吞吐；不同 Stream 的驻留时间存在并行与嵌套，不能直接相加推导整步关键路径。

## 3. 正确性与观测完整性验证

主动 Replay 的正确性条件不是“多执行了一次 GEMM”，而是原始 Forward 保存的输入、参数版本和随机状态对应同一个 checkpoint 实例，提前图随后由该实例的 Backward 消费一次，并在消费后释放。实现中的版本检查、RNG 保存/恢复、单次句柄、缓存注册和 step 边界清理为此提供机制基础；每个阶段仍只对实际覆盖的模块和配置形成结论。

| 证据等级 | 已验证内容 | 结论范围 |
|---|---|---|
| 原型正确性 | P0–P2 单 GPU QKV/小算子比较；P8 BF16/TE QKV；P9/P10/P11 Dense QKV 全 rank 梯度与更新参数对照 | 支持对应配置下的功能正确性，不自动外推到任意 TE 算子、并行组或长期收敛。 |
| Dense 生产训练 | Qwen3-4B TP2/DP4 细粒度策略全 rank 完整梯度分片/参数验证；P10/P11 对主动目标检查 Forward/Replay/Backward 次数 | 对所测参数、数据和训练步有效。P9/P10 部分阶段运行次数或性能重复不足以支持稳定收益。 |
| MoE FC1 | P17 补充建立确定性 EP2 自对照和 FC1 对照；P17 active/P18/P20 对相关主动图执行与消费、缓存清理及 8 rank 完整快照比较 | P18 小模型 N=1/2/3 与 0.43B 有限复核通过；P20 layer1 FC1 × layer3 Dispatch 的 3-step 正确性及 50-step 活缓存断言通过。 |
| 失败及边界 | P17 普通配置独立运行参数容差未通过；P19 后台线程 Replay 造成 RNG/Router/梯度差异；TP/PP 部分检查仅为运行或局部依赖观察 | 失败保留为研究结果；不可通过放宽容差或用局部 trace 替代完整正确性。后台 Python 线程方案禁止沿用。 |

主动图“可正确消费”、Kernel“真实并发”和整步“训练更快”是三个独立命题。历史结果在前两项上有多个 PASS，在第三项上尚无稳健、可归因的 PASS。

## 4. 性能评估与定量测量

### 4.1 细粒度边界的成本

重计算换取的是中间激活空间，代价是重放计算及其主机执行路径。Dense 阶段 C 的同等覆盖对比显示 QKV 边界比 FC1 边界以较低额外步时换得相近显存节省。

| Qwen3-4B 策略 | 覆盖层数 | allocated 节省 GiB | 整步额外时间 ms（相对基线） | 重复口径 |
|---|---:|---:|---:|---|
| QKV | 5 | 0.391 ± 0.002 | 25.55 ± 1.14（+0.43%） | 3 runs，20 warmup + 30 steady |
| QKV | 18 | 1.409 ± 0.001 | 97.58 ± 7.22（+1.66%） | 同上 |
| FC1 | 5 | 0.390 ± 0.002 | 74.93 ± 5.59（+1.27%） | 同上 |
| FC1 | 18 | 1.408 ± 0.001 | 264.88 ± 9.07（+4.51%） | 同上 |

该实验没有观察到实际重放 Kernel 与目标 DP RS 的交集（逐层重放与 37 个梯度桶核对）；它支持重计算边界的成本差异，不支持利用 DP 通信隐藏这些成本。MBS4 约 106.7 GiB 是预筛选外推，未运行。

### 4.2 通信并发和端到端结果

| 路线与代表结果 | 并发 / 依赖观测 | 无 Profiler 整步结果 | 统计解释 |
|---|---|---|---|
| DP RS × QKV（P10/P11） | 固定目标在 DP RS 窗口形成真实 Kernel 交集；P11 第36桶方案 8/8 rank 有 0.238–0.337 ms 交集，完整全 rank 梯度/参数对照通过 | P11 第36桶对 C0 的 3 次差值 +7.0、−1.6、+40.6 ms；中位 +7.0 ms（+0.43%）。P10 4B 各模式为单次短跑，主动模式比基线慢约 4.9–6.1%。 | 并发成立，稳定端到端收益未成立。P12 发现终端 RS 依赖其自身梯度，早期 QKV Replay 不覆盖此依赖尾部。 |
| DP RS × 多任务候选（P12） | 小模型测得 RS/计算 Kernel 交集，但目标重放没有覆盖末端梯度 RS；候选最多约 0.68 ms 的乐观计算容量上界 | 每配置 5 次独立运行，C1−C0 中位 −28.6 ms（−1.72%），空钩子和后触发对照差值方向混合 | 估计上界小于步时波动且未闭合关键路径；多任务 GPU 验证 NO-GO。 |
| TP All-Reduce（P13–P15） | 发现 CUDA Event/Stream 等待，并逐步审计部分 rank 的通信 Kernel；候选输入生产者、结果消费者和 checkpoint 生命周期没有形成全 rank 张量依赖闭环 | 未建立有效的整步性能归因 | 依赖闭环验收 FAIL，当前 Dense TP Replay PoC NO-GO；不是证明 TP 通信永远不能重叠。 |
| EP Combine × FC1（P17–P19） | P17 EP8 C2 两条 trace 14/24 rank-step 有 NCCL/GEMM 交集，串行 0/24；P18 N=1/3 为 84/240、118/240；P19 12 条 trace 复核，N=3 交叠主要来自 layer1，目标 layer3 FC1 为 0 | P17 C2 344.32 ± 4.24 vs C1 330.46 ± 0.61 ms，慢约 4.2%；P18 C2−C2serial-stream 在 small N=1/2/3 分别 +2.14%、−0.04%、+0.39%，0.43B N=1/3 为 −0.61%、+0.22%；P19 五组同 Stream 配对未见稳定整步变化 | 不同阶段对照不同，P17 较大差值未被后续同 Stream 设计复现；不能将旧差值单因归于资源竞争。P19 Combine 消费者仍在两工作完成后约 0.59 ms 才启动，未证明关键路径缩短。 |
| EP Dispatch × FC1（P20） | 8 rank、80 稳态 rank-step 闭合 payload/probability A2A、split 与 FC1 输入；3 条 trace 中 161/240 rank-step 见 payload NCCL × Replay GEMM 交集，交叠中位约 43 μs | 五组无 Profiler 配对未显示稳定整步收益；C0 均值 323.36 ms，Cdispatch 323.48 ms，Cserial-dispatch 325.07 ms，Cdispatch-noop 325.91 ms | GEMM 约 53 μs，`prefetch()` wall 约 1.15 ms；同步调用插在 payload 与 probability A2A 之间，probability A2A 提交间隔 Cdispatch 约 1.340 ms、noop 0.105 ms。具有重要实现约束，但不等于一般性 CPU 瓶颈证明。 |

### 4.3 路线结果的范围

- **DP：**固定桶 QKV Replay 能填入部分异步 RS 的执行时间，但 RS 的终端依赖限制可隐藏上限；没有稳定训练加速结论。
- **TP：**观察到通信 Stream 等待，不足以证明某个已就绪 Replay 可合法提前且收益可达；维持暂停。
- **PP：**P8/P9 研究跨 micro-batch 调度与 PP1 训练顺序；P13/P14 的 PP2 诊断缺少可靠 payload 与 micro-batch 身份匹配，未形成独立 PP2 的数值和性能结论。
- **EP：**真实 Dispatcher、GroupedMLP、路由负载和 All-to-All Kernel 均得到验证。Combine 当前缺少可证明关键路径空隙；Dispatch 的消息闭环通过，但现有同步主机 `prefetch()` 会推迟后续消息提交。

## 5. 深度分析与机制探讨

### 5.1 为什么 Kernel 并发尚未带来训练加速

**直觉上，重叠只节省处于关键路径上的那部分工作；如果被移动工作本来不会阻塞训练，或者触发它本身推迟了其他工作，时间线交叉也不会缩短整步。**当前证据主要展示了局部 Kernel 区间交集，未显示相同数量的关键路径缩短。

直接观察到的事实：

- Dense DP、MoE Combine 和 Dispatch 中都有真实 NCCL/GEMM Kernel 交集。
- 多次正常训练对照没有稳定加速；P18 重 Replay 数也没有形成单调整步惩罚。
- P19 的 Combine 后首个已标注消费者晚于通信与 Replay 完成，串行控制也保留近似余量。
- P20 的 Replay GEMM 远短于其主机调用区间；在目标 Dispatcher 中，主机函数同步运行于两条 A2A API 之间，延迟了第二条调用。

尚不能确认为因果的机制包括 NCCL 等待其他 rank、GPU SM/HBM 争用、Python 或 Autograd CPU 工作、TE/PyTorch C++ 工作及运行间时钟/长尾变化。已有观察说明这些是假设空间，不能从 NCCL Kernel residency 或 `prefetch()` wall 直接选定单一解释。

### 5.2 主机侧 Replay 成本：已测什么、未测什么

P19 的单次 FC1 Replay GEMM 约 53 μs；包围 `prefetch()` 的主机 NVTX wall 约 1.19–1.31 ms。P20 的无 Profiler probe 中 wall 中位数约 1.15 ms、主线程 CPU 时间约 1.14 ms；三条独立 NSYS trace 的 CUDA Runtime API 总时间中位数约 46 μs。`wall − thread_cpu` 中位数约 0.5 μs，但它不是可直接命名为同步等待的量。

因此可以说：当前测量中的大部分 wall 区间发生在线程 CPU 运行时间内，且可见 CUDA Runtime API 时间不足以解释整个区间。**不能据此说这是纯 Python 瓶颈**，因为 Python、Autograd、TE/PyTorch C++ 与其它主机工作尚未拆开。P20 还提供了具体因果路径：该次同步主机调用位于两条 Dispatcher A2A API 之间，第二条 API 的提交被推迟；其概率 A2A residency 同时更长，但无法将 residency 增量全部归因于主机提交延迟或 GPU 资源竞争。

对调度设计的含义是，必须同时衡量可移动 GPU 工作量和使其可运行的主机准备/提交路径。任何未来实现应避免把准备时间放在会阻塞后续通信提交的关键主线程区间，且要保留 RNG、图消费、参数版本和跨 Stream 生命周期语义。

### 5.3 已证实发现、支持性观察与假设

| 类别 | 结论 |
|---|---|
| 已通过正确性验证 | 已有 ProactiveCheckpoint 可保存 RNG/输入及版本信息、构造可微 Replay 图、由对应 Backward 消费并清理；Dense QKV 与受支持 MoE FC1 配置完成全 rank 验证。 |
| 已重复观察 | DP RS、EP Combine、EP Dispatch 上存在真实 GPU Kernel 并发；但相关正常整步对照均未建立稳定加速。 |
| 统计支持的配置内观察 | P18 的同 Stream 对照没有稳定 NCCL 减速或端到端收益；P20 Dispatch 插入主机 `prefetch()` 与后续 A2A 提交间隔增加同时出现。运行单位与 trace 单位应按各报告区分。 |
| 尚未闭环的机制假设 | NCCL residency 的变化究竟来自 rank skew、网络/通信服务、GPU 资源竞争或调度；主机 CPU 工作中 Python/Autograd/TE C++ 各占多少；小 GEMM 是否使竞争信号难以分辨。 |
| 当前被暂停的方案 | Dense TP 主动 Replay 因依赖未闭环而暂停；EP Combine 没有显示关键路径空间；P21 自动调度器未获批准。 |

## 6. 局限性、决策建议与后续工作

### 6.1 研究潜力评估

本工作具有形成系统论文的**研究潜力，但现有证据尚不足以支撑系统性性能优化论文**。最扎实的是端到端训练机制与实验审计链：从 checkpoint 身份和数值正确性，到真实 CUDA Kernel 并发，再到局部消费者和无 Profiler 配对。负结果也有价值：它表明“有并发”不足以推出“有关键路径收益”，并发现主机触发成本可能抵消极短的 GPU Replay 工作。

尚缺的关键证据是：主机准备成本的低扰动成分归因；跨不同 Replay 计算量的可复现竞争曲线；通信完成到真实消费者的全 rank 关键路径关系；至少一类配置中与竞争模型相符的端到端差异，或可推广的明确负结果模型。当前 MoE 主实验为 mock tokens、单机单拓扑和小模型，硬件 SM/HBM/NVLink 指标缺失；因此泛化性和资源因果解释仍有限。

### 6.2 方向比较与优先级

| 方向 | 科研价值 | 实现复杂度 | 实验成本 | 可验证性与复用 |
|---|---|---|---|---|
| A：Replay 主机准备成本归因 | 高。P19/P20 显示约毫秒 wall 对几十微秒 GEMM 的显著尺度差，可直接解释调度机会为何可能被触发开销抵消 | 低到中；先用采样和已有标记，不改训练语义 | 低；同一小模型与现有脚本可复用 | 高。可拆 CPU thread/self、CUDA API、GPU 执行和关键路径，但不能先假定纯 Python 来源 |
| B：更大真实 Expert FC1 负载 | 高。检验小 GEMM 是否缺乏可移动工作量，建立 replay work / dispatch window / token 路由关系 | 中；需放大模型并保持正确性、内存和路由诊断 | 中；需要 GPU 重复训练和独立 trace | 中高。P17 0.43B 可复用，但先前该规模未证明显存收益且运行成本更高 |
| C：换通信原语或拓扑 | 潜在高，但当前 TP 依赖未闭环，跨原语实验需要新的消费者闭环与控制组 | 高 | 高 | 当前可验证性低；不应仅为扩大矩阵而推进 |

**优先选择 A，B 作为 A 后的条件分支。**A 以更低成本直接检验当前最显著的尺度差问题；若发现可识别且可优化的主机路径，再在一个较大真实 FC1 上验证其重要性。此顺序不会提前批准自动调度器，也不会重复已完成的通信矩阵。

### 6.3 下一阶段可直接执行的最小计划（不等于 P21 调度器批准）

1. **A0：复现与插桩基线。** 固定 P20 EP8 small 配置、模型/输入/RNG/Router；保留 C0、Cdispatch-noop、Cserial-dispatch、Cdispatch 的现有语义。新增轻量分段标记，不改 replay 执行路径或集合通信顺序。
2. **A1：分解主机成本。** 使用低扰动按线程 CPU 采样器区分 Python 栈、PyTorch/TE C++ 栈和线程运行时间；同步采集 NSYS CUDA Runtime API/Event/Stream API 与对应 GPU Kernel。单独报告 wall、线程 CPU、采样命中占比、CUDA API 区间、GPU Kernel，不把嵌套区间求和。`cProfile` 只作定性参考，不用其时间做结论。
3. **A2：建立关键路径对照。** 在相同配置做至少 3 次独立诊断和至少 3 次无 Profiler 配对运行；以运行作为重复单位。重点记录 payload A2A 提交、Replay 主机区间、probability A2A 提交、两类 GPU Kernel 与真实 Expert FC1 消费者。若方案改动训练路径，先完成 8 rank 全量梯度、参数、Router、RNG 和缓存生命周期比较。
4. **B 条件试验：仅在 A 结果显示主机路径可规避或足够小后启动。** 选一个已有约 0.43B、EP8、8 expert Top-2 BF16/TE 配置；先测无重算和一个真实 FC1 checkpoint 的 Replay 工作量、显存与路由。只选 N=1 和一个较高但仍在同一 Dispatch 消费窗口前真实可执行的 N，不做搜索。以 Cserial 与并发模式保持同一 Replay 工作量；独立 NSYS 和正常性能分开。
5. **继续/停止门槛。** 继续 B 的条件：能稳定分离主机准备与设备计算；Dispatch 消息和消费者身份闭环；Replay 计算大于当前噪声且由对应 Backward 消费；至少一个候选的准备过程不推迟后续通信提交。只有观察到可重复的关键路径变化或可解释的资源竞争曲线，才另行提案 P21。若主机 CPU 栈仍不可分类、较大 Replay 仍无法避开后续 A2A 提交、或者 Replay 在消费者前有充足余量而不影响关键路径，则停止当前 Dispatch 调度路线，不扩展到其他原语。

## 7. 附录：数据溯源与档案索引

### 7.1 主要报告、设计与源码

| 主题 | 证据入口 |
|---|---|
| 早期主动图原型与 QKV | [`proactive_recompute_20261119`](proactive_recompute_20261119/EXPERIMENT_REPORT.md)、[`proactive_recompute_qkv_20261119`](proactive_recompute_qkv_20261119/EXPERIMENT_REPORT.md)、[`proactive_qwen_training_20261119`](proactive_qwen_training_20261119/EXPERIMENT_REPORT.md) |
| 跨 micro-batch / PP1 | [`P8`](proactive_cross_microbatch_20261119/EXPERIMENT_REPORT.md)、[`P9`](proactive_p9_20261119/EXPERIMENT_REPORT.md) |
| Qwen3-4B 细粒度成本 | [`Qwen4B 阶段 C`](qwen4b_c_20261118/EXPERIMENT_REPORT.md)；容量与环境背景见 [`Qwen4B AB`](qwen4b_ab_20261118/EXPERIMENT_REPORT.md) |
| DP RS / QKV | [`P10`](proactive_p10_20261120/EXPERIMENT_REPORT.md)、[`P11`](proactive_p11_20261120/EXPERIMENT_REPORT.md)、[`P12`](proactive_p12_20261120/EXPERIMENT_REPORT.md) |
| TP、PP2 依赖审查 | [`P13`](proactive_p13_20261124/EXPERIMENT_REPORT.md)、[`P14`](proactive_p14_20261124/EXPERIMENT_REPORT.md)、[`P15`](proactive_p15_20261124/EXPERIMENT_REPORT.md) |
| MoE EP | [`P17 基线`](proactive_p17_moe_ep_20261124/EXPERIMENT_REPORT.md)、[`P17 确定性补验`](proactive_p17_moe_ep_20261124/followup_20261125/EXPERIMENT_REPORT.md)、[`FC1 合法性审查`](proactive_p17_moe_ep_20261124/legality_audit_20261125/EXPERIMENT_REPORT.md)、[`FC1 主动并发`](proactive_p17_moe_ep_20261124/active_fc1_overlap_20261127/EXPERIMENT_REPORT.md)、[`P18`](proactive_p18_moe_ep_20261127/EXPERIMENT_REPORT.md)、[`P19`](proactive_p19_moe_ep_20261130/EXPERIMENT_REPORT.md)、[`P20`](proactive_p20_moe_ep_dispatch_20261130/EXPERIMENT_REPORT.md) |
| 机制与约束文档 | [`layerwise_recompute.md`](../docs/research/layerwise_recompute.md)、[`proactive_recompute_design.md`](../docs/research/proactive_recompute_design.md) |
| 主机/GPU 独立观察 | [`replay_host_gpu_cost_20261130.md`](observations/replay_host_gpu_cost_20261130.md) |
| 当前机制实现 | `megatron/core/tensor_parallel/random.py`：`CheckpointFunction`、`ProactiveCheckpoint`、`ProactiveCheckpointFunction`、`prefetch_recompute()`；`megatron/core/transformer/moe/experts.py`：实验 opt-in 的 MoE FC1 proactive hook。本文基于归档分支源码，不新增默认训练路径。 |

### 7.2 关键数字到原始数据的映射

| 正文结果 | 机器数据 / 关键字段 | 证据边界 |
|---|---|---|
| QKV/FC1 显存与步时 | `qwen4b_c_20261118/` 的 `performance_summary.json`、运行日志；表字段见阶段报告附录 | 3 runs、20+30 稳态；allocated 与 reserved 分开。 |
| DP RS/Replay 并发与训练时间 | P10/P11 `perf_summary.json`、`performance_summary.json`、`poc_summary.json`、NSYS `trace_analysis.json` | 不同阶段重复次数不同；P10 4B 多数是单次短跑。 |
| MoE EP2/4/8 基线和路由 | P17 `performance.json`、`routing.json`、`trace_ep*.json`、`compute*.json` 与逐 rank logs | 初始严格独立运行参数对照失败；后续确定性协议限定在其报告覆盖范围。 |
| P18 N=1/2/3 性能和资源 | `proactive_p18.../data/performance_summary.json`、`communication_summary.json`、`nsys_analysis_summary.json` | 正常性能与 NSYS 分离；NSYS rank-step 不作独立运行重复。 |
| P19 consumer、长尾和同 Stream 比较 | `proactive_p19.../data/performance_paired_summary.json`、`p18_step_tail_analysis.json`、`nsys_analysis/summary.json`、逐 trace JSON | 保留长尾；消费者标注覆盖不完整；GPU 时间交集不能等同设备 idle。 |
| P20 消息闭环与执行间隔 | `proactive_p20.../data/dispatch_records_r3_summary.json`、`nsys_analysis/dispatch_analysis_summary.json`、`host_cost_attribution.json`、`prefetch_cost_summary.json`、`correctness_summary.json` | 80 个稳态 rank-step 记录；3 条 NSYS trace；5 组正常配对；CUDA Runtime API 时间不能代表所有主机函数成本。 |
| 未上传大型证据 | P17–P20 各报告附录所列 `/mnt/si002365wekc/zwx/code/recom/qwen3_bench/results/` 下 NSYS `.nsys-rep`、SQLite 和完整快照路径 | 文件不随 Git 提交；具体目录及文件名以对应阶段报告为准。完整张量快照覆盖其报告说明的元素，但不等价长期训练检查点。 |

### 7.3 阶段与归档说明

P0–P6 在现存档案中主要由细粒度研究设计文档、Qwen3-4B 阶段 A/B/C 与后续 QKV/TE 报告记录；未发现与每个编号一一对应的独立正式报告。因此本报告不补造缺失阶段结论，数值陈述只引用实际存在报告中的测量。P16 未作为本研究阶段结论使用；P17–P20 的阶段编号、补充报告和子目录按实际文件记录。Git 基线：P20 提交 `9c8a41e08c4c621f943caa354bcb6ecac7099e96`；本综合报告由该版本独立分支继续归档。
