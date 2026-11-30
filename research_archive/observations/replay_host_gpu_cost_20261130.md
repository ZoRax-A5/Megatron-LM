# 观察记录：主动 Replay 的主机区间显著长于 GPU Kernel

**首次记录：2026-11-30。**本记录独立于 P20 的 Dispatch 结论；后续报告可引用并补充更细的 CPU 与 CUDA API 归因。

## 观察

P19 在 EP8、BF16/TE、small MoE 配置中，FC1 Replay 的 GPU GEMM 单次驻留约 53 μs；NSYS 中包围 `ProactiveCheckpoint.prefetch()` 的主机 NVTX wall range 中位数约 1.23–1.27 ms（按 layer 与 C2/C2serial-stream trace 汇总）。三个 FC1 Replay 的 GEMM 总驻留约 0.160 ms，而三个 `prefetch()` 主机 wall range 合计约 3.8 ms。

此差值说明 `prefetch()` 执行区间远大于可见 GEMM Kernel；**它本身不能证明纯 Python CPU 瓶颈**。该区间还包含 Autograd 图构建、TE/PyTorch 主机调用、CUDA API 提交和潜在同步/等待。CPU self-time、CPU off-CPU 等待及 API 时间在 P19 中没有被分别测量。

## 后续报告采用的分解口径

为避免把不同时间线机械相加，后续应分别保存以下观测：

| 口径 | 推荐观测方式 | 解释边界 |
|---|---|---|
| Replay GPU Kernel | NSYS GPU Kernel start/end，按真实 checkpoint 身份标记 | Kernel residency，不等同于设备专属服务时间 |
| `prefetch()` 主机 wall | 同一线程的单调时钟区间/NVTX | 包含 Python、C++ API 和可能的阻塞 |
| Python/C 调用 CPU self | 以线程 CPU 时钟做采样或 profile | Profiler 观测会扰动；需独立于正常吞吐测量 |
| CUDA API 提交与等待 | NSYS Runtime API 区间及 Event/Stream Wait | 不能简单与 GPU Kernel 时长累加；存在嵌套与跨流并行 |
| 关键路径暴露 | Replay/通信完成事件到真实下游消费者启动的依赖关系 | 只有实际推迟消费者的部分才构成候选收益/损失 |

`wall - thread_cpu` 可作为“线程未运行于 CPU 的时间”粗略量，不应直接命名为等待时间：它也可能包含调度、I/O 或 profiler 误差。CUDA API wall duration 可协助定位阻塞，但要检查其与外层 `prefetch()` 区间的嵌套关系。

## 证据索引

P19 原始归档中的 `proactive_p19_moe_ep_20261130/data/replay_cpu_ranges.json` 给出 12 条独立 trace 的 layer 级 host wall 统计；`data/nsys_analysis/summary.json` 和逐 trace JSON 提供 GPU GEMM 观察。大型 NSYS trace/SQLite 位于 P19 报告附录记录的 `/mnt/si002365wekc/zwx/code/recom/qwen3_bench/results/p19_20261130/nsys/`，未随本记录复制。

## 研究含义

在调度机会判断中，应把“可移动 GPU 计算量”和“触发该计算的主机工作/等待”分开。即便 GEMM 与通信 Kernel 有 GPU 时间交集，如果准备 Replay 的主机区间推迟了通信提交或下游计算，端到端收益仍可能为负。该因果关系需要按具体执行路径测量，当前记录不对其方向作预设。

## P20 补充测量（2026-11-30）

P20 在同一小型 EP8 配置、同一主训练线程中分别于 Dispatch 前向 Token A2A 之间、或两条 A2A 提交之后调用 FC1 `prefetch()`。独立的无 Profiler 计时显示两种位置的 `prefetch()` wall 中位数约为 1.15 ms，主线程 CPU 中位数约为 1.14 ms；`wall - thread_cpu` 中位数约为 0.5 μs。三次独立 NSYS trace 中，`prefetch()` 内 CUDA Runtime API 区间总和中位数约为 46 μs，其中可见 Kernel launch 和 Event API；剩余主机 CPU 时间尚未拆分成 Python、Autograd、TE/C++ 等函数自身成本。

这使“长区间主要是同步等待”的解释缺少当前证据，但也不足以把它定性为纯 Python 瓶颈。cProfile 诊断会显著改变该路径的测量结果，只能作为定性采样；需使用低扰动 CPU 采样器和独立调用区间进一步拆分。

在 Cdispatch 中，`prefetch()` 被同步放在 token-payload All-to-All API 返回与 routing-probability All-to-All API 提交之间。因此实际 Replay GEMM 虽与 payload NCCL Kernel 交叠约 43 μs（独立 trace 的中位数均值），长主机区间也会推迟第二条通信的提交。与 Cdispatch-noop trace 相比，概率 A2A 的 NCCL Kernel residency 中位数更长；这是特定插桩触发位置的观察，尚不能推广到其他 dispatcher、模型或实现。

P20 机器分析及复现脚本保存在 `proactive_p20_moe_ep_dispatch_20261130/`。大 trace 与原始逐 rank CPU 计时位于 P20 报告附录记录的本地结果目录，未上传。
