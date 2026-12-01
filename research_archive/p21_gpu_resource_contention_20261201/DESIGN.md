# P21 实验设计

P12 表明 DP RS 的终端依赖可能在 Replay 窗口之外。P18 观察到 EP Combine NCCL 驻留随 Replay 数增加，P19 的同流控制中该变化的方向不稳定，且已标注消费者还有约 0.59 ms 余量。P20 发现 Replay 的主机准备推迟了概率 A2A 的提交。P21 将 GPU 上两项工作单独取出，检验设备干扰能否预测联合完成时间。

## 阶段与验收

| 阶段 | 矩阵 | GO / NO-GO |
|---|---|---|
| A 测量验收 | 8 卡、4 MiB、QKV、五种原语、五模式 | 每次启动全 rank 全元素校验。NSYS 能区分 rendezvous、目标 NCCL 和 GEMM，串行交集为零。记录启动偏斜与缺交叠；若偏斜与目标时长同量级，先修复计时。 |
| B 横向对照 | 同 A 的 25 单元，10 次独立进程重启，每次 30 个轮内样本、10 个轮内预热 | 对两侧完成与联合时间建立独立运行分布。若收益区间跨零，记作方向未建立。若两原语差异只出现在单次启动或单条 trace，暂缓推广。 |
| C 定向扩展 | 22 个新增配置，每个五模式、5 次独立进程重启。覆盖消息、模型、4 卡、GEMM 错峰、A2A splits、NCCL 协议/算法与 CTA 上限 | NSYS 验证目标干预真的改变了路径或时间窗口。比较配置内收益和跨配置预测误差。只有跨条件验证且先于训练消费者的候选，才值得回到训练依赖中复核。 |

## 负载和对照

- AG 使用分片输入、全缓冲输出，RS 使用全缓冲输入、分片输出，AR 使用等长原地求和。DP 缓冲与 TP 映射提供了同类底层调用。
- A2A 使用 Megatron token Dispatcher 的 `all_to_all_single` 形式，等分或显式 `input_split_sizes/output_split_sizes`。4 MiB 对应每 rank 4096 行、hidden=512 的 BF16 token payload，匹配 P20 EP8、Seq2048、Top-2 的平衡近似。非均匀版本对循环邻居应用 1.5×/0.5× split，保持各 rank 接收与发送总量以及行边界。路由概率、置换与反向单独研究。
- P2P 用原生 PP 批量 API，从偶数 rank 向相邻奇数 rank 单向发送。每 GPU 执行 GEMM，P2P 单独保留发端与收端结果。4 卡组使用 GPU 0–3。
- GEMM 复用模型形状与 BF16 存储，每 replay 执行一个 cuBLAS 矩阵乘法。QKV 为 P11/P12 序列长度下的 TP2 投影，Dense FC1 为 Qwen3-4B TP2 的 SwiGLU 首投影，MoE 形状取 P20 小模型均衡单专家及 Qwen3-30B-A3B 的均衡单专家。 [Qwen3-30B-A3B 配置](https://huggingface.co/Qwen/Qwen3-30B-A3B/raw/main/config.json)
- 五模式分别计时通信单跑、GEMM 单跑、两种串行顺序和并发。独立 CUDA 流的 fork/join 与串行边由 Event 构成。所有模式在计时前经过同一 4 字节 NCCL rendezvous。Gloo 在图外作轮间屏障。CUDA Graph 每个进程只负责一张 GPU。 [NCCL 2.26.2 CUDA Graph 文档](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2262/user-guide/doc/usage/cudagraph.html)
- 用 CUDA Runtime external event 读取图内 GPU 时间戳。先导测试确认当前 PyTorch 默认 capture event 无法直接读 elapsed time。无 rendezvous 的首轮 smoke 只用于确认 host skew，排除在正式统计之外。
- 多轮 GPU 计时与诊断分开。NSYS 使用 CUDA Graph node trace，经 NVTX 和 CUDA Graph launch correlation 关联 Kernel。NCCL TRACE 仅对诊断打开。正式运行关闭 profiler，保留粗粒度温度、时钟、功耗样本。
- RS Protocol 和 AR Algorithm 干预必须从诊断记录确认实际选择。AR 算法配置也影响 rendezvous，需比较输出启动偏斜。 [NCCL 2.26.2 环境变量](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2262/user-guide/doc/usage/env.html)
