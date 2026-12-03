# P27 固定负载与测量协议

先验证原请求的 TP2/DP2/PP2/EP2、SP 关闭配置。Megatron MoE forward 拒绝该组合后保留并行度并开启 SP。原生词表并行交叉熵提供 TP All-Reduce。先在一个完整训练配置上确认 DP 参数 AG、DP 梯度 RS、TP AR、EP Dispatch、EP Combine 和 PP P2P 的 GPU Kernel。

使用上一轮 6 层模型的 BF16/TE MoE 宽度与 Expert 配置，将深度设为 32，使用固定的序列长度与 batch。固定全局层号为 1–32 中排除 4 的倍数，共 24 层，每个 stage 12 层。所有选定层和 micro-batch 都使用现有的 Expert FC1 checkpoint。如果一次通信提交时有已经完成原始前向的 FC1，每个窗口最多提前一个。其余任务由同一 checkpoint 在反向按需执行。DP 窗口避开正在交换参数或梯度的同一 bucket。每个阶段可提前的比例取决于本阶段实际出现的原生窗口。

- **正确性。**三步逐 rank 读取完整 SHA-256 输入，覆盖初始化分片、归约梯度、更新 BF16 参数、FP32 master 权重，以及模型输入、Loss、路由图、路由概率、各 Expert token 计数和 Dispatch/Combine 张量。只在对照通过后纳入正式计时。对照用额外 PP 广播把输出 stage Loss 对应到前端 rank。生命周期每步检查。
- **诊断。**每组独立运行 NSYS，预热一步后捕获两个训练步。使用 NVTX、CUDA Runtime/Driver correlation 和 GPU Kernel 起止时间关联通信与真实 GEMM。原语 ID 由调用范围与 NCCL Kernel 名称联合确认，A2A 与 P2P 的 SendRecv 名称通过调用范围区分。
- **正式性能。**三轮独立启动，组别顺序在轮间变化。每次预热 5 步，采集 12 步仪表记录。取每步 8 rank 训练迭代耗时最大值，再取启动内中位数。显存用启动内稳态步所有 rank 最大 allocated 和 reserved。每轮与轮内 baseline 配对。中位绝对步时差处在 1% 或配对差标准差以内时，再运行一轮配对。
- **工作量。**每个 FC1 根据实际 token 行数和权重宽度计 FLOPs，记录层、micro-batch、rank、提前或按需执行及唯一的目标窗口编号。跨设置比较完整工作量序列、原生通信调用计数与 Loss。
- **GPU 交叠。**将实际目标 NCCL 与 Replay GEMM 的同卡异流区间交集去重。用其占全量 Replay GEMM 驻留时间的比例度量覆盖，另报告提前 FLOP 比例与提前部分的交叠比例。逐样本标出其他 NCCL Kernel 同时驻留。以同 rank/步/层/micro-batch 的按需 GEMM 及同序号 NCCL 调用做诊断对照。
