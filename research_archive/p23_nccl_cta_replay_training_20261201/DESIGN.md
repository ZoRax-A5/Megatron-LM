# P23 设计：默认 CTA 与 CTA 上限 8 的真实训练对照

## 研究问题

P21 微基准显示，在固定 8 卡、QKV GEMM × DP Reduce-Scatter 的受控负载中，将 RS CTA 上限从 24 降至 8 会改变 GEMM/通信联合时间。P22 确认真实 Qwen3-4B TP2/DP4 的主要 AG/RS/AR 默认网格为 24 CTA。本实验检验该效应能否迁移到真实训练调用和整步性能。

## 固定路径和干预

复用 P12 Qwen3-4B 晚桶路径：转换权重、BF16/Transformer Engine、Seq2048、MBS1、GBS32、TP2/DP4/PP1、8 个 micro-batch、Distributed Optimizer、异步梯度 Reduce-Scatter、40M-element bucket、选择性 QKV checkpoint，以及第 35 桶返回后对第 1 层 QKV 执行一次前置 Replay。两条件使用相同源码、数据种子、命令参数及设备集合。

- `default`：移除 `NCCL_MAX_CTAS`，由 NCCL 自动选择。
- `cap8`：只设置 `NCCL_MAX_CTAS=8`。

不设置 NCCL 算法、协议或 channel 覆盖，不修改 Megatron 原生训练模块。P12 的外部 sidecar 仅标注现有训练边界、保存每 rank 计时/状态，并在显式开启时记录 CUDA trace。

## 阶段和规模

1. 环境/代码核查：固定 P12 Megatron 源码提交、权重校验值、NCCL/TE/CUDA/NSYS 版本和 GPU 拓扑；检查设备空闲。
2. 正确性先导：两种 CTA 条件各一次、3 步，使用 P12 完整梯度分片及更新参数 SHA-256 路径；loss 与默认参考逐 rank 对照。任一失败即 NO-GO。
3. 独立 NSYS 诊断：每条件一次、3 步，仅捕获第 2 步，目标为第 35 桶 RS 与第 1 层 QKV Replay。提取所有 NCCL kernel 的原始网格、名称、grid CTA 数和阶段归因，并检验目标 kernel 同卡交叠。若 RS CTA 未由 24 降至 8，或 Replay/RS 无实际交叠，不将 cap8 性能变化归因为目标竞争。
4. 正式性能：每条件 3 次独立启动，每次 10 步，前 5 步预热，运行顺序 default/cap8、cap8/default、default/cap8。无 Profiler。报告每轮第 6–10 步中位数、跨启动离散范围及同配对差。

预计成本：两个正确性先导 + 两条诊断 + 六条正式短训，共 10 次 8-rank 进程组启动。模型初始化和权重装载不纳入训练 step timing。

## 指标

- Replay Kernel 设备时长：NVTX `prefetch` 与 CUDA correlation 归因后的第 1 层 QKV 计算 kernel 并集。
- 目标 RS Kernel 驻留：与 `grad_sync` NVTX 关联、40M bucket 对应的 NCCL ReduceScatter GPU 区间。
- 端到端通信完成：目标 RS 对应异步 Work 的完成事件或归属 API/等待；若该路径不能唯一关联，标记不可测，绝不把 NCCL kernel 区间当端到端通信耗时。
- 实际交叠：相同 GPU 上目标 RS 与 Replay GEMM kernel 区间交集；另报告每 rank 是否有交集及中位交叠时长。
- 真实训练 Step Time：Megatron 无 profiler 日志的 `elapsed time per iteration (ms)`，独立启动计时。
- 运行正确性：所有 rank 的 step 数、跳步/NaN 状态、loss、目标 Replay 命中/消费/释放、bucket 序列；正确性专用先导做全量梯度分片和更新参数摘要对照。

## GO / NO-GO

- GO 进入性能比较：正确性通过；默认目标 RS 为 24 CTA、cap8 为 8 CTA；目标调用及交叠可识别；对照未改变 DP bucket 序列或其它通信 CTA 配置而产生明显混杂。
- CTA 方向继续：三组配对 Step Time 均为 cap8 更快，配对中位相对收益至少 1%，且每个 pair 差值方向一致；目标 Replay/RS kernel 中位执行时间或其服务完成关系提供相符解释。否则视为小样本未证实稳定训练收益。
- CTA 方向停止：cap8 无正的稳定 Step Time 收益，或性能改善不能与目标通信区分。若诊断证明 CTA 限制诱发算法/协议改变、或目标没有交叠，则结果限定为环境干预效应，不能解释为并发资源竞争。
- 允许的结论：本机、本模型/批次/拓扑及给定触发点上的轻量筛查。小样本不作通用 NCCL 调优结论。
