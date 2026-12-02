# P24 设计：真实训练高强度通算重叠下的 NCCL CTA 自适应能力

## 研究问题与范围

检验 NCCL 默认 CTA 选择在 Megatron 原生训练重叠及主动 QKV Replay × DP RS 重叠中是否都足够有效。模型、并行、通信 bucket、数据种子、训练源码、GPU 集合和其余 NCCL 参数固定；CTA 环境变量是唯一系统干预。

场景 A 使用原生 TP2/DP4 计算通信重叠，不启用主动 Replay 或选择性重计算。场景 B 对最后一个 microbatch 的 QKV layers 1–3 做主动 Replay，和同样 layers 在 backward 原位按需重计算对照。其它 7 个 microbatch 的相同层仍按需重计算，所以两种 B 的 checkpoint GEMM 总工作量相同；主动组在目标层 backward 消费之前，从 DP bucket 回调中找到第一个仍有目标 checkpoint 待处理的时点，并在 group 0 RS 提交后 Replay 三层。层目标和回调扩展只由 P24 sidecar 的运行时 monkeypatch 提供，不改训练源码或默认行为。

## 固定环境与配置

- Qwen3-4B BF16/Transformer Engine、Seq2048、MBS1、GBS32、TP2/DP4/PP1、8 ranks、Distributed Optimizer、异步 DP RS、40M-element bucket、mock tokens、seed 1234。
- NCCL 2.26.3；CTA 三组：`default`（清除 MIN/MAX）、`cta8`（MIN=MAX=8）、`cta32`（MIN=MAX=32）。固定条件须由 NSYS 实际 Grid 验证；如果 NCCL 对任何原语不能满足约束，原语按实际 CTA 报告。
- 不覆写算法、协议、通道数或拓扑；NSYS 只用于独立诊断，正式 Step Time 不开 profiler。

## 分阶段计划及 GO/NO-GO 门槛

| 阶段 | 规模 | GO 判据 | NO-GO 判据 |
|---|---:|---|---|
| 0 环境/复用审计 | 1 次 | 8×A100 空闲；P23 训练源码及权重可复用；CTA 控制参数被清洁设置 | 设备/权重/源码不匹配 |
| 1 场景 A 先导 | default + CTA8 + CTA32 各 1 条 3-step trace | 8/8 ranks 在稳态看到 DP NCCL 与训练 GEMM 实际相交；每 rank 至少 20 个 NCCL×GEMM Kernel pair，且通信-GEMM 相交区间合计至少 5 ms/step | 任何配置缺真实并发或训练负载不能归属 |
| 2 场景 B Gate | default active、default on-demand 各 1 次 3-step；active 再采 NSYS | 全 rank 每稳态 step 恰有 3 个目标 Replay，3/3 cache hit/消费/释放且无 fallback；至少 6/8 ranks 观察到目标 Replay×DP NCCL Kernel 实际交叠，重叠 rank 的每步交集并集≥0.5 ms；active/on-demand 都通过完整梯度分片和更新参数摘要对照；active peak allocated 低于 A 无重计算基线 | 生命周期/数值/显存任一失败，或实际 Kernel 交叠不足则停止 CTA 对照 |
| 3 六组 CTA 结构诊断 | A/B × default/8/32 各 1 条 trace | 目标通信 CTA 与设定匹配，记录所有原语变化；捕获 8 rank 同卡 kernel 区间和 NSYS kernel grid | 配置没有实际改变 CTA 时不得按目标 CTA 解释 |
| 4 正式性能 | 六个 CTA 单元及 B on-demand/default；每单元 3 个独立启动，每启动 10 步 | 每次完成且正确；以第 6–10 步训练日志 Step Time 的启动内中位数为独立观测 | 正确性失败或 GPU 外部干扰时该次作废并记录重跑 |

预计正式成本为 21 次 8-rank 启动（7 个条件 × 3 次），每次 10 steps；另有 Gate/trace 启动。初次试验使用 bucket 35 时，只有 layer 1 的目标 checkpoint 仍待处理，未达到三层 Replay 门槛；该失败先导未纳入正式结果。sidecar 随后改为扫描 bucket 回调并在 group 0 RS 提交后 Replay 三层。最终 B trace 中仍有 2 个 rank 没有目标 RS×Replay Kernel 区间交集，因此按预先设计的 6/8 门槛继续；报告保留 rank 差异，不将其推广为全 rank 收益。

## 指标和统计

- 主要指标：无 profiler 的每次独立运行稳态 Step Time 中位数；跨运行报告 mean ± SD、median、range 和相对 default 变化。小样本只作筛查，不报告强推断结论。
- 同步 NCCL CTA：NSYS `gridX × gridY × gridZ`，按 kernel name/operation 和训练阶段汇总；固定配置对所有原语的作用分别列出。
- 并发强度：每 rank 的 NCCL×GEMM 同卡 kernel pair 数、至少一次交叠的 pair 数和 kernel interval 交集时间并集。明确它们不是通信端到端时间或关键路径收益。
- Replay：P24 sidecar 计数和 checkpoint 生命周期事件；NSYS NVTX/CUDA correlation 定位 GEMM Kernel。QKV GEMM 是 BF16 TE Tensor Core 形状 2048×3072×2560；时间取 GEMM Kernel 驻留，不包括 RMSNorm/主机发射。
- 显存：每 rank `torch.cuda.max_memory_allocated` 和 `max_memory_reserved`；比较主动/按需选择性 QKV checkpoint 与不做选择性重计算的原生 A。峰值只代表该固定短训。
- 正确性：正确性启动对全部 rank 的完整 reduced gradient shard、更新参数摘要和 loss 做 SHA-256/精确一致性比较；训练性能启动检查 loss 有限、step 数、Replay 命中/消费/释放与 bucket 计数。

## 预注册决策

默认 CTA 只有在某主动/原生场景中都显示相同方向、三组配对方向一致且 median Step Time 至少改善 1%，并由 CTA 实际 Grid 改变及可重复 Kernel/等待诊断支持，才判定发现稳定不足，CTA 方向 GO。若 default 和固定 CTA 差异低于此筛查线、方向不稳定、只有 profiler 驻留改变但 Step Time 不变，或优势未跨独立启动复现，则 NO-GO，停止 CTA 方向。若仅主动 Replay 出现稳定不足而原生重叠下 default 足够，则判定为值得单独复核的负载适应性假设，不将其推广为 NCCL 通用缺陷。
