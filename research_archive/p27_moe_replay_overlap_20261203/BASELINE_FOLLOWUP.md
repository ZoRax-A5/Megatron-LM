# P27 补测 · 原生训练、按需重计算与通信重叠

## 1. 核心摘要（Executive Summary）

**加入无重计算 BL 后，当前 P27 策略仍为 NO-GO。**固定 Expert FC1 的按需重计算使训练步时比 BL 增加 5.99%，约 53.2 ms/步。峰值 allocated 的配对中位变化为 −0.02%，本配置未测到整体显存节省。六条 CO 路径在补测中均慢于同轮 BL 和 RO。

- BL 和 RO 各运行 4 次，六条 CO 各补 1 次同轮对照，共 14 次无 Profiler 启动。
- BL 对 RO 的全量数值检查覆盖全部 8 rank、3 个训练步，张量摘要逐位一致。全部计时启动的 Loss、原生通信次数和预期 Replay 工作量通过核对。
- 保留原 P27 的 CO／RO 多次配对结论。P2P 的历史步时变化为 -0.08%，处在启动间波动范围内。A2A 两路均增加步时和峰值 allocated。

## 2. 实验环境与方法

| 项目 | 固定配置 |
|---|---|
| 环境 | 同一节点 8× A100-SXM4 80GB，PyTorch 2.7、CUDA 12.9、NCCL 2.26.3、Transformer Engine 2.2.0，NCCL 默认 |
| 训练 | P27 的 32 层 BF16 MoE，随机种子 42，Seq2048、GBS8、MBS1，TP2/DP2/PP2/EP2，SP 开启，AdamW Distributed Optimizer |
| BL | 使用 Megatron 原生训练路径，关闭重计算 |
| RO | 原 P27 的按需重计算参考组，按需执行固定 24 层的 Expert FC1 |
| CO | 在指定原生通信提交后提前执行同一批 Expert FC1，剩余任务按需执行 |
| 重复 | 四轮交替启动 BL／RO，六条 CO 各补一条同轮对照。沿用原 P27 每次预热 5 步、正式采样 12 步的协议 |

BL、RO 和 CO 使用相同的训练样本、优化器步数和并行通信。重计算工作量只在 RO 和 CO 之间固定，每步为 384 个 rank-local FC1，约 1.649 TFLOP。三组保留共同的计时、通信计数和显存观测。

每步耗时取 8 个 rank 中的最大值，单次启动取 12 个稳态步的中位数。峰值取这些步及所有 rank 的最大 CUDA allocated 与 reserved。百分比以每个对照自己的参考组为分母。

## 3. 正确性与观测完整性验证

BL 与原 P27 RO 比较 8 rank × 3 步。Loss、输入、初始及更新参数、完整归约梯度、FP32 master 参数与 MoE 路由和通信数据均逐位一致。完整张量按形状、类型和字节摘要校验，并检查浮点有限性。BL 的 Replay 工作量为零。

## 4. 性能评估与定量测量

### RO vs BL

| 组别 | 独立启动 | Step Time（ms） | Tokens/s | Peak allocated（GiB） | Peak reserved（GiB） |
|---|---:|---:|---:|---:|---:|
| BL | 4 | 888.5 ± 13.6 | 18,442 ± 283 | 2.9453 ± 0.0036 | 3.1201 ± 0.0056 |
| RO | 4 | 941.4 ± 6.9 | 17,404 ± 127 | 2.9450 ± 0.0038 | 3.1196 ± 0.0063 |

| 配对比较 | Step Time | Tokens/s | Peak allocated | Peak reserved |
|---|---:|---:|---:|---:|
| RO vs BL | +5.99%［+3.91%，+7.99%］ | -5.65%［-7.40%，-3.76%］ | -0.02%［-0.25%，+0.25%］ | +0.00%［-0.38%，+0.31%］ |

绝对值为独立启动的均值 ± 样本标准差。配对百分比为四轮中位数［最小值，最大值］。RO 每步额外耗时中位数为 53.2 ms，四轮范围为 35.4–69.8 ms。

### CO vs RO 和 CO vs BL

| CO 路径 | 历史 CO vs RO 步时（中位数，n） | 同轮 CO vs RO 节省（ms） | 同轮隐藏比例 | 同轮 CO vs BL 步时 | 同轮 CO vs BL allocated | 同轮 CO vs BL reserved |
|---|---:|---:|---:|---:|---:|---:|
| All-Gather（DP） | +2.12%，3 | -17.62 | -31.65% | +8.20% | +3.08% | +4.25% |
| Reduce-Scatter（DP） | +1.59%，4 | -8.92 | -16.02% | +7.22% | +0.25% | +3.50% |
| All-Reduce（TP） | +0.91%，4 | -15.02 | -21.53% | +9.71% | +0.06% | -0.31% |
| All-to-All Dispatch（EP） | +7.45%，3 | -79.06 | -113.33% | +17.04% | +7.12% | +8.44% |
| All-to-All Combine（EP） | +6.59%，3 | -73.55 | -207.87% | +12.04% | +7.10% | +8.40% |
| P2P Send/Recv（PP） | -0.08%，4 | -24.19 | -68.36% | +6.59% | +0.04% | +1.25% |

同轮列每条路径只有一次 CO 测量，正节省表示比 RO 快。采用历史 CO／RO 比率乘以新测 RO／BL 比率，再换算到 CO vs BL，所得组合范围中六条路径的步时变化均为正。该范围是跨批比率的敏感性检查。P2P 在历史多轮 CO／RO 配对中接近持平，本次同轮观测慢 24.19 ms。

## 5. 深度分析与机制探讨

重计算开销由同轮的 RO 步时减去 BL 步时衡量，这个差值反映额外计算、缓存管理及训练时序变化。通信重叠节省的时间为 RO 减去 CO。重计算开销为正时，可用这两个差值的比值估算被隐藏的比例。负比例表示 CO 进一步增加步时。

**直接实测。**RO 的每轮步时均长于 BL，且峰值 allocated 很接近。提前 Replay 改变了重计算的时点，已有 NSYS 时间线证实了同卡交叠。这一改动在六条路径上均未抵消相对 BL 的额外耗时。

**待验证的机制。**整体峰值由最重 rank 在某个训练阶段决定。仅查看分配器峰值，无法识别早期激活释放是否被其它缓冲区或高峰时刻抵消。CO 的额外主机提交和设备等待仍可能影响步时，本次补测沿用原诊断，不单独估计各项的因果贡献。

## 6. 局限性、决策建议与后续工作

结论适用于当前模型、批量和单节点拓扑。在不需要通过重计算满足更大批量或更长序列的当前配置下，优先保留 BL。如要检验重计算带来的容量收益，下一步需改变序列或 batch 并继续保留三组对照。

BL 和 RO 的 allocated/reserved 反映最重 rank 在稳态中的 allocator 峰值。个别激活释放和各流水段的峰值可能发生在不同时刻。CO 每条路径新增一条同轮观测，跨批稳定性通过原 P27 的多次 CO／RO 结果交叉检查。

## 附录：数据溯源与档案索引

- [原 P27 报告](EXPERIMENT_REPORT.md)及[原 CO／RO 汇总](summary.json)记录历史成对启动与 NSYS 执行区间。
- [实验启动入口](baseline_suite.py)与[基线汇总程序](baseline_summary.py)。
- [三组机器可读汇总](baseline_summary.json)中的 `ro_vs_bl`、`recompute_cost_ms`、`paths` 和 `blocks` 对应正文数据。
- [逐启动配置、逐 rank 记录、正确性和环境](data/bl_followup/)保存完整参数、样本与测量日志。原始未压缩日志位于本目录的 `runs/bl_followup/`。
- [补测代码 SHA-256](data/bl_followup/source_sha256.txt)与[原始训练提交](data/bl_followup/source_parent.txt)。

```bash
python baseline_suite.py runs/repro_bl --reference data/main
python baseline_summary.py runs/repro_bl --out repro_bl_summary.json
```
