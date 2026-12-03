# 激活重计算研究档案

本目录汇集 Megatron 细粒度重计算与主动重计算实验，供在线审阅和规划后续实验。

## 当前研究入口

| 读者 | 文档 | 用途 |
|---|---|---|
| 人类快速了解进展 | [CURRENT_STATUS.md](CURRENT_STATUS.md) | 每个阶段的研究内容和最主要结论，保持简短 |
| 研究方向 | [RESEARCH_DIRECTION.md](../docs/research/RESEARCH_DIRECTION.md) | 最终显存与时间目标、P21 核心主线和当前边界 |
| Codex 实验规范 | [EXPERIMENT_PROTOCOL.md](../docs/research/EXPERIMENT_PROTOCOL.md) | P 阶段统一执行流程、Definition of Done 和逐 Gate 验收 |
| 新阶段任务模板 | [EXPERIMENT_TEMPLATE.md](../docs/research/EXPERIMENT_TEMPLATE.md) | 创建新 P 阶段 DESIGN.md 的模板 |
| 历史综合报告 | [RESEARCH_SYNTHESIS_REPORT.md](RESEARCH_SYNTHESIS_REPORT.md) | P0–P20 的历史综合分析，不代表 P27 之后的最新状态 |

P27 是当前归档中最新的完整实验阶段。最新阶段结论以 CURRENT_STATUS.md 和对应实验报告为准；历史综合报告保留为 P0–P20 快照，不覆盖后续阶段证据。


| 阶段 | 报告 | 主要内容 |
|---|---|---|
| Qwen3-4B 基线 | [AB 报告](qwen4b_ab_20261118/EXPERIMENT_REPORT.md) | 真实训练基线与并行通信 |
| 细粒度重计算 | [阶段 C 报告](qwen4b_c_20261118/EXPERIMENT_REPORT.md) | QKV、FC1 与 DP 通信 |
| 主动重计算原型 | [原型](proactive_recompute_20261119/EXPERIMENT_REPORT.md)、[QKV](proactive_recompute_qkv_20261119/EXPERIMENT_REPORT.md) | 计算图复用与单卡验证 |
| 真实 TE 训练 | [训练验证](proactive_qwen_training_20261119/EXPERIMENT_REPORT.md) | BF16、TE、TP2/DP4 与训练稳定性 |
| 跨 micro-batch | [P8](proactive_cross_microbatch_20261119/EXPERIMENT_REPORT.md)、[P9](proactive_p9_20261119/EXPERIMENT_REPORT.md) | 调度原型及正式训练接入 |
| 通信并发 | [P10](proactive_p10_20261120/EXPERIMENT_REPORT.md)、[P11](proactive_p11_20261120/EXPERIMENT_REPORT.md) | GPU Kernel 并发与原生 PP1 |
| 收益分析 | [P12](proactive_p12_20261120/EXPERIMENT_REPORT.md) | 空钩子对照、关键路径与候选窗口 |
| TP 依赖分析 | [P13](proactive_p13_20261124/EXPERIMENT_REPORT.md)、[P14](proactive_p14_20261124/EXPERIMENT_REPORT.md)、[P15](proactive_p15_20261124/EXPERIMENT_REPORT.md) | Event 等待、张量依赖与 TP 路线决策 |

## 档案范围

保存实验报告、设计文档、主要图表、摘要 JSON、逐 rank 验证记录、配置和实验脚本。报告附录记录的是实验现场的原始路径，部分文件没有复制到本仓库。原始文件保存在工作区的 `qwen3_bench/results/<实验目录>/`。

大型 NSYS 原始 trace、模型权重、完整梯度和参数快照未上传。完整张量快照包含每个被验证张量的所有元素，可以逐元素重新比较，单次实验可达数百 GB。仓库中保留的验证结果、哈希及汇总指标便于审阅，但不能替代对原始张量或 trace 的重新分析。

实验脚本保留原始版本，可能依赖工作区布局、权重与环境，不保证从此目录直接运行。实验结果的适用范围、统计口径和失败记录以各报告为准。

## 后续同步约定

每个阶段在独立结果目录完成实验后，更新此索引，并将报告、关键数据、图片、必要脚本和源码修改纳入同一分支提交。报告说明提交基线、完整实验配置、验证覆盖范围、关键数据的原始文件及未上传的大文件位置。提交并推送后可从 GitHub 分支阅读。自动同步尚未配置，后续每阶段需执行提交和推送。

## P17：MoE EP 基线与后续输入

[P17 实验报告](proactive_p17_moe_ep_20261124/EXPERIMENT_REPORT.md) 建立了单机八卡 EP2/4/8 mock-data 基线，识别了 Dispatch/Combine 的实际通信并测量 `moe_fc1` 成本。阶段判定 **PARTIAL（未达到 PASS）**：独立运行的完整参数严格对照未通过，真实关键路径等待尚未知。P18 暂缓；候选输入是 EP8 token Dispatch/Combine 与 expert FC1 Replay，须先完成数值对照与可证明的依赖、等待验证。

[P17 补充验收（2026-11-25）](proactive_p17_moe_ep_20261124/followup_20261125/EXPERIMENT_REPORT.md)：确定性 EP2 首步自对照与 `moe_fc1` 完整张量对照逐字节一致；稳态 EP8 样本识别到通信流与计算流事件依赖。0.43B 放大模型未见明确 `moe_fc1` 峰值显存收益；其余重计算额外步时未能因果分解，合法 Replay 窗口尚未证明，P17 仍为 PARTIAL、P18 暂为 NO-GO。

[P17 提前 Replay 静态审查](proactive_p17_moe_ep_20261124/legality_audit_20261125/EXPERIMENT_REPORT.md)：确认原生 MoE checkpoint 缺少提前图消费接口；本轮运行时合法性及三次成本归因尚未完成，PARTIAL、P18 NO-GO。

[P17 MoE FC1 主动 Replay 与 EP Combine 并发（2026-11-27）](proactive_p17_moe_ep_20261124/active_fc1_overlap_20261127/EXPERIMENT_REPORT.md)：将现有 ProactiveCheckpoint 扩展到 TEGroupedMLP FC1。EP2 安全位置、EP8 完整张量正确性和缓存生命周期通过；EP8 前向 Combine 与早层 FC1 Replay 在真实 GPU Kernel 时间线上发生并发，同触发点串行对照无交叠。三次正常训练中并发配置比串行控制慢约 4.2%，整步差额尚未归因；本补充阶段 Gate A/B/C PASS，但没有加速结论。P18 **GO（窄范围）**，仅建议继续受控测量 EP8 Combine × FC1 Replay 的竞争，不启动通用调度器或完整矩阵。

## P18：EP8 Combine × FC1 Replay 资源竞争

[P18 实验报告](proactive_p18_moe_ep_20261127/EXPERIMENT_REPORT.md) 在 P17 基线上完成了真实 FC1 checkpoint 的 N=1/2/3 串行与并发对照。全 rank 完整张量正确性与 528 个缓存生命周期实例通过；NSYS 在 N=1 和 N=3 C2 中分别观察到 84/240 与 118/240 rank-step 的目标 NCCL/GEMM Kernel 同设备交叠。NCCL residency 配对中位差随 N 增加，但正常训练步时没有稳定加速或单调惩罚，不能将驻留直接视为网络服务时间或关键路径收益。P18 **PASS（受限负载）**，P19 **GO（继续受控竞争测量，先补全消费者关键路径证据）**。摘要数据、脚本和复现入口已归档；大型 trace 与完整张量留在报告附录所列本地路径。

## P19：EP8 Combine × FC1 关键路径与资源竞争归因

[P19 实验报告](proactive_p19_moe_ep_20261130/EXPERIMENT_REPORT.md) 审计并更正了 P18 的运行时并行组：Dense DP=8、Expert DP=1、每 rank 4 micro-batch；N=3 实际包含 layers 1/2/3 FC1（含目标 layer 3 FC1）。五组同 Replay Stream 配对没有稳定整步差异。12 条独立稳态 NSYS trace 均识别出真实并发；N=3 的 Kernel 交叠主要来自 layer 1，目标 layer 3 FC1 未交叠。Combine 后首个消费者约在 Replay 与 NCCL 都结束 0.59 ms 后启动，串行控制也有相似余量；NCCL residency 差异符号不稳定。新异步时机实验因跨线程 RNG 竞争导致 8-rank 张量差异而停止。P19 **PARTIAL**，P20 Combine 调度器 **NO-GO**；建议后续窄范围重审 Dispatch 依赖与消费者。

## P20：EP8 Forward Dispatch × FC1 Replay

[P20 实验报告](proactive_p20_moe_ep_dispatch_20261130/EXPERIMENT_REPORT.md) 在完整 8-rank 确定性对照下建立了 layer 3 Dispatch 两条 All-to-All 与 TEGroupedMLP FC1 消费者的消息/张量映射。Cdispatch 与 token payload NCCL Kernel 在 3 条独立 NSYS trace 中共 161/240 rank-step 真实交叠；Replay GEMM 约 53 μs，主机 `prefetch()` 约 1.2 ms。将 Replay 插入 payload 与 routing-probability A2A 之间会使第二条 A2A 的提交间隔增至约 1.34 ms，并伴随更长的概率通信 Kernel residency。五组无 Profiler 配对未显示稳定端到端收益。P20 **PASS（窄范围依赖及并发验证）**；P21 **NO-GO（暂不开发调度策略）**，优先评估更大 Expert 计算负载或其他通信候选。

跨阶段观察：[Replay 主机与 GPU 成本记录](observations/replay_host_gpu_cost_20261130.md) 汇总 P19/P20 数据，强调分别测量 GPU Kernel、线程 CPU 时间、CUDA Runtime API 与未归因主机工作，不能把 `prefetch()` wall 时间直接叫作 Python 瓶颈。

## P21：通信原语 × 重计算 GEMM 的 GPU 资源竞争

[P21 实验报告](p21_gpu_resource_contention_20261201/EXPERIMENT_REPORT.md) 与 [实验设计](p21_gpu_resource_contention_20261201/DESIGN.md) 记录独立 NCCL × BF16 GEMM 对照。8 卡固定负载下，五类原语均发生真实并发，但 GEMM 干扰和联合收益差别明显。RS 固定 Ring/LL128 后将 CTA 上限从 24 降至 8，通信变慢而联合时间缩短约 20%。固定原语速率模型未能稳定跨消息规模预测；优先复核 CTA、GEMM 分块和实际启动窗口对训练消费者的影响。**受控资源表征 PASS，训练调度器 NO-GO。** 逐 rank 原始计时、统计、NCCL 选择和 NSYS 节点摘要随分支归档，大型 trace 路径及复现命令见报告附录。

## P22 前置调查：真实 Megatron 训练的 NCCL CTA

[P22 前置调查报告](p22_megatron_nccl_cta_survey_20261201/EXPERIMENT_REPORT.md) 在默认 NCCL 调优下采集了 Qwen3-4B TP2/DP4、同架构 PP2 和小型 MoE EP8 的三条全 rank 训练 trace。Dense 主 AG/RS/AR 为 24 CTA，流水线批量 P2P 为 16 CTA。MoE 的 token A2A 为 29–32 CTA，probability A2A 为 8 CTA，metadata AG 为 1 CTA。同一 token A2A 在相同调用位置跨步也会改变 CTA。后续应按训练调用、消息和 split 校准资源模型。逐调用网格、消息、调优证据及历史复核已归档，原始 NSYS 路径见报告附录。

## P23：默认 NCCL CTA 与真实训练 QKV Replay × DP RS

[P23 实验报告](p23_nccl_cta_replay_training_20261201/EXPERIMENT_REPORT.md) 在 Qwen3-4B TP2/DP4 晚桶 Replay 路径上，对比 NCCL 默认调优与 `NCCL_MAX_CTAS=8`。NSYS 验证目标 RS 从 24 CTA 降至 8 CTA，两个设置均在 8/8 rank 观察到 Replay GEMM × RS Kernel 交叠；但 CTA cap 也同时降低大型 TP AG/AR 的 CTA 数。三组无 profiler 配对步时方向不一致，启动中位数差仅 0.055%，没有稳定真实训练收益。CTA 优化方向 **NO-GO**，当前配置保留 NCCL 默认自动调优；完整逐 rank 数据、trace 校验和复现命令见报告附录。

## P24：原生重叠与高强度主动 Replay 下的 CTA 自适应能力

[P24 实验报告](p24_nccl_cta_adaptive_overlap_20261202/EXPERIMENT_REPORT.md) 与 [实验设计](p24_nccl_cta_adaptive_overlap_20261202/DESIGN.md) 在 Qwen3-4B TP2/DP4 的原生训练重叠、三层 QKV 主动 Replay × DP RS 两种场景中比较 NCCL default、固定 8 CTA、固定 32 CTA。七个条件各完成三次无 Profiler 独立训练；正确性覆盖 8 rank 的完整梯度分片与更新参数哈希。固定 CTA 影响大型 AG/RS/AR 多种操作，未稳定改善 Step Time；主动 Replay 场景 cap8/32 中位步时分别慢 0.98%/2.31%。CTA 优化方向 **NO-GO**，保留 NCCL 默认自动调优。详细 trace 诊断、长 step 异常、显存/正确性统计和本地大型 Trace 路径见报告附录。


## P27：32 层 MoE 中主动 Replay 与五种通信原语的性能

[P27 实验报告](p27_moe_replay_overlap_20261203/EXPERIMENT_REPORT.md) 在同一 TP2/DP2/PP2/EP2、SP 开启配置下验证五种原语，分别测量 A2A Dispatch 和 Combine。24 层全 micro-batch 的固定 Expert FC1 负载通过八卡逐位正确性与真实 GPU 交叠检查。25 次无 Profiler 正式启动中，A2A 两路拥有最大的交叠比例，但配对中位步时分别慢 7.45% 和 6.59%，allocated 显存也增加。其它窗口未建立稳定步时收益。**正确性和并发 PASS，当前触发策略上线 NO-GO。**配置、逐 rank 数据、诊断区间及原始 Trace 清单随报告归档。
