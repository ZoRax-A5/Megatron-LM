# 研究阶段进展

| 阶段 | 研究内容 | 主要结论 |
|---|---|---|
| P0 | 主动 Checkpoint 原型保护 | 输入、参数版本、RNG 和缓存生命周期机制通过单测 |
| P1 | 接入 Dense QKV 重计算边界 | 单层 attn_qkv 接入通过，实验开关默认关闭 |
| P2 | 单 GPU 主动 Replay 正确性 | 输出、输入梯度、参数梯度和更新后参数对照通过 |
| P3–P7 | TE、Qwen3-4B 训练接入及跨 micro-batch 探索 | 相关报告存在，但现存档案无法逐编号映射；不补造单阶段结论 |
| P8 | 跨 micro-batch 主动 Replay | 单 GPU BF16/TE 提前图由对应 Backward 正确消费；功能机制通过 |
| P9 | PP1 正式训练接入 | 双 micro-batch 主动 Replay 全 rank 正确性通过；性能重复不足以证明加速 |
| P10 | QKV Replay × DP Reduce-Scatter | 真实 Kernel 并发通过；独立 Stream 未证明稳定整步收益 |
| P11 | 原生 PP1 通信感知 QKV Replay | 正确性和目标窗口观测通过；稳定整步加速未证实 |
| P12 | DP 通信隐藏收益与候选窗口 | 终端 RS 依赖未被覆盖；扩大 Replay 数量的路线 NO-GO |
| P13 | TP Stream Event 依赖初查 | 观察到跨 Stream 等待；合法 Replay 窗口和收益未证实 |
| P14 | TP 依赖关系重建 | 未闭合输入生产者、结果消费者和张量依赖；PoC NO-GO |
| P15 | TP 张量依赖闭环 | 全 rank 依赖验收失败；当前 Dense TP Replay PoC NO-GO |
| P16 | 研究路线调整 | 转向 MoE EP 通信路径；未找到独立 P16 正式报告 |
| P17 | MoE EP 基线与 FC1 主动 Replay | 正确性和部分并发证据建立；阶段仍为 PARTIAL，未证明训练加速 |
| P18 | EP Combine × FC1 Replay | 受限负载下正确性与真实并发通过；无稳定整步收益 |
| P19 | Combine 关键路径与异步 Replay | 目标消费者关键路径未闭合；后台线程方案出现 RNG/梯度差异，PARTIAL |
| P20 | EP Dispatch × FC1 Replay | 消息依赖和真实并发通过；主机 Replay 提交延迟后续 A2A，未证明加速 |
| P21 | AG/RS/AR/A2A/P2P × GEMM 资源竞争 | 五种原语均有真实并发，竞争程度不同；受控表征 PASS，通用调度器未获支持 |
| P22 | 真实 Megatron NCCL CTA 调查 | 不同通信调用 CTA 差异明显；完成调用级资源分布调查 |
| P23 | 固定 CTA × 真实训练 Replay | 目标 RS 交叠成立，但全局 CTA 限制影响多个原语，训练收益 NO-GO |
| P24 | 原生重叠与主动 Replay 下 CTA 对照 | 固定 8/32 CTA 均未稳定优于默认配置；CTA 优化 NO-GO |
| P25–P26 | 当前归档中的阶段记录 | P27 分支未找到对应独立报告，结论未判定 |
| P27 | MoE 真实训练中五种通信原语 × FC1 Replay | 正确性与实际交叠通过；固定策略未同时获得时间和显存收益，整体 NO-GO |

P27 的关键数据：AG、RS、AR、A2A Dispatch、A2A Combine、P2P 的配对 Step Time 变化分别为 +2.12%、+1.59%、+0.91%、+7.45%、+6.59%、−0.08%。五种通信原语均未证明峰值 allocated 显存下降；Dispatch/Combine 的 allocated 分别增加 7.05%/7.18%。正值表示比基线更慢或显存更多，P2P 的 −0.08% 不构成稳定加速证据。

P0–P2：[主动重计算 P0–P2 报告](proactive_recompute_qkv_20261119/EXPERIMENT_REPORT.md)  
P8：[P8 报告](proactive_cross_microbatch_20261119/EXPERIMENT_REPORT.md)。P9：[P9 报告](proactive_p9_20261119/EXPERIMENT_REPORT.md)。  
P10–P15：[P10](proactive_p10_20261120/EXPERIMENT_REPORT.md)、[P11](proactive_p11_20261120/EXPERIMENT_REPORT.md)、[P12](proactive_p12_20261120/EXPERIMENT_REPORT.md)、[P13](proactive_p13_20261124/EXPERIMENT_REPORT.md)、[P14](proactive_p14_20261124/EXPERIMENT_REPORT.md)、[P15](proactive_p15_20261124/EXPERIMENT_REPORT.md)。  
P17–P20：[P17](proactive_p17_moe_ep_20261124/EXPERIMENT_REPORT.md)、[P18](proactive_p18_moe_ep_20261127/EXPERIMENT_REPORT.md)、[P19](proactive_p19_moe_ep_20261130/EXPERIMENT_REPORT.md)、[P20](proactive_p20_moe_ep_dispatch_20261130/EXPERIMENT_REPORT.md)。  
P21–P24：[P21](p21_gpu_resource_contention_20261201/EXPERIMENT_REPORT.md)、[P22](p22_megatron_nccl_cta_survey_20261201/EXPERIMENT_REPORT.md)、[P23](p23_nccl_cta_replay_training_20261201/EXPERIMENT_REPORT.md)、[P24](p24_nccl_cta_adaptive_overlap_20261202/EXPERIMENT_REPORT.md)。  
P27：[P27 实验报告](p27_moe_replay_overlap_20261203/EXPERIMENT_REPORT.md)。
