# P22 前置调查 · Megatron 真实训练中的 NCCL CTA

## 1. 核心摘要（Executive Summary）

**P21 的 24/32 CTA 在真实训练的大消息路径上有代表性，具体到一次调用仍要看其用途和通信布局。** 本调查以默认 NCCL 自动调优采集 Qwen3-4B TP2/DP4、同架构 PP2 对照和小型 MoE EP8 的真实前向、反向及优化器步骤。结果支持把实际 NCCL 网格作为 P22 资源竞争模型的输入，并对变长 A2A 保留逐调用观测。

- Qwen3-4B TP2/DP4 的参数 AG、梯度 RS 与 10 MiB TP AR 均使用 24 CTA。小型 AR 使用 1 或 4 CTA。
- MoE token payload A2A 多数使用 32 CTA，也观测到 29–31 CTA；同一 Dispatch 中的 routing-probability A2A 使用 8 CTA，metadata AG 使用 1 CTA。
- 固定训练调用跨步比较时，Dense 样本的网格保持稳定。MoE 前向和反向各有 52/576 个 A2A 调用组出现跨步 CTA 变化，变化组的接收或发送总字节与 peer splits 也发生变化。
- 真实 PP2 的 10 MiB 单向和双向批量 Send/Recv 均使用 16 CTA。P21 的单向相邻 P2P 使用 4 CTA，容量对照应保留各自的调用形态。

## 2. 实验环境与方法

| 项目 | 实测配置 |
|---|---|
| 节点 | 单机 8×A100 SXM4 80GB，GPU 两两 NV12 |
| 软件 | CUDA 12.9，PyTorch 2.7.0a0+79aa17489c.nv25.04，NCCL 2.26.3，Transformer Engine 2.2.0+c55e425，NSYS 2025.2.1 |
| Dense | Qwen3-4B 原转换权重，TP2/DP4/PP1，36 层、hidden 2560，BF16，SP 关闭；分布式优化器、梯度通信 overlap、4000 万元素桶、选择性 QKV 重计算 |
| MoE | P20 小模型结构，TP1/PP1/EP8，Dense DP8，8 experts、Top-2、hidden 512、6 层、BF16、TE GroupedMLP、原生 `alltoall` Dispatcher、选择性 expert FC1 重计算 |
| PP2 | Qwen3-4B 架构，TP2/DP2/PP2，随机初始化，原生非交错流水线及批量 Send/Recv |
| 训练范围 | 均使用 mock tokens、Seq2048、MBS1、GBS32。每个配置 4 个训练步，首步预热，采集随后 3 步，0 起始编号 1–3。三种配置每 rank 分别执行 8、4、16 个 micro-batch |
| NCCL 设置 | 新测未设置算法、协议、CTA 上下限或 NCCL channel 数。MoE 移除旧配置的 `--deterministic-mode`，因为其参数校验要求指定 `NCCL_ALGO`。未启用主动 Replay |

CTA 数可从 GPU Kernel 的 grid 直接读取，表示每个 rank 启动的 thread block 数。计算式为 `gridX × gridY × gridZ`。Block 线程数另存。训练阶段取发起通信的 host 调用所在范围，异步 Kernel 可能在更晚的设备时间执行。

诊断入口给原生训练步骤、前后向、优化器、DP 桶和通信 API 加 NVTX。用同进程 CUDA correlation 与发起时间关联 GPU Kernel，再匹配相同线程的通信范围。对于 PyTorch coalescing，只有桶范围内存在唯一兼容子调用时才填写该子调用的消息量。

消息量记录 rank 本地张量字节。AG/RS/A2A 保留输出与输入，A2A 另存逐 peer splits。P2P 批量记录每个方向的张量和 peer，整组 Kernel 可以承载多个传输。调优日志中的消息字节口径是 AG 发送片、RS 接收片、AR 全张量。算法和协议仅在同运行的“原语、该字节量、实际 CTA 数”对应唯一调优签名时填入，并保留候选集合。SendRecv 的独立协议未识别。

## 3. 正确性与观测完整性验证

新测用原生训练入口完成实跑，输出包含 Forward、Backward 与优化器执行。Dense 的转换权重加载记录覆盖 8 rank。本轮验证的是诊断关联覆盖，未执行训练数值等价或收敛验证。

三条正式 trace 均覆盖 8 rank、3 个采集步。五种目标原语共归因 64,356 个 Kernel，Dense、MoE 和 PP2 分别为 30,528、4,128、29,700。额外的 Dense 和 PP2 Broadcast 各 768 个保留在网格统计中，未标注其消息量。目标原语中有 60,492 个获得唯一算法/协议签名，其余均为 A2A 或 P2P。

首轮 MoE 因原生确定性参数校验未开始训练。两次短跑完成训练后因 profiler 结束配置过晚而退出报错；PP2 首试的 Send/Recv 函数包装被 PyTorch 的 `P2POp` 身份校验拒绝。修复后均重新采集，表格仅使用正常退出的运行。

跨步比较使用 rank、阶段、micro-batch、调用点、group、dtype、可得层号及重复序号作为调用身份。DP 桶再加稳定对象编号。跨 micro-batch 比较固定 step，去掉 micro-batch 身份后配对。反向没有直接标出层号时使用同一调用点的顺序，保持层号为空。缺失或重复身份排除在变化率分母外。

## 4. 性能评估与定量测量

本轮指标是 launch 配置分布。未在 profiler 下估计训练吞吐。表中样本为 GPU Kernel 数，来自每配置一次采集、三步全 rank，不能充当独立训练重复。

| 配置与调用 | 阶段 | NCCL 对应本地消息量 | CTA × 线程/CTA，Kernel 样本 | 算法 / 协议 |
|---|---|---|---|---|
| Dense TP AR，BF16 | 前向 / 反向 | 10 MiB | 24 × 544，各 14,016 | Ring / Simple |
| Dense 参数 AG，BF16 | 优化器 | 输入片 20.3–99.1 MiB | 24 × 544，888 | Ring / Simple |
| Dense 梯度 RS，FP32 | 反向 | 输出片 40.6–198.1 MiB | 24 × 544，888 | Ring / Simple |
| Dense 其余 AR | 前向 / step / 优化器 | 4、8、8192 B；或 36 KiB | 1 CTA，696；4 CTA，24 | Ring / LL |
| MoE EP metadata AG，INT64 | 前向 | 输入片 64 B，输出 512 B | 1 × 128，576 | Ring / LL |
| MoE A2A token Dispatch / Combine | 前向 | Dispatch 输入 4 MiB，输出约 0.29–8.96 MiB；Combine 交换此方向 | 两者分别为 29/30/31/32 CTA 各 4/10/15/547，均 640 线程/CTA | 未记录 |
| MoE A2A routing probability | 前向 | 输入 8192 B，输出 586–18,356 B | 8 × 640，576 | 未记录 |
| MoE A2A | 反向 | 逐 rank 输入/输出及 splits 见归档 | 8/29/30/31/32 CTA 各 576/8/20/30/1094，均 640 线程/CTA | 未记录 |
| MoE Dense DP 梯度 AR，FP32 | step 梯度收尾 | 约 30.1 MiB | 24 × 544，24 | Ring / Simple |
| PP2 P2P，BF16 | 流水线启动 / 稳态 / 收尾 | 每方向 10 MiB | 16 × 640，单方向 48、双方向批次 360 | 未记录 |
| PP2 TP AR / DP 参数 AG / DP 梯度 RS | 前向及反向 / 优化器 / 反向及收尾 | AR 10 MiB；AG 输入片 12.5–866.3 MiB；RS 输出片 25.0–1732.7 MiB | 24 × 544，分别 28,032 / 264 / 264 | Ring / Simple |

| 匹配比较 | 可比较调用组 | 出现 CTA 变化 | 同组有相同本地输入/输出总字节且 CTA 不同 |
|---|---:|---:|---:|
| Dense 全部目标原语，跨 step | 10,176 | 0 | 0 |
| Dense 前向/反向 AR，跨 micro-batch | 3576 | 0 | 0 |
| MoE A2A 前向，跨 step | 576 | 52 | 0 |
| MoE A2A 反向，跨 step | 576 | 52 | 0 |
| MoE A2A 前向，跨 micro-batch | 432 | 18 | 0 |
| MoE A2A 反向，跨 micro-batch | 432 | 18 | 0 |
| PP2 P2P，跨 step | 136 | 0 | 0 |

历史复核给出相同量级。P10–P12 的 Dense 4B 主 AG/RS/AR 都是 24 CTA，P10 小模型 DP RS 则在不同调用中出现 21 与 24 CTA。P19 的目标 EP8 Combine 为 960/960 个 32 CTA。P20 的历史目标 Dispatch 为 metadata AG 1 CTA、payload 32 CTA、probability 8 CTA。P19/P20 历史配置曾指定 Ring，它们用于几何复核。

## 5. 深度分析与机制探讨

**同一微批、同一层的 token Dispatch 可以改变 grid。** 在 MoE rank 5、layer 3、micro-batch 0，三个采集步的发送总量均为 4 MiB，接收量从 992,256 增至 1,607,680、2,877,440 B，peer splits 同时变化。CTA 数为 30、32、32。当前任何一个变化组中都未发现相同本地收发总量对应两个 CTA 值。接收量、对端拆分与对端状态仍共变，无法从短跑单独确定是哪一项触发了网格变化。

**一次调用的粒度比原语名更能解释训练里的 CTA 分布。** Dense 的 24 CTA 覆盖主模型张量和大梯度桶，小标量或辅助张量只有 1/4 CTA。MoE 中同一层的 token、probability 和 metadata 消息使用三个明显不同的网格。P21 的 4 MiB RS 默认 24 CTA 和 A2A 默认 32 CTA 对应常见的大消息量级；其单向 P2P 设置是另一种配对与消息形态。

**同为 10 MiB，TP AR 与 PP P2P 分别用 24 与 16 CTA。** PP2 的启动和收尾为单方向调用，稳态多数是同一批次双方向。三种情况的网格都为 16 CTA，与早期 P14 捕获的 136 个 P2P Kernel 一致。这里的实际配对路径与 P21 四个相邻单向对不同，对 P22 来说，PP 用例需要保留真实 batching 和消息语义。

历史 P18 旧归因曾为一个目标样本附带 8 CTA 的 SendRecv。按 P19 的修正方法复查该 trace 后，目标 Combine 的 80 个 Kernel 全为 32 CTA。该 8 CTA 记录不应作为 Combine 动态变化证据。

## 6. 局限性、决策建议与后续工作

- 观测覆盖单节点、一个 batch/序列长度、每模型一次四步短跑和 mock tokens。MoE 路由分布不能外推到真实语料。Qwen3-0.6B 未追加，本轮用 PP2 补齐真实流水线 P2P。
- NCCL 调优日志用于签名匹配，未获得每个 Kernel 的内部调度和链路字节。A2A/P2P 的算法或协议保留未知。CTA 是整个 grid 的块数，同一时刻实际驻留、SM 活跃度和链路利用率未测量。
- 后续 P22 的优先输入是实测 CTA 分布、训练通信调用点、rank 本地消息与 peer 拆分。对 A2A 可先扩大路由分布与训练步数，再检验是否能从已就绪的 split 预测网格。在真实消费者约束明确后再评价资源竞争收益。

## 附录：数据溯源与档案索引

| 证据 | 路径及字段 |
|---|---|
| 研究基线 | P21 提交 `1ae521be85f1042b2e6278edeecf171a6d9c6407`，[P21 报告](../p21_gpu_resource_contention_20261201/EXPERIMENT_REPORT.md) |
| 配置与采集 | `configs.json`、`run.py`、`entry.py`、`data/*_manifest.json`、`data/environment.txt`。调优原始子集见 `data/*_tuning.log`。所用 Dense/Pipeline 参数来自 P12/P14，MoE 结构来自 P20 |
| GPU 几何和逐调用记录 | `data/{dense,moe,pp2}_calls.json.gz`；`grid,block,ctas,op,phase,step,mb,site,ordinal,bucket`；`bytes=[输出,输入]` 适用于 AG/RS/A2A，P2P 的 `transfers` 保存方向、peer 与张量形状 |
| 调优与变化指标 | `data/*_summary.json` 的 `tuning` 为日志签名计数；`attribution` 为原语、归因方式、协议是否已识别及计数；`matched_across_steps/microbatches` 和 `cta_change_examples_*` 为匹配调用组变化 |
| 历史复核 | `history.py`、`data/historical_ctas.json`；P18 可疑 8 CTA 的旧样本用 P19 的修正归因重查，目标 Combine 为 80/80 个 32 CTA |
| 完成和异常 | `data/*_training_status.txt`；最初 MoE 的确定性校验、两次 profiler 关闭错误及 PP2 的 P2POp 包装拒绝见 `data/diagnostic_failures.txt` |
| 大型文件 | 服务器根目录 `/mnt/si002365wekc/zwx/code/recom/qwen3_bench/results/p22_cta_survey_20261201/` 下的 `{dense,moe,pp2}/trace.nsys-rep`、`trace.sqlite`、`nccl.*.log` 和完整 `train.log`；校验值见 `data/trace_sha256.txt` |

在归档目录内执行以下命令，使用新的输出根目录。脚本调用 NSYS 采集 NVIDIA CUDA/NVTX 并导出 SQLite。Dense 权重来自相邻 `qwen3_bench/results/qwen4b_ab_20261118/converted/`。

```bash
out=/absolute/path/to/new-p22-output
mkdir -p data
for model in dense moe pp2; do
  python run.py "$model" "$out/$model" || exit
  python analyze.py "$out/$model" "data/${model}_calls.json.gz" "data/${model}_summary.json" || exit
done
python history.py ../../../qwen3_bench/results .. data/historical_ctas.json
```
