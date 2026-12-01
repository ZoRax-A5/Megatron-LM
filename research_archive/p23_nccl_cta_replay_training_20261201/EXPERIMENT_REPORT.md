# P23 · 默认 NCCL CTA 调优与真实训练通算重叠

## 1. 核心摘要（Executive Summary）

**在 Qwen3-4B TP2/DP4 的固定 QKV Replay × DP Reduce-Scatter 训练路径上，NCCL 默认 24 CTA 与上限 8 CTA 都能形成真实 Kernel 交叠，但 cap8 没有带来可重复的训练步时收益。**三组独立配对中，cap8 只在一组快 0.60%，另两组慢 0.055% 和 0.141%；各条件运行中位数仅差 0.9 ms（0.055%）。按本轮预设判据，**停止继续投入 NCCL CTA 调参方向，后续保留默认自动调优**。该判断只适用于本机、本训练配置和这一 Replay 触发点。

- NSYS 确认目标 DP RS 从 24 CTA 降到 8 CTA，Ring/Simple 算法与协议不变；两条件在 8/8 rank 都看到目标 QKV GEMM 与 RS Kernel 实际交叠。
- 单次诊断 trace 中，cap8 的 Replay GEMM Kernel 中位驻留短约 24%，目标 RS 的 rank 本地 Kernel 中位驻留也较短；这些 profiler 数据用于机制诊断，不作为正式性能估计。
- CTA cap 同时把大型 TP AG、RS 和 AR 从 24 CTA 降到 8 CTA，小消息 AR 与 Broadcast 网格则没有变化。因此训练步时差无法独立归因于目标 DP RS。
- 两条件的三步全量梯度分片、更新参数摘要和 loss 完全一致；六次无 profiler 正式训练均完成预定步数，无跳步或 NaN。

## 2. 实验环境与方法

### 固定训练路径和配置

| 项目 | 配置 |
|---|---|
| 模型与数据 | Qwen3-4B 转换权重，BF16/Transformer Engine，Seq2048、MBS1、GBS32，mock tokens，seed 1234 |
| 并行与优化器 | 单机 8×A100 SXM4 80GB，GPU 间拓扑为 NV12，TP2/DP4/PP1，SP 关闭，AdamW Distributed Optimizer |
| 通信 | 原生异步 DP Reduce-Scatter，40M-element bucket 上限，37 个 bucket group/rank；测试目标为第 35 组 |
| Replay 与设备流 | P12 晚桶路径，在第 35 个 DP bucket 提交后主动执行第 1 层 QKV Replay；每个稳态 step 目标触发一次；`CUDA_DEVICE_MAX_CONNECTIONS=1`，GPU 时钟未锁 |
| default | 清除 `NCCL_MAX_CTAS`，NCCL 自动选择 CTA 数 |
| cap8 | 仅设置 `NCCL_MAX_CTAS=8`；不覆写算法、协议或 channel 参数 |
| 源码 | 复用已有研究分支的原生 QKV Replay 路径；本轮未修改 Megatron 训练源码或默认训练行为 |

Replay 的真实 BF16 GEMM 形状为 **M×N×K = 2048×3072×2560**，对应 Qwen3-4B、TP2、Seq2048、MBS1 的 QKV 投影。NSYS Kernel 名称含 Ampere BF16 `s16816gemm` TensorOp 标记，确认使用 Tensor Core。目标 Replay NVTX 区间还包含前置 RMSNorm；表中 GEMM 时长只计 GEMM Kernel。

PyTorch Reduce-Scatter 包装层记录的目标输入为 50,468,096 个 FP32 元素（201.87 MB），输出为 12,617,024 个 FP32 元素（50.47 MB）。这是目标调用的张量大小；40M 是配置 bucket 上限，不能替代运行时实际张量量。

### 测量阶段

| 阶段 | 配置规模 | 目的与计时口径 | 判据/结果 |
|---|---:|---|---|
| 环境与源码审计 | 1 套 | 固定 GPU、驱动、CUDA/NCCL/TE/NSYS 和训练源码版本；检查设备空闲 | PASS |
| 正确性先导 | 2 次启动，每次 3 步、8 ranks | 两个 CTA 条件均运行全量梯度分片和更新参数 SHA-256 对照 | PASS，所有 rank/step 完全相同 |
| NSYS 独立诊断 | 2 次启动，每次 3 步，只采第 2 步 | 关联 bucket 35、NCCL Kernel 网格、QKV Replay GEMM、同卡交叠；Profiler 不用于性能结论 | PASS，CTA 24→8，8/8 rank 有交叠 |
| 正式无 Profiler 性能 | 6 次启动，每条件 3 次，每次 10 步 | 前 5 步预热，取第 6–10 步日志 Step Time 中位数；顺序 D/C、C/D、D/C | 未达到 cap8 稳定收益判据，CTA 方向 NO-GO |

正式运行的每个 rank sidecar 均确认 37 个异步 RS group、312 次原生 QKV 调用以及每个稳态 step 一次 Replay 命中、消费和释放。step 样本用于计算单次启动中位数，独立启动才作为重复单位。GPU 时钟未锁定。

## 3. 正确性与观测完整性验证

| 验证项 | 覆盖 | 结果 |
|---|---|---|
| 完整数值摘要 | default 与 cap8，各 8 rank × 3 步；归约梯度分片、更新后参数与 loss | 所有 rank、step 的 SHA-256 与 loss 完全相同 |
| 正式训练状态 | default 与 cap8，各 3 次独立启动 × 10 步 × 8 rank | 6/6 启动完成；所有日志无跳步和 NaN；loss 序列相同 |
| 通信结构 | 每 rank 每 step 37 个异步 DP RS，bucket group 顺序保持一致 | PASS |
| Replay 生命周期 | 稳态 step 的第 1 层 Replay 一次命中、一次消费、一次释放 | PASS |
| 实际 GPU 并发 | NSYS 诊断 step 的 target group 35 RS 与 layer 1 prefetch GEMM | 两条件均为 8/8 rank 出现非零 Kernel 区间交集 |
| NCCL 网格确认 | NSYS SQLite `gridX×gridY×gridZ`，并与 NCCL INFO 调优记录核对 | 目标 RS default 为 24 CTA、cap8 为 8 CTA |

两次正确性启动使用同一初始化种子和模型权重；每 rank、每 step 的完整摘要比较通过。首个训练 step 未触发主动 Replay，后续 step 才命中，这是该路径原有初始化行为，不作为错误或缺失样本。

一次早期正确性启动在模型加载前因 sidecar 的权重加载模块搜索路径错误退出。修正导入路径后重新运行并通过；该启动未进入训练，不纳入任何结果统计，保留在运行记录中。

## 4. 性能评估与定量测量

### 无 Profiler 的训练 Step Time

| 配置 | 独立启动数 | 启动中位数均值 ± 标准差（ms） | 启动中位数的中位数（ms） | 启动范围（ms） | 相对 default 中位变化 |
|---|---:|---:|---:|---:|---:|
| NCCL default | 3 | 1648.2 ± 16.1 | 1644.3 | 1634.4–1665.9 | 基线 |
| `NCCL_MAX_CTAS=8` | 3 | 1645.9 ± 9.6 | 1645.2 | 1636.7–1655.9 | +0.9 ms，+0.055%（略慢） |

| 配对次序 | default 中位数（ms） | cap8 中位数（ms） | cap8 相对变化 | 方向 |
|---|---:|---:|---:|---|
| D→C | 1665.9 | 1655.9 | +0.600% | cap8 较快 |
| C→D | 1644.3 | 1645.2 | −0.055% | cap8 较慢 |
| D→C | 1634.4 | 1636.7 | −0.141% | cap8 较慢 |

正变化表示 cap8 更快。三组配对变化的中位数为 −0.055%，方向不一致。每个条件只有三次启动，未计算推断性置信区间；应将报告范围视为小规模筛查，不把 0.9 ms 差异解释为真实优劣。

### 单次 NSYS 诊断中的目标 Kernel

| 配置 | 目标 RS CTA | RS block | RS Kernel 驻留中位数［rank 范围］（μs） | Replay GEMM 中位数［rank 范围］（μs） | RS∩GEMM 中位数［rank 范围］（μs） | 交叠 rank |
|---|---:|---:|---:|---:|---:|
| NCCL default | 24 | 544 threads | 2561.8［834.8, 2869.7］ | 263.6［138.5, 265.1］ | 263.6［21.5, 265.1］ | 8/8 |
| `NCCL_MAX_CTAS=8` | 8 | 544 threads | 2282.9［1512.2, 2452.3］ | 200.5［197.4, 204.0］ | 200.5［197.4, 204.0］ | 8/8 |

这些数值来自每条件一条带 profiler 的 trace，rank 不是独立重复。default 下 rank 到达与目标 Kernel 时序的离散较大；表中驻留时间和交叠不能替代无 profiler 关键路径或训练 Step Time。目标 NCCL Kernel 完成时间包络分别为 2871.2 μs 与 2461.6 μs，同样只作 trace 诊断观察。

### CTA cap 对同一步其它 NCCL 原语的影响

下表是每条诊断 trace 捕获到的 NCCL Kernel CTA 频数；样本是 Kernel 调用，不是独立重复。

| 原语 | default CTA 分布 | cap8 CTA 分布 | 判断 |
|---|---|---|---|
| All-Gather | 24：296 | 8：296 | 大消息 TP AG 同样被限制 |
| Reduce-Scatter | 24：296 | 8：296 | 目标及其它 DP RS 均受影响 |
| All-Reduce | 1：232、4：8、24：9344 | 1：232、4：8、8：9344 | 大消息 AR 改变；小消息网格不变 |
| Broadcast | 1：64、2：192 | 1：64、2：192 | 观测计数未变 |

NCCL 自动选择的大消息 AG/RS/AR 均为 Ring/Simple；target RS 的 channels 范围从 0–23 变为 0–7。小消息集体仍使用 Ring/LL。CTA 上限因此改变了多个训练通信算子及其 channel 网格，不是仅对第 35 组 RS 的局部处理。

## 5. 深度分析与机制探讨

### 直接实测结果

- P21 受控微基准的 4 MiB RS × QKV GEMM 曾显示 cap8 改善联合时间；本实验把同一问题放到 201.9 MB 级 DP RS、真实训练的 rank/stream 负载及 TP 通信共存条件下。
- default 的目标 RS 24 CTA 和 cap8 的 8 CTA 都与目标 Replay GEMM 实际交叠。受控调参确实改变了 NCCL launch 网格，但训练 Step Time 没有出现一致下降。
- 单条 trace 中 cap8 的 Replay GEMM 驻留较短，说明该交叠点的计算进度可能受 CTA/channel 配置影响；但同一 cap 同时改变 TP AG/AR，且 trace 只有一次，不能从该趋势建立训练级因果结论。
- NCCL 日志显示算法/协议保持 Ring/Simple，而 channel 数随 CTA 上限改变。该实验检验的是“默认自动调优与全局 CTA cap”的实际效果，不是保持全部其它 launch 参数不变的 RS-only 因果干预。

### 机制解释与研究决策

**一种可能解释是，default 下 24 个 NCCL CTA 会让可并发的 QKV Replay GEMM 变慢，而 cap8 给 GEMM 留出更多执行资源；但真实训练的主要完成时间还由其它 TP/DP collective、rank 到达和等待关系共同决定。**本轮没有直接采集 SM 活跃度、Tensor Core 利用率、HBM/L2 或 NVLink 计数器，以上只能作为待验证解释，不能视作已证实机制。

真正的决策量是独立无 profiler 的训练步时，而不是 Kernel 交叠长度。三对中 cap8 仅一对快 0.60%，另两对微幅变慢；默认配置整体中位数也略快 0.9 ms。现有数据因此支持**对当前真实训练负载停止 CTA cap 优化，继续使用 NCCL 默认自动调优**，而不支持“RS 默认 24 CTA 在所有并发情形下最优”的一般性结论。

## 6. 局限性、决策建议与后续工作

- **适用范围：**单机 A100（运行前检查 GPU 均无进程、显存占用为 0）、Qwen3-4B、TP2/DP4/PP1、Seq2048/MBS1/GBS32、mock tokens、单个晚桶 QKV Replay。未覆盖其它 batch、序列、bucket、模型、拓扑或通信负载。
- **小样本：**每条件三次正式独立运行、每条件一条 trace；Step Time 配对方向不一致，不足以分辨小于 1% 的真实变化。本轮不报告推断性置信区间。
- **干预范围：**`NCCL_MAX_CTAS` 同时限制 AG、RS、AR 等大消息操作。不能把训练步时差归因到目标 RS；没有逐 primitive 的训练收益分解。
- **通信计时边界：**RS 表中是 NCCL GPU Kernel 驻留，不是独立测得的 Python Work 端到端耗时。另记录了 group finish 主机区间，但它不能替代目标通信的 rank 间关键路径完成时间。NCCL Kernel 交叠也不等于可回收的 Step Time。
- **Profiler 与硬件计数器：**NSYS 仅用于结构诊断；正式性能关闭 Profiler。未测 SM/Tensor Core 活跃、L2/HBM/NVLink 流量，也未锁 GPU 时钟。单条 trace 的 rank 离散不能外推为无 profiler 的服务时间分布。
- **代码复用边界：**本轮复用了 P12 的训练研究源码快照和外部 Qwen 转换权重；CTA 实验归档分支没有修改 Megatron 原生训练代码。运行时 sidecar 会包裹训练入口记录元数据，其影响仅存在于两条诊断和训练计时进程中。
- **决策：**CTA 优化方向 **NO-GO**。P21 微基准观察到的联合收益没有在本次真实训练 Step Time 中稳定复现；按研究预案，不继续投入 CTA 扫描或自动调优策略开发。若未来出现新的可隔离、可直接缩短消费者等待的真实通信窗口，再以局部干预重新立项。

## 附录：数据溯源与档案索引

| 证据 | 档案位置或字段 |
|---|---|
| 前序研究依据 | P21：[资源竞争报告](../p21_gpu_resource_contention_20261201/EXPERIMENT_REPORT.md)；P22：[真实训练 CTA 调查](../p22_megatron_nccl_cta_survey_20261201/EXPERIMENT_REPORT.md) |
| 实验设计及阶段门槛 | `DESIGN.md` |
| 运行与训练路径入口 | `run_case.py`、`entry.py`、`exact_entry.py`、`analyze_trace.py`、`summarize.py` |
| 机器可读汇总 | `data/summary.json`：每次启动的 step samples/中位数、配对差、trace 每 rank RS/GEMM/overlap、每原语 CTA 频数 |
| 全量正确性摘要 | `data/correctness_hashes.json`：rank、step、loss、reduced-gradients SHA-256、updated-parameters SHA-256 |
| 正式运行逐 rank 数据 | `data/raw/perf_{default,cap8}_r{1,2,3}/`：压缩 `rank*.json`、`train.log`、`manifest.json`；源服务器完整目录记录在 `data/raw_artifacts.json` |
| 正确性运行与启动失败 | `data/raw/verify_default_r2/`、`data/raw/verify_cap8/`、`data/raw/verify_default/`；最后一项是修复导入路径前、训练未启动的失败记录 |
| NSYS 诊断归因 | `data/raw/trace_{default,cap8}/` 中归档 `nvtx_attribution.json`、`tasks.json`、`comm.json`、`trace_analysis.json` 的压缩副本；CTA Grid 字段由 `analyze_trace.py` 查询 SQLite `gridX/gridY/gridZ/blockX` 后生成 |
| NCCL 算法/协议 | `data/nccl_tuning_{default,cap8}.txt.gz`：`NCCL INFO <op>: <bytes> Bytes -> Algo <...> proto <...> channel{Lo..Hi}` 原始选择行 |
| 大型 profiler 文件 | 服务器 `/mnt/si002365wekc/zwx/code/recom/qwen3_bench/results/p23_nccl_cta_replay_training_20261201/trace_{default,cap8}/trace.nsys-rep` 与 `trace.sqlite`；尺寸和 SHA-256 在 `data/raw_artifacts.json` |
| 环境快照 | `data/gpu-summary.txt`、`data/nvidia-smi-topo.txt`、`data/lscpu.txt`、`data/software-versions.txt`、`data/nsys-version.txt` |
| 输入权重和模型配置校验 | `data/model_input_sha256.txt` |
| 研究源码版本 | P23 父 commit 见 `data/p23_parent_commit.txt`（P22 commit `252a181992187ff50ff510407b70751fa409eaef`）；实际 P12 训练代码为干净的 `research/layerwise-fine-recompute` commit `ea28d9c6b12545447d7f591d6c0bb1e6be89e1ba`，工作树状态见 `data/training_source_status.txt` |
| 环境与运行复现 | `DESIGN.md` 记录阶段规模；所有运行命令和有效环境在对应 `manifest.json`，使用 `python run_case.py {default,cap8} {verify,trace,perf} <output> --steps N` 重跑 |
| 运行文件清单 | `data/raw_artifacts.json`：每个原始运行文件的服务器绝对路径、字节数和 SHA-256 |
