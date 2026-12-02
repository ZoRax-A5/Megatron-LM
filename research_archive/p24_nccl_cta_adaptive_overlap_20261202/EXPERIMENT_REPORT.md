# P24：真实 Megatron 训练高强度通算重叠下的 NCCL CTA 自适应能力

## 1. 核心摘要（Executive Summary）

本实验在 Qwen3-4B TP2/DP4 的原生训练重叠和三层 QKV 主动 Replay × DP Reduce-Scatter 两种场景中，比较 NCCL 默认 CTA、固定 8 CTA 和固定 32 CTA。**六组 CTA 条件均有真实 NCCL × GEMM 并发，且三次独立、无 Profiler 性能测量没有显示固定 CTA 稳定优于默认策略；CTA 优化方向判定 NO-GO，后续保留 NCCL 默认调优。**该结论适用于本机 A100、该模型/批次/拓扑与 Replay 触发点，不证明 NCCL 内部调优显式识别了 Replay。

- 原生场景每 rank 的 NCCL × GEMM Kernel 交叠 pair 为 649–788 个；主动 Replay 场景的目标 bucket 0 与三层 Replay GEMM 在每种 CTA 下均于 6/8 rank 实际重叠。
- 原生场景 CTA8、CTA32 的 Step Time 中位数分别比 default 慢 0.36% 和 0.13%；主动 Replay 场景分别慢 0.98% 和 2.31%。样本数为每条件 3 次，期间出现间歇性长 step，差异不足以支持通用结论。
- CTA 固定值全局影响大型 TP All-Gather、All-Reduce 与 DP Reduce-Scatter；大消息操作的实际网格从 24 改为 8 或 32，算法/协议保持 Ring/Simple。性能差异不能归因于目标 RS 单一原语。
- 主动 Replay 与按需重计算的完整梯度分片、更新参数哈希及 loss 在 8 rank × 3 step 全部相同。主动组相对无选择性重计算组测得的峰值 allocated 下降约 28.9 MiB，但该收益很小，且只来自一次短程验证。

## 2. 实验环境与方法

| 项目 | 配置 |
|---|---|
| GPU / 拓扑 | 单机 8×NVIDIA A100 SXM4 80GB；所有 GPU 对之间报告 NV12；PCIe/NIC 与 CPU NUMA 详见环境快照 |
| 软件 | Driver 570.172.08、CUDA 12.9、PyTorch 2.7.0a0+79aa17489c.nv25.04、NCCL 2.26.3、Transformer Engine 2.2.0+c55e425、NSYS 2025.2.1.130 |
| 模型与并行 | Qwen3-4B、BF16、TP2/DP4/PP1、Sequence Parallel 关闭；Seq2048、MBS1、GBS32（8 个 micro-batch）、mock tokens、seed 1234 |
| 训练通信 | Megatron Distributed Optimizer、异步 DP Reduce-Scatter、40M-element bucket 配置；每步记录 37 个 DP bucket group |
| A：原生重叠 | 不启用主动 Replay 或选择性重计算；使用 Megatron 原生 TP/DP 计算通信重叠 |
| B：主动重计算 | QKV layers 1–3 在最后一个 micro-batch 做选择性重计算；bucket group 0 提交后主动 Replay 三个 QKV；其余 micro-batch 的同三层仍在 backward 按需重计算 |
| B 对照 | 同样 3 层 × 8 micro-batch 的 24 次 QKV 重计算，全部在 backward 按需执行；不提前 Replay |
| CTA 设置 | default：不设 MIN/MAX；CTA8：`NCCL_MIN_CTAS=8`、`NCCL_MAX_CTAS=8`；CTA32：MIN/MAX 均为 32。NCCL 文档说明 MIN/MAX 范围及用于固定 CTA 的方法；本实验另以 NSYS Grid 实测确认。 [NCCL 2.26 环境变量文档](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2262/user-guide/docs/env.html) |

主动 Replay 对应 Qwen3-4B、TP2、Seq2048 的 BF16 QKV GEMM，形状 M×N×K = **2048×3072×2560**。NSYS Kernel 名称包含 `ampere_bf16_s16816gemm`，确认使用 Ampere Tensor Core。其它 NCCL 算法、协议、channel、CUDA Stream 配置不覆写；GPU 时钟未锁定。

正式性能测量关闭 Profiler。每个配置进行 3 次独立启动，每次 10 步，丢弃前 5 步预热；每次取 Megatron 日志第 6–10 步 Step Time 的中位数作为一个独立样本。七个条件按预定随机交错顺序运行：A/B 各 3 个 CTA 条件，另加 B 的按需重计算/default 对照。统计表中的均值 ± SD 是三个启动中位数的均值和样本标准差。

NSYS 独立诊断每个 A/B × CTA 条件各采 1 条 3-step trace，只捕获第 2 步；用 SQLite Kernel Grid、CUDA Kernel 区间和 NVTX/CUDA correlation 识别 CTA、实际 GEMM×NCCL 并发及 Kernel 驻留。Kernel 区间交集只用于说明并发，Step Time 才是端到端性能指标。通信 API 的端到端完成时间没有单独测量。

## 3. 正确性与观测完整性验证

确定性验证覆盖无选择性重计算、按需重计算、主动 Replay 三组。每组均使用固定种子和相同权重；主动组和按需组分别与无重计算基线比较。

| 验证项 | 覆盖与结果 |
|---|---|
| Loss | 8 ranks × 3 steps；主动与按需组均与 native 逐项精确相同 |
| 梯度与参数 | 每个 rank 的完整 reduced gradient shard 和更新后参数张量以 SHA-256 摘要比较；24 rank-step 全部相同 |
| Replay 生命周期 | 每稳态 step、每 rank 恰有 3 个主动 checkpoint；3/3 cache hit、反向消费并释放；无 fallback。每步总 QKV 调用 312 次，其中 288 次原始前向、24 次与按需对照工作量匹配的重计算 |
| NCCL 通信结构 | 每 rank 37 个 DP RS group；所有 CTA trace 均观察到对应 bucket group 0 的一条 RS Kernel，Grid CTA 与配置一致 |
| 正式训练 | 21/21 次启动完成 10 步；所有日志 skipped iteration 和 NaN 计数为 0；主动 Replay 每组每个稳态 step 的生命周期断言通过 |
| 显存 | 正确性验证单次峰值：native max-rank peak allocated 22.3315 GiB，active Replay 为 22.3033 GiB（少 28.9 MiB）；按需对照为 22.3036 GiB。CUDA reserved 另行记录，不与 allocated 混用 |

显存差异只有一次短程验证，不足以建立稳定节省幅度。active 与按需组几乎相同，说明提前 Replay 本身没有测出额外显存收益；小幅下降来自本次选择性 QKV 重计算路径相对 native 的比较。

## 4. 性能评估与定量测量

### 无 Profiler 的训练 Step Time

| 场景 | CTA | 独立启动数 | 启动中位数均值 ± SD（ms） | 启动中位数（ms） | 启动范围（ms） | 相对同场景 default 中位数 |
|---|---:|---:|---:|---:|---:|---:|
| A 原生 | default | 3 | 1656.3 ± 23.7 | 1648.6 | 1637.4–1682.8 | 基线 |
| A 原生 | 8 | 3 | 1664.2 ± 21.5 | 1654.6 | 1649.2–1688.8 | +0.36%（较慢） |
| A 原生 | 32 | 3 | 1656.0 ± 33.1 | 1650.7 | 1625.9–1691.4 | +0.13%（较慢） |
| B 主动 Replay | default | 3 | 1646.0 ± 8.7 | 1641.0 | 1640.9–1656.0 | 基线 |
| B 主动 Replay | 8 | 3 | 1682.1 ± 54.0 | 1657.0 | 1645.2–1744.1 | +0.98%（较慢） |
| B 主动 Replay | 32 | 3 | 1663.6 ± 27.7 | 1678.9 | 1631.6–1680.3 | +2.31%（较慢） |
| B 按需对照 | default | 3 | 1655.7 ± 14.3 | 1662.7 | 1639.2–1665.1 | 主动组中位数低 1.31% |

正变化表示固定 CTA 的 Step Time 比 default 慢。按三个运行轮次索引对照，A/CTA8 的方向为 1 次快、2 次慢；A/CTA32 为 1 次快、2 次慢。B/CTA8 三次均慢（+0.26% 至 +5.32%）；B/CTA32 两次慢、一次快（−0.57% 至 +2.31%）。

B 的主动 Replay/default 相对按需/default 的三个轮次变化为 −1.31%、−0.55%、+0.10%；中位数较低，但方向仅 2/3 一致，不足以宣称稳定整步加速。B/CTA8 第二轮包含 2.619 s 的稳态 step，令该启动中位数升至 1744.1 ms；其它配置也出现个别约 2.2–2.7 s 的长 step。长 step 原始值保留，未剔除，成因未测量。

### NSYS Kernel CTA 与实际交叠

每个 CTA 条件各一条 NSYS trace。表中 NCCL Kernel 调用数来自捕获稳态 step；交叠时长是指定的 Reduce-Scatter Kernel 与目标 Replay GEMM Kernel 的设备时间区间并集，不是通信端到端时间。

| 场景 | CTA 配置 | group 0 RS Grid CTA | 目标 Replay GEMM 数/ rank | 目标 RS×Replay GEMM 有交叠的 ranks | 交叠并集（每个有交叠 rank，ms） |
|---|---|---:|---:|---:|---:|
| B 主动 Replay | default | 24 | 3 | 6/8（GPU 0–3、6–7） | 0.788–0.794 |
| B 主动 Replay | 8 | 8 | 3 | 6/8（GPU 0–1、4–7） | 0.592–0.602 |
| B 主动 Replay | 32 | 32 | 3 | 6/8（GPU 2–7） | 0.984–0.991 |

group 0 的 bucket 为 45,225,216 个 FP32 元素；RS 包装记录的输入/输出分别为 180.90 MB / 45.23 MB。三个 QKV Replay GEMM 在 default、CTA8、CTA32 trace 中的 Kernel 驻留中位数分别为 262.8、198.1、327.6 μs（每设置 24 个 GEMM Kernel 样本，来自 8 rank × 3 层）。GPU4/5（default）及 GPU2/3（CTA8）、GPU0/1（CTA32）没有与目标 group 0 RS 的直接 Kernel 区间交集。

| 场景 | CTA | 8 rank 的原生 DP RS × 训练 GEMM 区间交集范围（ms/rank） | 捕获步所有 NCCL×GEMM Kernel pair 范围（pairs/rank） |
|---|---:|---:|---:|
| A 原生 | default | 27.9–58.0 | 649–678 |
| A 原生 | 8 | 57.2–76.9 | 715–788 |
| A 原生 | 32 | 25.4–54.6 | 650–667 |
| B 主动 Replay | default | 28.0–66.6 | 647–692 |
| B 主动 Replay | 8 | 50.1–76.9 | 722–839 |
| B 主动 Replay | 32 | 24.8–54.6 | 653–678 |

pair 范围是单条 trace 捕获步、同一 rank 上所有 NCCL 与名称含 GEMM 的 CUDA Kernel 的区间相交 pair 数。原生场景 default 24 CTA 下，八个 rank 均观察到 DP RS 与训练 GEMM 的交叠；独立 trace 的各 CTA 设置都观察到大消息 NCCL 与 GEMM Kernel 并发。

### CTA 对其它 NCCL 原语的影响

| 原语 / Grid | default | CTA8 | CTA32 | 算法/协议观察 |
|---|---:|---:|---:|---|
| All-Gather，大消息 | 24 CTA：296 | 8 CTA：296 | 32 CTA：296 | Ring / Simple |
| Reduce-Scatter，大消息 | 24 CTA：296 | 8 CTA：296 | 32 CTA：296 | Ring / Simple |
| All-Reduce，大消息 | 24 CTA：9,344 | 8 CTA：9,344 | 32 CTA：9,344 | Ring / Simple |
| All-Reduce，小消息 | 1 CTA：264；4 CTA：8 | 同左 | 同左 | Ring / LL 等小消息选择 |
| Broadcast | 1 CTA：64；2 CTA：192 | 同左 | 同左 | 未随 CTA 改变 |

本 Qwen3 Dense TP2/DP4 负载未观察到 A2A 或 P2P。大消息 collective 的 channel 范围随 CTA 从 0–23 改为 0–7 或 0–31；算法与协议未改变。因此实验比较的是全局 NCCL CTA 约束，不是仅对目标 RS 的局部干预。

## 5. 深度分析与机制探讨

### 直接测量结果

- **两种重叠场景都具有可观测的真实并发。**原生场景八 rank 都有 DP RS×训练 GEMM 的时间交集。主动 Replay 场景三层目标都实际生成、消费；固定 8/32 CTA 改变了哪些 rank 与 group 0 RS 相交，但始终是 6/8 rank。
- **CTA 改变会影响 Replay GEMM Kernel 时长。**单条 NSYS trace 中，CTA8 的目标 GEMM 驻留中位数比 default 短，CTA32 比 default 长；目标 group 0 的 Replay-GEMM/RS 交集也随之变化。NSYS 只用于这类结构诊断，不能代表无 Profiler 服务时间。
- **Kernel 变化没有转成固定 CTA 的整步优势。**21 次无 Profiler 启动中，原生场景固定 CTA 的中位 Step Time 均略慢于 default；Replay 场景 CTA8/32 的中位数更慢，且长 step 造成较大离散。没有出现固定配置重复、稳定地缩短训练 Step Time 的证据。
- **主动 Replay 相对按需控制的整步差异不稳定。**三个轮次有两次较快、一次基本持平反向；峰值 allocated 与按需控制仅差约 0.35 MiB，未测出主动时机本身的显著显存变化。

### 机制解释与科研判断

**数据支持“CTA 会改变同一训练 step 内各 rank 的计算/通信交叠形态”，但不支持“默认 CTA 在主动 Replay 下存在稳定的整步性能不足”。**CTA8 的 GEMM Kernel 较短却没有带来 Step Time 降低；CTA32 的 GEMM 驻留和重叠更长也没有改善整步时间。通信与计算可能互相争用 GPU 执行资源，但本实验没有 SM 活跃度、Tensor Core 利用率、HBM/L2 流量等硬件计数器，不能把这些时间变化唯一归因于资源竞争。

此外，`NCCL_MIN_CTAS`/`NCCL_MAX_CTAS` 对 AG、RS、AR 等大消息操作同时生效。端到端步时变化也包含 TP collective、rank 到达偏斜和间歇性长 step。Kernel 时间交集不等于被隐藏的通信时间；本轮没有将 group 0 RS 的 API 提交到全 rank Work 完成关键路径独立计时。因此 CTA32 单条 trace 中更长的 Replay GEMM 驻留只能作为伴随观察，不是训练退化的因果证明。

**科研决策：固定 CTA 对本轮两类真实负载均未带来可重复的整步收益，P24 判定 CTA 优化方向 NO-GO。**P21 的受控微基准观察不能直接外推为真实训练收益；P23 的单次 Replay 影响较小，本轮虽提高到每步三个提前 Replay，仍未发现默认策略稳定落后于固定配置。当前应停止 CTA 扫描，不启动调度器或 NCCL 内部实现研究。

## 6. 局限性、决策建议与后续工作

- **适用范围有限：**单机 NV12 A100、Qwen3-4B、TP2/DP4/PP1、Seq2048/MBS1/GBS32、mock tokens；未覆盖 MoE EP、A2A/P2P、其它拓扑、模型或批次。
- **统计样本较小：**每个正式条件 3 次独立运行，每次只有 5 个稳态 step 样本。我们报告跨启动中位数的 mean ± SD，不报告推断性置信区间。个别 2.2–2.7 s 长 step 出现在多个 CTA 条件，来源未测量。
- **Profiler 诊断边界：**每个结构条件只有一条短 NSYS trace，Profiler 有扰动；rank 间交叠变化不是独立性能重复。正式 Step Time 关闭 Profiler。
- **显存边界：**active/native 仅比较一次 3-step 验证运行的 peak allocated；28.9 MiB 差异小，尚未跨独立重复验证，也不能外推到更长序列或更大 batch。
- **缺少资源计数器：**未采 SM、Tensor Core、HBM、L2 或 NVLink 专用硬件计数器；GPU 时钟未锁。机制解释限定为 Kernel 时间线相关性。
- **通信完成口径：**测量 NCCL Kernel 驻留及完整训练 Step Time；目标 RS API 到跨 rank Work 完成时间未独立测量，无法计算严格的通信隐藏收益。
- **CTA 干预范围：**固定 MIN/MAX 同时改变多种原语。其它 collective 的算法/协议保持不变，但不能把步时差因果归属给目标 RS。

**决策：停止 P24 CTA 方向，默认使用 NCCL 自动调优。**如未来出现可隔离、处于训练关键路径且能跨启动复现的通信等待窗口，应先重新证明该窗口能改变整步完成时间，再讨论局部 CTA 研究。本轮主动 Replay 相对按需控制的 1.31% 中位差异因轮次方向不一致，作为未验证信号保留，不据此开启调度器开发。

## 7. 附录：数据溯源与档案索引

| 证据 / 复现内容 | 档案位置、字段或命令 |
|---|---|
| P24 设计、门槛与矩阵 | `DESIGN.md`；`data/performance_schedule.json` 保存三轮随机交错顺序 |
| 研究代码与入口 | `run_case.py`（单条件训练/trace）、`run_matrix.py`（21 次正式矩阵）、`entry.py`（NVTX/状态 sidecar 与 P24 运行时目标扩展）、`exact_entry.py`（完整梯度/参数指纹）、`analyze_trace.py`（NSYS SQLite 解析）、`summarize_results.py`、`archive_artifacts.py` |
| 汇总与可机器读取结果 | `data/performance_summary.json`（逐条件 run medians、mean/SD/range、相对变化）；`data/formal_runs.json`（21 次逐步时间、稳态样本、显存峰值）；`data/trace_matrix_summary.json`（CTA、Kernel pair、rank 区间和 group 0 目标交叠）；`data/correctness_summary.json`；`data/memory_summary.json` |
| 正式无 Profiler 原始数据 | `data/raw/perf_{native,replay,ondemand}_{default,cta8,cta32}_r{1,2,3}/`：压缩 `train.log`、8 个 rank JSON 和逐运行 manifest；ondemand 仅有 default 条件 |
| 正确性验证原始数据 | `data/raw/verify_{native,ondemand,replay_scan}/`：压缩逐 rank sidecar、完整梯度分片/更新参数 SHA-256 摘要、Loss 与 manifest |
| NSYS 诊断与字段映射 | `data/raw/trace_{native,replay}_{default,cta8,cta32}/`：`trace_analysis.json`、`kernel_pairs.json`、`target_group_overlap.json`、压缩 `tasks/comm/nvtx_attribution/nccl_kernels` 与 rank sidecar；CTA=`gridX×gridY×gridZ`，Kernel 字段及 NCCL 原语解析由 `analyze_trace.py` 生成 |
| 大型 NSYS 文件 | 六条 `trace.nsys-rep`/`trace.sqlite` 留在服务器本地；绝对路径、字节数、SHA-256 和生成命令见 `data/trace_artifacts.json`。重跑单条 trace：`python research_archive/p24_nccl_cta_adaptive_overlap_20261202/run_case.py replay default trace <output_dir> --steps 3`；CTA8/32 与 native 替换参数即可 |
| 环境快照 | `data/environment/`：GPU UUID/驱动/最大时钟、NVLink/PCIe 拓扑、CPU、NSYS、PyTorch/CUDA/NCCL/TE 版本、模型配置和输入权重 SHA-256 |
| 代码版本 | P24 分支从 P23 commit `fa299ae0dc181de7ee7153f883f33e893e49cc6f` 创建；实际 Megatron 训练源码干净 commit `ea28d9c6b12545447d7f591d6c0bb1e6be89e1ba`。训练源码未修改；多层触发扩展只存在于 P24 sidecar 进程 |
| 失败先导 | `data/failed_pilots.json` 与 `data/raw/failed_pilots/` 记录初次只找到 layer 1 pending checkpoint 的失败运行；未计入性能结果。最终方案扫描 DP bucket 回调，在目标 backward 消费之前对可用的 layers 1–3 进行 Replay |
| 前序依据 | [P21 资源竞争微基准](../p21_gpu_resource_contention_20261201/EXPERIMENT_REPORT.md)、[P22 真实训练 CTA 调查](../p22_megatron_nccl_cta_survey_20261201/EXPERIMENT_REPORT.md)、[P23 Replay×RS CTA 比较](../p23_nccl_cta_replay_training_20261201/EXPERIMENT_REPORT.md) |
