# P27 · MoE 真实训练中主动重计算与通信重叠

## 1. 核心摘要（Executive Summary）

**五种通信原语均验证了实际交叠与训练正确性。当前固定 Replay 触发策略的上线决定为 NO-GO。**A2A 提供了最大的 GPU 执行窗口，但 Dispatch 与 Combine 在三轮正式配对中的步时中位变化分别为 +7.45% 和 +6.59%，且两组的峰值 allocated 均增加。本轮没有路径同时证明步时和显存收益。

- 24/32 层的 Expert FC1 构成固定工作量，覆盖两个流水段和所有 micro-batch。六组的八卡三步完整张量对照逐位通过。
- Combine 和 Dispatch 分别覆盖全量 Replay GEMM 时间的 22.36% 和 17.59%。DP AG、DP RS、TP AR 和 P2P 均有实际交叠，覆盖范围为 2.71%–5.74%。
- 正式性能包含 25 次独立启动。AG 的配对中位步时慢 2.12%。RS、AR、P2P 已按噪声判据补测，仍未建立稳定步时收益。

**原生基线补测。**四轮 BL／RO 对照表明，RO 的配对中位步时比无重计算 BL 增加 5.99%（53.2 ms/步），峰值 allocated 变化 −0.02%。六条 CO 各补一次同轮对照，步时均长于 BL 和 RO。

## 2. 实验环境与方法

| 项目 | 配置 |
|---|---|
| GPU | 单机 8× A100-SXM4 80GB，GPU 间 NV12，驱动 570.172.08 |
| 软件 | PyTorch 2.7.0a0+79aa17489c.nv25.04，CUDA 12.9，NCCL 2.26.3，TE 2.2.0+c55e425，NSYS 2025.2.1 |
| 模型 | 32 层 GPT MoE，约 0.57B 参数，Hidden 512，Expert FFN 2048，8 attention heads，8 experts，Top-2，BF16、TE Grouped GEMM |
| 并行 | TP2、Dense DP2、PP2、EP2、ETP1、CP1，Sequence Parallel 开启，非交错 1F1B |
| 训练 | 随机初始化，seed 42，mock tokens，Seq2048、MBS1、GBS8，共 4 个 micro-batch/rank/步 |
| 优化器与通信 | AdamW Distributed Optimizer，原生异步梯度 RS 与参数 AG，首流水段配置 2M-element bucket。NCCL 默认算法、协议与 CTA |
| 固定工作量 | 24 层 Expert FC1，两个物理 stage 各 12 层，所有 micro-batch 均纳入。每步共 384 个 rank-local FC1，约 1.649 TFLOP |
| Recompute-Only（RO） | 1.649 TFLOP | — | 选定 FC1 在反向按需执行 |
| 主动组 | 仅在对应的原生通信提交后尝试提前一个已就绪 FC1。余下 FC1 在反向按需执行 |

本报告的性能对照以按需重计算组 RO 为参考。原生训练 BL 的补测与三组对照另见附录。

原请求的 TP2、MoE 与 SP 关闭组合在 MoE 前向被拒绝。保留四个并行度，启用 SP，并以词表并行交叉熵中的原生 TP All-Reduce 作为 AR 目标。基线独立 NSYS 采集首先证实六条通信路径在同一个训练配置中出现。

跨组使用同一个 FC1 checkpoint 实现。原始前向记录输入就绪事件，提前在独立 CUDA stream 运行，反向等待并消费同一个图。DP 触发避开当前通信 bucket 所属的权重。每个触发点最多取一个最早已就绪任务，任务无可用窗口时在反向按需执行。

正式测量关闭 Profiler，每次预热 5 步后测量 12 步。单步取 8 rank 的完整训练迭代最大耗时，包含前向、反向和优化器。每次启动以 12 步的中位数代表步时，吞吐按全局 16,384 tokens 除以该中位数。峰值取稳态采样步和 rank 的 PyTorch allocator 最大值，分别报告 allocated 与 reserved。三轮以不同组别顺序执行，在每一轮内与该轮基线配对。

## 3. 正确性与观测完整性验证

三步正确性测试逐 rank、逐步读取完整张量，核对初始化参数分片、归约梯度分片、更新后的 BF16 参数分片、FP32 master 参数、Loss 和全量 MoE 路由及通信张量。SHA-256 覆盖 dtype、shape 和全部数据字节，另外扫描浮点有限性。EP split 元数据也逐项参与摘要。

PP 末段的原生汇报 Loss 在正确性运行中广播到对应首段。优化器执行、全部 rank 正常结束、同一 FC1 的单次执行与缓存消费释放在每步检查。提前和按需执行合计每 rank/步 48 次，正好覆盖本地 12 层和 4 个 micro-batch。

**六组均逐位通过。**每组 24 个配对 rank-step，共 144 个。单组累计读取 17.22 亿个归约梯度元素、17.22 亿个更新 BF16 参数元素和 17.22 亿个 FP32 master 参数元素。所有 rank 正常退出，无跳步、NaN 或 CUDA 非法访问异常。

## 4. 性能评估与定量测量

### 正式训练性能

| 通信原语 | 每步 FC1 工作量 | 实际交叠比例 | 独立启动 | Step Time（ms） | 配对步时变化 | Tokens/s | Peak allocated（GiB）及变化 | Peak reserved（GiB）及变化 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Recompute-Only（RO） | 4 | 952.7 ± 7.4 | 基线 | 17,199 ± 133 | 2.944 ± 0.002 · 基线 | 3.121 ± 0.006 · 基线 |
| All-Gather | 1.649 TFLOP | 5.57% | 3 | 971.5 ± 17.2 | +2.12% | 16,868 ± 302 | 3.038 ± 0.001 · +3.16% | 3.258 ± 0.000 · +4.25% |
| Reduce-Scatter | 1.649 TFLOP | 5.74% | 4 | 963.3 ± 7.9 | +1.59% | 17,010 ± 139 | 2.948 ± 0.003 · +0.15% | 3.234 ± 0.000 · +3.66% |
| All-Reduce | 1.649 TFLOP | 2.71% | 4 | 961.3 ± 10.8 | +0.91% | 17,046 ± 193 | 2.944 ± 0.002 · +0.02% | 3.117 ± 0.005 · -0.06% |
| All-to-All Dispatch | 1.649 TFLOP | 17.59% | 3 | 1,030.5 ± 6.2 | +7.45% | 15,899 ± 96 | 3.153 ± 0.002 · +7.05% | 3.382 ± 0.010 · +8.37% |
| All-to-All Combine | 1.649 TFLOP | 22.36% | 3 | 1,017.5 ± 12.0 | +6.59% | 16,103 ± 191 | 3.155 ± 0.004 · +7.18% | 3.389 ± 0.010 · +8.44% |
| P2P Send/Recv | 1.649 TFLOP | 3.54% | 4 | 954.3 ± 13.9 | -0.08% | 17,172 ± 248 | 2.955 ± 0.003 · +0.34% | 3.156 ± 0.004 · +1.06% |

绝对值为独立启动的均值 ± 样本标准差。步时列的单次观测是该启动的稳态中位数。百分比均为轮内配对变化的中位数，正步时变化表示变慢。补测覆盖 RS、AR、P2P 及一条配对基线。

### 独立 NSYS 诊断

GPU 交叠表示 NCCL 与重计算在同一设备的不同 stream 上同时驻留。对每个 FC1，计算其 GEMM 与归属目标通信 Kernel 的区间交集并去重。全量重叠比例为各任务交集时长之和除以同一次 Trace 全部选定 FC1 的 GEMM 驻留时长之和。

| 目标 | 提前 FLOP 比例 | 提前覆盖全局层数（稳态） | 目标交叠任务／全部 FC1 | 真实交叠比例 | GEMM 总驻留／交叠（ms） | 目标 NCCL GPU 驻留（ms） 基线→主动组 |
|---|---:|---:|---:|---:|---:|---:|
| All-Gather | 12.50% | 12/24 | 42/768 | 5.57% | 35.023 / 1.952 | 346.843→271.806 |
| Reduce-Scatter | 10.42% | 10/24 | 40/768 | 5.74% | 35.212 / 2.020 | 537.751→661.621 |
| All-Reduce | 12.50% | 3/24 | 23/768 | 2.71% | 35.019 / 0.949 | 14.676→48.304 |
| All-to-All Dispatch | 100.00% | 24/24 | 153/768 | 17.59% | 34.764 / 6.115 | 307.593→330.021 |
| All-to-All Combine | 100.00% | 24/24 | 201/768 | 22.36% | 34.417 / 7.695 | 535.394→489.752 |
| P2P Send/Recv | 5.21% | 2/24 | 29/768 | 3.54% | 34.892 / 1.236 | 3196.307→3559.228 |

提前比例和 GPU 交叠比例来自每组一条 Trace 的两个训练步。每条 Trace 均为 768 个 FC1、3.299 TFLOP。稳态全局层覆盖取正式性能启动的并集。表中驻留和交叠时长按 rank 与诊断步求和，用于比较设备活动量。通信列包含该类全部 NVTX 匹配到的 NCCL 驻留。

GEMM 的配对使用同一个 rank、步、层和 micro-batch 的原位重计算。按需参照中若同时运行另一个 NCCL Kernel，该配对不进入最后一列。

| 目标 | 交叠 GEMM 配对数 | GEMM 驻留变化中位数 | 有额外 NCCL 的交叠任务 | 两侧均无额外 NCCL 的配对数及 GEMM 变化 |
|---|---:|---:|---:|---:|
| All-Gather | 42 | -0.86% | 0 | 42 / -0.86% |
| Reduce-Scatter | 40 | +2.73% | 0 | 40 / +2.73% |
| All-Reduce | 23 | -4.27% | 0 | 23 / -4.27% |
| All-to-All Dispatch | 153 | +7.67% | 0 | 153 / +7.67% |
| All-to-All Combine | 201 | -1.47% | 32 | 169 / -0.22% |
| P2P Send/Recv | 29 | -5.00% | 0 | 29 / -5.00% |

- EP Combine 的交叠任务数最高，其中 32 个任务还与其它 NCCL Kernel 并发。
- 两条 A2A 路径的三轮配对均变慢，峰值 allocated 的配对中位数分别增加 7.05%（Dispatch）和 7.18%（Combine）。
- RS、AR、P2P 各增加一轮配对，在目前固定负载下仍缺乏稳定的步时收益。第三轮 AG 为 −0.06%，其余两轮慢于基线。

## 5. 深度分析与机制探讨

**直接实测。**A2A 两路用原生窗口提前了所有选定任务。Combine 覆盖全量 GEMM 驻留的 22.36%，Dispatch 覆盖 17.59%。DP AG、DP RS 和 P2P 的提前机会集中在首 stage，TP AR 集中在末 stage。原生调用点与图的就绪时机限制了这些组能提前的任务数。

Dispatch payload 的主机调用结束到路由概率 A2A 开始的中位间隔从 0.033 ms 增至 1.273 ms。此处插入的 Replay 提前提交延后了后续概率消息的提交，前一条消息上的 GPU 交叠与这段主机间隔同时存在。

**待验证的机制。**Dispatch 中成功交叠的 FC1 配对 GEMM 驻留中位增加 7.67%，RS 增加 2.73%。Combine 排除两侧额外 NCCL 后，配对中位约减少 0.22%。不同窗口的排队与 peer 到达时机会改变结果，延长的 NCCL 驻留也更容易被筛入交叠样本。现有数据只能描述这些训练时序下的驻留差异。

**整步与显存。**基线为 952.7 ± 7.4 ms（4 次独立启动）。A2A 大量提前执行后，两个流水段的 Replay 图会更早建立。更长的图与缓冲区存活时间是峰值 allocated 上升的一种解释。缓存的逐张量驻留贡献未单独剖析。

## 6. 局限性、决策建议与后续工作

本轮验证 8×A100、固定小型 32 层 MoE 与 mock tokens，支持对这套真正的分布式训练路径做系统性能比较。其它模型规模、真实语料、跨节点与长程收敛未测量。

NSYS 在 CUDA 12.9 驱动上使用其 12.8 trace 库。根据训练进程的实际采集、通信身份和 GEMM 映射审计 trace。Kernel 驻留可能包含设备内等待，硬件计数器和 Compute Sanitizer 未测量。

- 在当前固定触发策略下保持按需重计算。A2A Combine 是本轮容纳最多 GPU 工作的窗口，适合作为后续降低主机提交开销的复核路径。DP RS、AR、P2P 仅在当前规模判为收益未证实。
- 优先复核通信就绪点、下游消费者的实际等待和 Replay 提交成本，再用更大的真实 expert 负载重复对照。保持同一模型工作量和 NCCL 默认配置。
- 本轮每组只有一条有效 Trace，用于定位窗口与辅助解释正式结果。主机插桩、rank 提交偏斜和 Kernel 内等待会改变驻留，GPU 硬件资源竞争程度仍需直接计数器或受控同流实验。

## 附录：数据溯源与档案索引

详见 [实验设计](DESIGN.md)、[基线 Git commit](base_commit.txt)、[GPU](gpus.csv)、[拓扑](topology.txt)、[软件版本](software.json) 和 [NSYS 版本](nsys_version.txt)。

| 证据 | 位置与字段 |
|---|---|
| BL／RO／CO 三组补测 | [原生基线补充报告](BASELINE_FOLLOWUP.md) |
| 机器可读结果 | [summary.json](summary.json) 含 `verify`、`trace`、`launches`、`metrics` 和 `comparisons`。`workload_sha256` 比较逐 rank、逐步的 FC1 层号、micro-batch、token 和 FLOP 序列，附带 Loss 与原生窗口数 |
| 无 SP 启动失败 | [preflight 日志](data/no_sp/train.log.gz) 与 [命令](data/no_sp/manifest.json)，原生 MoE forward 抛出 SP 约束错误 |
| 基线原语识别 | [基线 NSYS 结果](data/initial_trace/overlap.json) 中的 `sites`、`kernel_names` 和 `trace_errors` |
| 全量正确性 | [逐方案汇总与原始记录](data/main/verify/)，每个 rank 的 `gradients`、`updated`、`master`、`observed`、`jobs` |
| 正式测量 | [逐启动配置、rank 数据及温度和时钟快照](data/main/perf/)，字段 `elapsed_ns`、`allocated`、`reserved`，step 从零计数。[追加轮范围](data/main/extension.json) |
| 独立 NSYS 诊断 | [逐路径关联及区间](data/main/trace/)，字段 `totals`、`paired`、`dispatch_host_gap`、`nccl_kernel_sums_ns`、`other_kernels` |
| 完整 Trace | [本地二进制及 SQLite 路径、大小和 SHA-256](data/trace_manifest.json)，原始文件位于本目录的 `runs/`，分支同步压缩的关键区间与日志 |
| 入口与分析 | [训练入口](entry.py)、[启动](run.py)、[套件](suite.py)、[全量对照](compare.py)、[原阶段版本校验](source_sha256.txt)（提交 45084b2e6）、[结束后 GPU 进程](gpu_processes_after.csv)、[NSYS 分析](analyze_trace.py)、[补测](extend.py)、[归档](archive.py) |

从本目录启动，输出均写入独立目录。无 SP 预检的退出码为 1，后续合法配置单独启动。

```bash
python run.py preflight baseline runs/repro_no_sp --no-sp --steps 1 || test "$?" -eq 1
python run.py trace baseline runs/repro_baseline_trace --warmup 1 --steps 2
python analyze_trace.py runs/repro_baseline_trace
python suite.py runs/repro_main --inventory runs/repro_baseline_trace/overlap.json
python extend.py runs/repro_main
python summarize.py runs/repro_main --trace-baseline runs/repro_baseline_trace --out repro_summary.json
```
