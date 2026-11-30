#!/usr/bin/env bash
set -euo pipefail
R=/mnt/si002365wekc/zwx/code/recom/qwen3_bench/results/p18_20261127
mkdir -p "$R"
export P18_CONFIG=small P18_N=1 P18_CONNECTIONS=2 P18_SNAPSHOT=0 P18_TRACE=0
export P18_ENTRY=research_archive/proactive_p18_moe_ep_20261127/p18_entry.py
export P17_ENTRY="$P18_ENTRY" P17_SNAPSHOT=0 P17_QUIET=1
export NCCL_ALGO=Ring NVTE_ALLOW_NONDETERMINISTIC_ALGO=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
for spec in C1serial:A1 C2:A2 C2:A3 C1serial:A4 C1serial:A5 C2:A6; do
  mode=${spec%%:*}
  run=${spec#*:}
  export P18_MODE="$mode" P18_OUTPUT="$R/${run}_${mode}_N1" P17_OUTPUT="$R/${run}_${mode}_N1" P17_VERIFY_OUT="$R/${run}_${mode}_N1"
  nvidia-smi --query-gpu=timestamp,index,clocks.current.graphics,clocks.current.memory,power.draw,temperature.gpu,utilization.gpu --format=csv,noheader > "$P18_OUTPUT.pre.csv"
  python research_archive/proactive_p18_moe_ep_20261127/sample_host_gpu_telemetry.py "$P18_OUTPUT.telemetry.jsonl" 1.0 &
  sampler=$!
  sleep 2
  bash research_archive/proactive_p18_moe_ep_20261127/p18_launch.sh > "$P18_OUTPUT.log" 2>&1
  kill -INT "$sampler" 2>/dev/null || true
  wait "$sampler" || true
  nvidia-smi --query-gpu=timestamp,index,clocks.current.graphics,clocks.current.memory,power.draw,temperature.gpu,utilization.gpu --format=csv,noheader > "$P18_OUTPUT.post.csv"
done
