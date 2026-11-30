#!/usr/bin/env bash
set -euo pipefail
ROOT=/mnt/si002365wekc/zwx/code/recom/qwen3_bench/results/p20_20261130/gate_a_dispatch
mkdir -p "$ROOT"
export P18_CONFIG=small P18_CONNECTIONS=2 P18_SNAPSHOT=0 P18_TRACE=1 P18_TRAIN_ITERS=${P20_TRAIN_ITERS:-30}
export P18_ENTRY=research_archive/proactive_p20_moe_ep_dispatch_20261130/p20_dispatch_entry.py
export P17_ENTRY="$P18_ENTRY" P17_SNAPSHOT=0 P17_QUIET=1
export P19_TRACE_TIMING=0 P19_RECORD_TOPOLOGY=1 P19_RECORD_GC=0
export NCCL_ALGO=Ring NVTE_ALLOW_NONDETERMINISTIC_ALGO=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export P18_MODE=C0 P18_N=0 P18_OUTPUT="$ROOT/ep8_dispatch_r1/out" P17_OUTPUT="$ROOT/ep8_dispatch_r1/out" P17_VERIFY_OUT="$ROOT/ep8_dispatch_r1/out" P18_TENSOR_OUT="$ROOT/ep8_dispatch_r1/out"
mkdir -p "$ROOT/ep8_dispatch_r1"
timeout --kill-after=20s 600s nsys profile --force-overwrite=true --sample=none --cpuctxsw=none \
  --trace=cuda,nvtx --cuda-event-trace=false --output="$ROOT/ep8_dispatch_r1/trace" \
  bash research_archive/proactive_p20_moe_ep_dispatch_20261130/p20_launch.sh \
  > "$ROOT/ep8_dispatch_r1/profile.log" 2>&1
nsys export --type sqlite --force-overwrite=true --output "$ROOT/ep8_dispatch_r1/trace.sqlite" "$ROOT/ep8_dispatch_r1/trace.nsys-rep" > "$ROOT/ep8_dispatch_r1/export.log" 2>&1
