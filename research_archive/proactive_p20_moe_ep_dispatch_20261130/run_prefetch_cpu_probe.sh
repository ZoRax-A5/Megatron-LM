#!/usr/bin/env bash
set -euo pipefail
ROOT=/mnt/si002365wekc/zwx/code/recom/qwen3_bench/results/p20_20261130/prefetch_cpu_probe
mkdir -p "$ROOT"
export P18_CONFIG=small P18_CONNECTIONS=2 P18_SNAPSHOT=0 P18_TRACE=0 P18_TRAIN_ITERS=${P20_TRAIN_ITERS:-10}
export P18_ENTRY=research_archive/proactive_p20_moe_ep_dispatch_20261130/p20_dispatch_entry.py
export P17_ENTRY="$P18_ENTRY" P17_SNAPSHOT=0 P17_QUIET=1
export P18_MODE=Cserial-dispatch P20_MODE=Cserial-dispatch P18_N=1 P20_REPLAY_LAYER=1
export P20_PROFILE_PREFETCH=0 P19_TRACE_TIMING=0 P19_RECORD_TOPOLOGY=0 P19_RECORD_GC=0
export NCCL_ALGO=Ring NVTE_ALLOW_NONDETERMINISTIC_ALGO=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export P18_OUTPUT="$ROOT/out" P17_OUTPUT="$ROOT/out" P17_VERIFY_OUT="$ROOT/out" P18_TENSOR_OUT="$ROOT/out"
bash research_archive/proactive_p20_moe_ep_dispatch_20261130/p20_launch.sh > "$ROOT/train.log" 2>&1
