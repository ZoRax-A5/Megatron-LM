#!/usr/bin/env bash
set -euo pipefail
ROOT=/mnt/si002365wekc/zwx/code/recom/qwen3_bench/results/p20_20261130/correctness
mkdir -p "$ROOT"
export P18_CONFIG=small P18_CONNECTIONS=2 P18_SNAPSHOT=1 P18_TRACE=0 P18_TRAIN_ITERS=3
export P18_ENTRY=research_archive/proactive_p20_moe_ep_dispatch_20261130/p20_dispatch_entry.py
export P17_ENTRY="$P18_ENTRY" P17_SNAPSHOT=0 P17_QUIET=1
export NCCL_ALGO=Ring NVTE_ALLOW_NONDETERMINISTIC_ALGO=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
variant=${P20_VARIANT:-Cdispatch}
for mode in C0 "$variant"; do
  tag="layer1_${mode}"
  export P18_MODE="$mode" P20_MODE="$mode" P18_N=1 P20_REPLAY_LAYER=1
  export P18_OUTPUT="$ROOT/$tag/out" P17_OUTPUT="$ROOT/$tag/out"
  export P17_VERIFY_OUT="$ROOT/$tag/out" P18_TENSOR_OUT="$ROOT/$tag"
  mkdir -p "$ROOT/$tag"
  bash research_archive/proactive_p20_moe_ep_dispatch_20261130/p20_launch.sh > "$ROOT/$tag/train.log" 2>&1
 done
python research_archive/proactive_p17_moe_ep_20261124/gate_a_20261126/compare.py \
 "$ROOT/layer1_C0/step0" "$ROOT/layer1_${variant}/step0" > "research_archive/proactive_p20_moe_ep_dispatch_20261130/data/correctness_layer1_${variant}.json"
