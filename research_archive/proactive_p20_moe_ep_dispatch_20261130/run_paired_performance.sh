#!/usr/bin/env bash
set -euo pipefail
ROOT=/mnt/si002365wekc/zwx/code/recom/qwen3_bench/results/p20_20261130/performance
mkdir -p "$ROOT"
export P18_CONFIG=small P18_CONNECTIONS=2 P18_SNAPSHOT=0 P18_TRACE=0 P18_TRAIN_ITERS=50
export P18_ENTRY=research_archive/proactive_p20_moe_ep_dispatch_20261130/p20_dispatch_entry.py
export P17_ENTRY="$P18_ENTRY" P17_SNAPSHOT=0 P17_QUIET=1
export P20_PROFILE_PREFETCH=0 P19_TRACE_TIMING=0 P19_RECORD_TOPOLOGY=0 P19_RECORD_GC=0
export NCCL_ALGO=Ring NVTE_ALLOW_NONDETERMINISTIC_ALGO=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
# Five independent paired runs, interleaved to reduce monotonic device-state drift.
for spec in Cserial-dispatch:1 Cdispatch:1 Cdispatch:2 Cserial-dispatch:2 Cserial-dispatch:3 Cdispatch:3 Cdispatch:4 Cserial-dispatch:4 Cserial-dispatch:5 Cdispatch:5; do
  IFS=: read -r mode rep <<< "$spec"
  tag="small_N1_${mode}_r${rep}"
  out="$ROOT/$tag"
  mkdir -p "$out"
  export P18_MODE="$mode" P20_MODE="$mode" P18_N=1 P20_REPLAY_LAYER=1
  export P18_OUTPUT="$out" P17_OUTPUT="$out" P17_VERIFY_OUT="$out" P18_TENSOR_OUT="$out"
  set +e
  bash research_archive/proactive_p20_moe_ep_dispatch_20261130/p20_launch.sh > "$out/train.log" 2>&1
  rc=$?
  set -e
  printf '{"mode":"%s","config":"small","n":1,"replicate":%s,"exit_code":%s}\n' "$mode" "$rep" "$rc" > "$out/status.json"
  if [[ $rc -ne 0 ]]; then exit "$rc"; fi
 done
python research_archive/proactive_p20_moe_ep_dispatch_20261130/summarize_p20_performance.py "$ROOT" > research_archive/proactive_p20_moe_ep_dispatch_20261130/data/performance_paired_summary.json
