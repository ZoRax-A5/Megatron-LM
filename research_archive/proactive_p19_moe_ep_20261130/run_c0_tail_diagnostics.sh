#!/usr/bin/env bash
set -euo pipefail
ROOT=/mnt/si002365wekc/zwx/code/recom/qwen3_bench/results/p19_20261130/performance
export P18_CONFIG=small P18_MODE=C0 P18_N=1 P18_CONNECTIONS=2 P18_SNAPSHOT=0 P18_TRACE=0 P18_TRAIN_ITERS=50
export P18_ENTRY=research_archive/proactive_p19_moe_ep_20261130/p18_entry.py
export P17_ENTRY="$P18_ENTRY" P17_SNAPSHOT=0 P17_QUIET=1
export P19_RECORD_TOPOLOGY=1 P19_RECORD_GC=1
export NCCL_ALGO=Ring NVTE_ALLOW_NONDETERMINISTIC_ALGO=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
for rep in 1 2 3; do
  tag="small_N1_C0_tail_r${rep}"; out="$ROOT/$tag"; mkdir -p "$out"
  export P18_OUTPUT="$out/out" P17_OUTPUT="$out/out" P17_VERIFY_OUT="$out/out" P18_TENSOR_OUT="$out/out"
  nvidia-smi nvlink -gt d > "$out/nvlink_before.txt" 2>&1 || true
  python research_archive/proactive_p19_moe_ep_20261130/sample_host_gpu_telemetry.py "$out/telemetry.jsonl" 1 > "$out/telemetry.log" 2>&1 & telemetry_pid=$!
  set +e; bash research_archive/proactive_p19_moe_ep_20261130/p18_launch.sh > "$out/train.log" 2>&1; rc=$?; set -e
  kill -TERM "$telemetry_pid" 2>/dev/null || true; wait "$telemetry_pid" 2>/dev/null || true
  nvidia-smi nvlink -gt d > "$out/nvlink_after.txt" 2>&1 || true
  printf '{"run":"%s","config":"small","n":1,"mode":"C0","replicate":%s,"exit_code":%s}\n' "$tag" "$rep" "$rc" > "$out/status.json"
  [[ $rc -eq 0 ]] || exit "$rc"
done
