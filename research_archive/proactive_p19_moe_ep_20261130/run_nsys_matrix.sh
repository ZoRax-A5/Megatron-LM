#!/usr/bin/env bash
set -euo pipefail
ROOT=/mnt/si002365wekc/zwx/code/recom/qwen3_bench/results/p19_20261130/nsys
mkdir -p "$ROOT"
export P18_CONFIG=small P18_CONNECTIONS=2 P18_SNAPSHOT=0 P18_TRACE=1 P18_TRAIN_ITERS=30
export P18_ENTRY=research_archive/proactive_p19_moe_ep_20261130/p18_entry.py
export P17_ENTRY="$P18_ENTRY" P17_SNAPSHOT=0 P17_QUIET=1
export P19_TRACE_TIMING=1 P19_RECORD_TOPOLOGY=0 P19_RECORD_GC=0
export NCCL_ALGO=Ring NVTE_ALLOW_NONDETERMINISTIC_ALGO=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
for spec in C2serial-stream:1:1 C2:1:1 C2:1:2 C2serial-stream:1:2 C2serial-stream:1:3 C2:1:3 C2:3:1 C2serial-stream:3:1 C2serial-stream:3:2 C2:3:2 C2:3:3 C2serial-stream:3:3; do
  IFS=: read -r mode n rep <<< "$spec"
  tag="small_N${n}_${mode}_r${rep}"
  out="$ROOT/$tag"
  mkdir -p "$out"
  export P18_MODE="$mode" P18_N="$n" P18_OUTPUT="$out/out"
  export P17_OUTPUT="$out/out" P17_VERIFY_OUT="$out/out" P18_TENSOR_OUT="$out/out"
  set +e
  timeout --kill-after=20s 300s nsys profile --force-overwrite=true --sample=none --cpuctxsw=none \
    --trace=cuda,nvtx --cuda-event-trace=false --output="$out/trace" \
    bash research_archive/proactive_p19_moe_ep_20261130/p18_launch.sh > "$out/profile.log" 2>&1
  rc=$?
  set -e
  printf '{"mode":"%s","n":%s,"replicate":%s,"exit_code":%s}\n' "$mode" "$n" "$rep" "$rc" > "$out/status.json"
  if [[ $rc -eq 0 && -s "$out/trace.nsys-rep" ]]; then
    nsys stats --report cuda_gpu_kern_sum,cuda_api_sum,nvtx_pushpop_sum --format csv --output "$out/stats" "$out/trace.nsys-rep" > "$out/stats.log" 2>&1 || true
    nsys export --type sqlite --force-overwrite=true --output "$out/trace.sqlite" "$out/trace.nsys-rep" > "$out/export.log" 2>&1
  else
    echo "incomplete trace rc=$rc" >> "$out/profile.log"
    exit "$rc"
  fi
done
