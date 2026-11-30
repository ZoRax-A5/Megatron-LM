#!/usr/bin/env bash
set -euo pipefail

RESULTS=/mnt/si002365wekc/zwx/code/recom/qwen3_bench/results/p18_20261127/nsys
mkdir -p "$RESULTS"
export P18_CONFIG=${P18_CONFIG:-small}
export P18_CONNECTIONS=2 P18_SNAPSHOT=0 P18_TRACE=1 P18_TRAIN_ITERS=30
export P18_ENTRY=research_archive/proactive_p18_moe_ep_20261127/p18_entry.py
export P17_ENTRY="$P18_ENTRY" P17_SNAPSHOT=0 P17_QUIET=1
export NCCL_ALGO=Ring NVTE_ALLOW_NONDETERMINISTIC_ALGO=0 CUBLAS_WORKSPACE_CONFIG=:4096:8

# Three independent traces per key serial/concurrent mode; warmup is the first 20 steps.
for spec in C1serial:1:1 C2:1:1 C1serial:1:2 C2:1:2 C1serial:1:3 C2:1:3 C1serial:3:1 C2:3:1 C1serial:3:2 C2:3:2 C1serial:3:3 C2:3:3; do
  IFS=: read -r mode n rep <<< "$spec"
  tag="${P18_CONFIG}_N${n}_${mode}_r${rep}"
  out="$RESULTS/$tag"
  mkdir -p "$out"
  export P18_MODE="$mode" P18_N="$n" P18_OUTPUT="$out"
  export P17_OUTPUT="$out" P17_VERIFY_OUT="$out" P18_TENSOR_OUT="$out"
  set +e
  timeout --kill-after=20s 300s nsys profile --force-overwrite=true --sample=none --cpuctxsw=none \
    --trace=cuda,nvtx --cuda-event-trace=false \
    --output="$out/trace" \
    bash research_archive/proactive_p18_moe_ep_20261127/p18_launch.sh > "$out/profile.log" 2>&1
  rc=$?
  set -e
  printf '{"run":"%s","mode":"%s","n":%s,"replicate":%s,"profile_exit_code":%s}\n' \
    "$tag" "$mode" "$n" "$rep" "$rc" > "$out/profile_status.json"
  if [[ $rc -eq 0 && -s "$out/trace.nsys-rep" ]]; then
    nsys stats --report cuda_gpu_kern_sum,cuda_api_sum,nvtx_pushpop_sum \
      --format csv --output "$out/stats" "$out/trace.nsys-rep" > "$out/stats.log" 2>&1 || true
  else
    echo "incomplete NSYS trace, exit=$rc" >> "$out/profile.log"
  fi
done
