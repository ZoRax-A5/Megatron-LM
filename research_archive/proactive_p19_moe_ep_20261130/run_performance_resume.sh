#!/usr/bin/env bash
set -euo pipefail
ROOT=/mnt/si002365wekc/zwx/code/recom/qwen3_bench/results/p19_20261130/performance
export P18_CONFIG=small P18_CONNECTIONS=2 P18_SNAPSHOT=0 P18_TRACE=0 P18_TRAIN_ITERS=50
export P18_ENTRY=research_archive/proactive_p19_moe_ep_20261130/p18_entry.py
export P17_ENTRY="$P18_ENTRY" P17_SNAPSHOT=0 P17_QUIET=1
export NCCL_ALGO=Ring NVTE_ALLOW_NONDETERMINISTIC_ALGO=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export P19_RECORD_TOPOLOGY=1 P19_RECORD_GC=1
run_one() {
  local n="$1" mode="$2" rep="$3" tag="$4"
  local out="$ROOT/$tag"
  mkdir -p "$out"
  export P18_MODE="$mode" P18_N="$n" P18_OUTPUT="$out/out"
  export P17_OUTPUT="$out/out" P17_VERIFY_OUT="$out/out" P18_TENSOR_OUT="$out/out"
  date -u +%Y-%m-%dT%H:%M:%SZ > "$out/start_utc.txt"
  nvidia-smi nvlink -gt d > "$out/nvlink_before.txt" 2>&1 || true
  python research_archive/proactive_p19_moe_ep_20261130/sample_host_gpu_telemetry.py "$out/telemetry.jsonl" 1 > "$out/telemetry.log" 2>&1 & telemetry_pid=$!
  set +e
  bash research_archive/proactive_p19_moe_ep_20261130/p18_launch.sh > "$out/train.log" 2>&1
  rc=$?
  set -e
  kill -TERM "$telemetry_pid" 2>/dev/null || true
  wait "$telemetry_pid" 2>/dev/null || true
  nvidia-smi nvlink -gt d > "$out/nvlink_after.txt" 2>&1 || true
  date -u +%Y-%m-%dT%H:%M:%SZ > "$out/end_utc.txt"
  printf '{"run":"%s","config":"small","n":%s,"mode":"%s","replicate":%s,"exit_code":%s}\n' "$tag" "$n" "$mode" "$rep" "$rc" > "$out/status.json"
  [[ $rc -eq 0 ]] || { echo "run failed: $tag rc=$rc" >&2; exit "$rc"; }
}
# Preserve the failed start record and collect a clean matched retry for N=3 C2, replicate 3.
run_one 3 C2 3 small_N3_C2_r3_retry1
for rep in 4 5; do
  for n in 1 3; do
    if (( (rep + n) % 2 == 0 )); then modes=(C2serial-stream C2); else modes=(C2 C2serial-stream); fi
    for mode in "${modes[@]}"; do run_one "$n" "$mode" "$rep" "small_N${n}_${mode}_r${rep}"; done
  done
done
