#!/usr/bin/env bash
set -euo pipefail

RESULTS=/mnt/si002365wekc/zwx/code/recom/qwen3_bench/results/p18_20261127/performance
mkdir -p "$RESULTS"
export P18_CONFIG=large P18_CONNECTIONS=2 P18_SNAPSHOT=0 P18_TRACE=0 P18_TRAIN_ITERS=50
export P18_ENTRY=research_archive/proactive_p18_moe_ep_20261127/p18_entry.py
export P17_ENTRY="$P18_ENTRY" P17_SNAPSHOT=0 P17_QUIET=1
export NCCL_ALGO=Ring NVTE_ALLOW_NONDETERMINISTIC_ALGO=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
for rep in 1 2 3; do
  case "$rep" in
    1) specs=(C1serial:1 C2:1 C1serial:3 C2:3) ;;
    2) specs=(C2:3 C1serial:3 C2:1 C1serial:1) ;;
    3) specs=(C1serial:3 C2:3 C1serial:1 C2:1) ;;
  esac
  for spec in "${specs[@]}"; do
    mode=${spec%%:*}; n=${spec##*:}; tag="large_N${n}_${mode}_r${rep}"; out="$RESULTS/$tag"
    mkdir -p "$out"
    export P18_MODE="$mode" P18_N="$n" P18_OUTPUT="$out" P17_OUTPUT="$out" P17_VERIFY_OUT="$out" P18_TENSOR_OUT="$out"
    python research_archive/proactive_p18_moe_ep_20261127/sample_host_gpu_telemetry.py \
      "$out/host_gpu_telemetry.jsonl" 1 > "$out/telemetry.log" 2>&1 &
    telemetry_pid=$!
    start=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    printf '{"run":"%s","mode":"%s","n":%s,"replicate":%s,"config":"large","start_utc":"%s"}\n' \
      "$tag" "$mode" "$n" "$rep" "$start" > "$out/run.json"
    set +e
    bash research_archive/proactive_p18_moe_ep_20261127/p18_launch.sh > "$out/train.log" 2>&1
    rc=$?
    set -e
    kill "$telemetry_pid" 2>/dev/null || true
    wait "$telemetry_pid" 2>/dev/null || true
    end=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    python - "$out/run.json" "$rc" "$end" <<'PY'
import json, sys
p, rc, end = sys.argv[1:]
d=json.load(open(p)); d.update(exit_code=int(rc), end_utc=end)
json.dump(d, open(p,'w'), indent=2); open(p,'a').write('\n')
PY
    if [[ $rc -ne 0 ]]; then echo "failed: $tag exit=$rc" >&2; exit "$rc"; fi
  done
done
