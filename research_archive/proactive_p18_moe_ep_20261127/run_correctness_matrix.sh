#!/usr/bin/env bash
set -euo pipefail
R=/mnt/si002365wekc/zwx/code/recom/qwen3_bench/results/p18_20261127/correctness
BASE=/mnt/si002365wekc/zwx/code/recom/qwen3_bench/results/p17_gate_b_20261126/C0_conn2/step0
mkdir -p "$R"
export P18_CONFIG=small P18_CONNECTIONS=2 P18_SNAPSHOT=1 P18_TRACE=0 P18_TRAIN_ITERS=3
export P18_ENTRY=research_archive/proactive_p18_moe_ep_20261127/p18_entry.py
export P17_ENTRY="$P18_ENTRY" P17_SNAPSHOT=0 P17_QUIET=1
export NCCL_ALGO=Ring NVTE_ALLOW_NONDETERMINISTIC_ALGO=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
for spec in C1serial:1 C2:1 C2noop:1 C2serial-stream:1 C1serial:2 C2:2 C2serial-stream:2 C1serial:3 C2:3 C2serial-stream:3; do
  mode=${spec%%:*}
  n=${spec##*:}
  tag="${mode}_N${n}"
  export P18_MODE="$mode" P18_N="$n"
  export P18_OUTPUT="$R/$tag" P17_OUTPUT="$R/$tag" P17_VERIFY_OUT="$R/$tag"
  export P18_TENSOR_OUT="$R/$tag"
  bash research_archive/proactive_p18_moe_ep_20261127/p18_launch.sh > "$R/$tag.log" 2>&1
  python research_archive/proactive_p17_moe_ep_20261124/gate_a_20261126/compare.py "$BASE" "$R/$tag/step0" > "$R/${tag}_compare.json"
done
