#!/usr/bin/env bash
set -euo pipefail
TRACE_ROOT=/mnt/si002365wekc/zwx/code/recom/qwen3_bench/results/p19_20261130/nsys
OUT=/mnt/si002365wekc/zwx/code/recom/qwen3_bench/results/p19_20261130/nsys_analysis
mkdir -p "$OUT"
for n in 1 3; do
  for mode in C2serial-stream C2; do
    for rep in 1 2 3; do
      tag="small_N${n}_${mode}_r${rep}"
      db="$TRACE_ROOT/$tag/trace.sqlite"
      test -s "$db"
      python research_archive/proactive_p19_moe_ep_20261130/analyze_nsys_trace.py "$db" > "$OUT/$tag.json"
    done
  done
done
python research_archive/proactive_p19_moe_ep_20261130/summarize_nsys_matrix.py "$OUT" > "$OUT/summary.json"
