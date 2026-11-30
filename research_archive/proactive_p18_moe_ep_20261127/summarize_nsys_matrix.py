#!/usr/bin/env python3
"""Summarize P18 rank-step CUDA trace attribution and matched serial/concurrent deltas."""
import glob
import json
import os
import re
import statistics
import sys
from collections import Counter, defaultdict

root = sys.argv[1]
data = {}
for path in glob.glob(os.path.join(root, "small_N*_*.json")):
    match = re.fullmatch(r"small_N(\d+)_(.+)_r(\d+)\.json", os.path.basename(path))
    if not match:
        continue
    n, mode, rep = int(match.group(1)), match.group(2), int(match.group(3))
    obj = json.load(open(path))
    data[(n, mode, rep)] = obj

def stats(values):
    values = sorted(values)
    if not values:
        return {"count": 0}
    return {
        "count": len(values),
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "p95": values[min(len(values)-1, int(0.95 * len(values)))],
        "max": max(values),
    }

summaries = []
for (n, mode, rep), obj in sorted(data.items()):
    rows = obj["instances"]
    nccl = [r["nccl_residency_ms_union"] for r in rows]
    gemm = [r["replay_gemm_ms_union"] for r in rows]
    overlap = [r["gpu_kernel_overlap_ms_union"] for r in rows]
    consumer = [r["nccl_completion_to_first_consumer_kernel_ms"] for r in rows if r["nccl_completion_to_first_consumer_kernel_ms"] is not None]
    step_start_skew = []
    step_end_skew = []
    for step in sorted({r["step"] for r in rows}):
        step_rows = [r for r in rows if r["step"] == step and r["nccl_kernels"]]
        starts = [min(k["start"] for k in r["nccl_kernels"]) for r in step_rows]
        ends = [max(k["end"] for k in r["nccl_kernels"]) for r in step_rows]
        if len(starts) == 8:
            step_start_skew.append((max(starts) - min(starts)) / 1e6)
            step_end_skew.append((max(ends) - min(ends)) / 1e6)
    api_counts = Counter(api for r in rows for api in r["cuda_wait_api_names"])
    summaries.append({
        "n_replays": n,
        "mode": mode,
        "replicate": rep,
        "rank_step_samples": len(rows),
        "samples_with_kernel_overlap": sum(r["gpu_kernel_overlap"] for r in rows),
        "nccl_kernel_residency_ms": stats(nccl),
        "replay_gemm_kernel_ms": stats(gemm),
        "overlap_ms": stats(overlap),
        "rank_start_skew_ms": stats(step_start_skew),
        "rank_completion_skew_ms": stats(step_end_skew),
        "nccl_completion_to_consumer_ms": stats(consumer),
        "consumer_gap_samples": len(consumer),
        "wait_api_names_observed": dict(api_counts),
    })

paired = []
for n in (1, 3):
    serial = []
    concurrent = []
    for rep in (1, 2, 3):
        for mode, target in (("C1serial", serial), ("C2", concurrent)):
            obj = data.get((n, mode, rep))
            if not obj:
                continue
            target.extend(obj["instances"])
    # Pair by rank-step within each independent trace repetition.
    deltas = {"nccl_residency_ms": [], "replay_gemm_ms": [], "overlap_ms": []}
    pairs = 0
    for rep in (1, 2, 3):
        sobj = data.get((n, "C1serial", rep)); cobj = data.get((n, "C2", rep))
        if not sobj or not cobj:
            continue
        smap = {(x["rank"], x["step"]): x for x in sobj["instances"]}
        cmap = {(x["rank"], x["step"]): x for x in cobj["instances"]}
        for key in sorted(smap.keys() & cmap.keys()):
            s, c = smap[key], cmap[key]
            deltas["nccl_residency_ms"].append(c["nccl_residency_ms_union"] - s["nccl_residency_ms_union"])
            deltas["replay_gemm_ms"].append(c["replay_gemm_ms_union"] - s["replay_gemm_ms_union"])
            deltas["overlap_ms"].append(c["gpu_kernel_overlap_ms_union"])
            pairs += 1
    paired.append({"n_replays": n, "matched_rank_step_pairs": pairs, **{name: stats(vals) for name, vals in deltas.items()}})

print(json.dumps({"trace_summaries": summaries, "matched_c2_minus_c1serial": paired}, indent=2))
