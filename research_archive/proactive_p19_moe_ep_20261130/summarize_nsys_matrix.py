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
        "sd": statistics.stdev(values) if len(values) > 1 else 0,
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
    consumer_gap_idle = [r["consumer_gap_unoccupied_kernel_time_ms"] for r in rows if r.get("consumer_gap_unoccupied_kernel_time_ms") is not None]
    consumer_gap_busy = [r["consumer_gap_observed_kernel_union_ms"] for r in rows if r.get("consumer_gap_observed_kernel_union_ms") is not None]
    nccl_launch_delay = [d for r in rows for d in (
        r.get("nccl_kernel_start_delay_ms_min"), r.get("nccl_kernel_start_delay_ms_max")
    ) if d is not None]
    replay_launch_delay = [r["replay_gemm_start_delay_ms_min"] for r in rows
                           if r.get("replay_gemm_start_delay_ms_min") is not None]
    combine_cpu = [r["combine_cpu_range_ms"] for r in rows if r.get("combine_cpu_range_ms") is not None]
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
        "consumer_gap_unoccupied_kernel_time_ms": stats(consumer_gap_idle),
        "consumer_gap_observed_kernel_union_ms": stats(consumer_gap_busy),
        "nccl_launch_to_gpu_start_ms": stats(nccl_launch_delay),
        "replay_launch_to_gpu_start_ms": stats(replay_launch_delay),
        "combine_cpu_nvtx_range_ms": stats(combine_cpu),
        "wait_api_names_observed": dict(api_counts),
    })

paired = []
for n in (1, 3):
    run_level_deltas = defaultdict(list)
    run_pair_values = []
    for rep in (1, 2, 3):
        sobj = data.get((n, "C2serial-stream", rep))
        cobj = data.get((n, "C2", rep))
        if not sobj or not cobj:
            continue
        # Each independently captured trace is the statistical unit.  Ranks
        # and steps within a trace are repeated observations, not independent n.
        def trace_means(obj):
            rows = obj["instances"]
            def mean_of(field):
                values = [row[field] for row in rows if row.get(field) is not None]
                return statistics.mean(values) if values else None
            return {
                "nccl_residency_ms": mean_of("nccl_residency_ms_union"),
                "replay_gemm_ms": mean_of("replay_gemm_ms_union"),
                "consumer_gap_ms": mean_of("nccl_completion_to_first_consumer_kernel_ms"),
                "overlap_fraction": statistics.mean(bool(row["gpu_kernel_overlap"]) for row in rows) if rows else None,
            }
        smean, cmean = trace_means(sobj), trace_means(cobj)
        pair = {"replicate": rep}
        for metric in smean:
            if smean[metric] is not None and cmean[metric] is not None:
                delta = cmean[metric] - smean[metric]
                run_level_deltas[metric].append(delta)
                pair[metric + "_c2_minus_serial_stream"] = delta
        run_pair_values.append(pair)

    # Retain matched rank-step deltas as descriptive distributions only.
    deltas = {"nccl_residency_ms": [], "replay_gemm_ms": [], "overlap_ms": []}
    pairs = 0
    for rep in (1, 2, 3):
        sobj = data.get((n, "C2serial-stream", rep)); cobj = data.get((n, "C2", rep))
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
    paired.append({
        "n_replays": n,
        "independent_trace_pairs": len(run_level_deltas.get("nccl_residency_ms", [])),
        "run_pair_values": run_pair_values,
        "run_level_c2_minus_serial_stream": {name: stats(values) for name, values in run_level_deltas.items()},
        "matched_rank_step_pairs_descriptive_only": pairs,
        "rank_step_delta_distributions_descriptive_only": {name: stats(vals) for name, vals in deltas.items()},
    })

print(json.dumps({"trace_summaries": summaries, "paired_effects_independent_trace_unit": paired}, indent=2))
