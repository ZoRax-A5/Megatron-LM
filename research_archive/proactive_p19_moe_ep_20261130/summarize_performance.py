#!/usr/bin/env python3
"""Summarize P18 unprofiled runs without summing overlapping rank intervals."""
import glob
import json
import os
import re
import statistics
import sys

root = sys.argv[1]
rows = []
for directory in sorted(glob.glob(os.path.join(root, "*_N*"))):
    if not os.path.isdir(directory):
        continue
    name = os.path.basename(directory)
    match = re.fullmatch(r"(.+)_N(\d+)_(.+)_r(\d+)", name)
    if not match:
        continue
    config, n, mode, rep = match.group(1), int(match.group(2)), match.group(3), int(match.group(4))
    timings = {}
    for path in glob.glob(directory + ".timings.rank*.jsonl"):
        with open(path) as handle:
            for line in handle:
                row = json.loads(line)
                timings.setdefault(int(row["rank"]), {})[int(row["iteration"])] = float(row["interval_seconds"])
    ranks = sorted(timings)
    if len(ranks) != 8:
        rows.append({"run": name, "status": "incomplete_rank_timing", "ranks": ranks})
        continue
    steady = {rank: {i: t for i, t in timings[rank].items() if 21 <= i <= 50} for rank in ranks}
    step_max = {
        i: max(steady[r][i] for r in ranks)
        for i in range(21, 51)
        if all(i in steady[r] for r in ranks)
    }
    per_rank = {
        str(rank): {
            "median_ms": statistics.median(steady[rank].values()) * 1000,
            "mean_ms": statistics.mean(steady[rank].values()) * 1000,
            "max_ms": max(steady[rank].values()) * 1000,
        }
        for rank in ranks
    }
    tail_steps = []
    for iteration, seconds in sorted(step_max.items(), key=lambda item: item[1], reverse=True)[:5]:
        laggards = [r for r in ranks if steady[r][iteration] == seconds]
        tail_steps.append({"iteration": iteration, "max_rank": laggards, "max_rank_ms": seconds * 1000})
    log_path = os.path.join(directory, "train.log")
    log = open(log_path, errors="replace").read() if os.path.exists(log_path) else ""
    losses = re.findall(r"lm loss:\s*([0-9.E+-]+).*?grad norm:\s*([0-9.E+-]+)", log)
    peak_allocated = []
    peak_reserved = []
    for path in glob.glob(directory + ".rank*.jsonl"):
        with open(path) as handle:
            for line in handle:
                row = json.loads(line)
                if "peak_allocated" in row:
                    peak_allocated.append(int(row["peak_allocated"]))
                    peak_reserved.append(int(row["peak_reserved"]))
    telemetry_path = os.path.join(directory, "host_gpu_telemetry.jsonl")
    telemetry = [json.loads(line) for line in open(telemetry_path)] if os.path.exists(telemetry_path) else []
    gpu_rows = [gpu for sample in telemetry for gpu in sample["gpus"]]
    rows.append({
        "run": name,
        "config": config,
        "mode": mode,
        "n_replays": n,
        "replicate": rep,
        "steady_steps": len(step_max),
        "critical_step_max_rank_ms": {
            "mean": statistics.mean(step_max.values()) * 1000 if step_max else None,
            "stdev": statistics.stdev(step_max.values()) * 1000 if len(step_max) > 1 else 0,
            "median": statistics.median(step_max.values()) * 1000 if step_max else None,
            "max": max(step_max.values()) * 1000 if step_max else None,
        },
        "rank_step_ms": per_rank,
        "longest_steady_steps": tail_steps,
        "tokens_per_second_from_max_rank_mean": 65536 / statistics.mean(step_max.values()) if step_max else None,
        "peak_allocated_max_gib": max(peak_allocated) / 2**30 if peak_allocated else None,
        "peak_reserved_max_gib": max(peak_reserved) / 2**30 if peak_reserved else None,
        "host_telemetry": {
            "samples": len(telemetry),
            "cpu_busy_pct_mean": statistics.mean(x["cpu_busy_pct"] for x in telemetry if x["cpu_busy_pct"] is not None) if telemetry else None,
            "loadavg_1m_mean": statistics.mean(x["loadavg"][0] for x in telemetry) if telemetry else None,
            "gpu_clock_mhz_mean": statistics.mean(x["graphics_clock_mhz"] for x in gpu_rows) if gpu_rows else None,
            "gpu_power_w_mean_per_device": statistics.mean(x["power_w"] for x in gpu_rows) if gpu_rows else None,
            "gpu_util_pct_mean": statistics.mean(x["gpu_util_pct"] for x in gpu_rows) if gpu_rows else None,
        },
        "last_logged_loss_grad_norm": [float(x) for x in losses[-1]] if losses else None,
    })

groups = {}
for row in rows:
    if row.get("status"):
        continue
    groups.setdefault((row["config"], row["mode"], row["n_replays"]), []).append(row)
summary = {"runs": rows, "groups": []}
for (config, mode, n), group in sorted(groups.items()):
    times = [x["critical_step_max_rank_ms"]["mean"] for x in group]
    throughputs = [x["tokens_per_second_from_max_rank_mean"] for x in group]
    summary["groups"].append({
        "mode": mode,
        "config": config,
        "n_replays": n,
        "runs": len(group),
        "critical_step_max_rank_ms_mean": statistics.mean(times),
        "critical_step_max_rank_ms_stdev_across_runs": statistics.stdev(times) if len(times) > 1 else 0,
        "tokens_per_second_mean": statistics.mean(throughputs),
        "peak_allocated_max_gib": max((x["peak_allocated_max_gib"] or 0) for x in group),
        "peak_reserved_max_gib": max((x["peak_reserved_max_gib"] or 0) for x in group),
    })
print(json.dumps(summary, indent=2))
