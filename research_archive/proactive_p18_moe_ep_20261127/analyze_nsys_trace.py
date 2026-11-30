#!/usr/bin/env python3
"""Attribute P18 NVTX CUDA launches and same-device overlap from an NSYS SQLite export."""
import collections
import bisect
import json
import os
import re
import sqlite3
import statistics
import sys

path = sys.argv[1]
conn = sqlite3.connect("file:" + os.path.abspath(path) + "?mode=ro", uri=True)
conn.execute("PRAGMA cache_size=-20000")

pattern = re.compile(r"P18_(TARGET_COMBINE|REPLAY|COMBINE_CONSUMER|FC1_prefetch)_rank(\d+)_step(\d+)(?:_layer(\d+))?")
events = []
for start, end, label, tid in conn.execute("SELECT start, end, text, globalTid FROM NVTX_EVENTS WHERE text LIKE 'P18_%'"):
    if end is None:
        continue
    match = pattern.match(label or "")
    if not match:
        continue
    kind, rank, step, layer = match.groups()
    rank, step = int(rank), int(step)
    # train-iters=30, first 20 are warmup; P18 step ids are zero based.
    if not (20 <= step <= 29):
        continue
    events.append({
        "kind": kind, "rank": rank, "step": step, "layer": int(layer) if layer else None,
        "label": label, "start": start, "end": end, "tid": tid, "process": tid >> 32,
    })
if not events:
    raise RuntimeError("No steady P18 NVTX ranges found in this trace")

tids = sorted({event["tid"] for event in events})
min_time = min(event["start"] for event in events) - 5_000_000
max_time = max(event["end"] for event in events) + 5_000_000
placeholders = ",".join("?" for _ in tids)
api_rows = []
query = f"""SELECT r.start, r.end, r.globalTid, r.correlationId, r.nameId, s.value
            FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id=r.nameId
            WHERE r.globalTid IN ({placeholders}) AND r.start BETWEEN ? AND ?
              AND (s.value LIKE '%LaunchKernel%' OR s.value LIKE 'cudaEvent%'
                   OR s.value LIKE 'cudaStreamWaitEvent%' OR s.value LIKE '%Synchronize%')"""
for start, end, tid, corr, name_id, name in conn.execute(query, (*tids, min_time, max_time)):
    api_rows.append({"start": start, "end": end, "tid": tid, "corr": corr, "name": name})
apis_by_tid = collections.defaultdict(list)
for row in api_rows:
    apis_by_tid[row["tid"]].append(row)
for rows in apis_by_tid.values():
    rows.sort(key=lambda row: row["start"])
api_starts_by_tid = {tid: [row["start"] for row in rows] for tid, rows in apis_by_tid.items()}

launch_rows = [row for row in api_rows if "LaunchKernel" in row["name"] or row["name"].startswith("cuLaunchKernel")]
correlations = sorted({row["corr"] for row in launch_rows if row["corr"] is not None})
kernels = collections.defaultdict(list)
conn.execute("CREATE TEMP TABLE wanted_corr (correlationId INTEGER PRIMARY KEY)")
conn.executemany("INSERT OR IGNORE INTO wanted_corr VALUES (?)", ((corr,) for corr in correlations))
kquery = """SELECT k.start, k.end, k.deviceId, k.streamId, k.correlationId,
                   k.globalPid, k.shortName, s.value
            FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN wanted_corr w ON w.correlationId=k.correlationId
            JOIN StringIds s ON s.id=k.shortName"""
for start, end, device, stream, corr, global_pid, short_id, name in conn.execute(kquery):
    kernels[(global_pid >> 32, corr)].append({
        "start": start, "end": end, "device": device, "stream": stream, "name": name,
    })

for event in events:
    thread_apis = apis_by_tid.get(event["tid"], [])
    times = api_starts_by_tid.get(event["tid"], [])
    lo = bisect.bisect_left(times, event["start"])
    hi = bisect.bisect_right(times, event["end"])
    apis = [row for row in thread_apis[lo:hi] if row["end"] <= event["end"]]
    event["apis"] = [row for row in apis if "LaunchKernel" not in row["name"] and not row["name"].startswith("cuLaunchKernel")]
    event["kernels"] = []
    for api in apis:
        if "LaunchKernel" not in api["name"] and not api["name"].startswith("cuLaunchKernel"):
            continue
        for kernel in kernels.get((event["process"], api["corr"]), ()):
            # Correlation IDs are process-local in the exported trace.  Reused IDs
            # can otherwise attach an earlier kernel from a different CUDA device.
            # GPU work cannot begin before its host launch API.
            if kernel["start"] < api["start"]:
                continue
            event["kernels"].append({
                **kernel, "api_start": api["start"], "api_name": api["name"],
                "launch_to_gpu_start_ms": (kernel["start"] - api["start"]) / 1e6,
            })

def interval_union_ms(intervals):
    if not intervals:
        return 0.0
    intervals = sorted(intervals)
    start, end = intervals[0]
    total = 0
    for next_start, next_end in intervals[1:]:
        if next_start <= end:
            end = max(end, next_end)
        else:
            total += end - start
            start, end = next_start, next_end
    return (total + end - start) / 1e6

instance_keys = sorted({(event["rank"], event["step"]) for event in events if event["kind"] == "TARGET_COMBINE"})
instances = []
for rank, step in instance_keys:
    combine_events = [e for e in events if e["kind"] == "TARGET_COMBINE" and e["rank"] == rank and e["step"] == step]
    replay_events = [e for e in events if e["kind"] == "FC1_prefetch" and e["rank"] == rank and e["step"] == step]
    consumer_events = [e for e in events if e["kind"] == "COMBINE_CONSUMER" and e["rank"] == rank and e["step"] == step]
    nccl = [k for e in combine_events for k in e["kernels"] if "nccl" in k["name"].lower()]
    gemms = [k for e in replay_events for k in e["kernels"] if "gemm" in k["name"].lower()]
    consumer_kernels = [k for e in consumer_events for k in e["kernels"]]
    # In one process the export may include multiple visible devices. The target
    # collective identifies the rank-local GPU; discard correlation collisions
    # from other devices before calculating overlap or downstream timing.
    rank_devices = {k["device"] for k in nccl}
    if len(rank_devices) == 1:
        rank_device = next(iter(rank_devices))
        gemms = [k for k in gemms if k["device"] == rank_device]
        consumer_kernels = [k for k in consumer_kernels if k["device"] == rank_device]
    nccl_intervals = [(k["start"], k["end"]) for k in nccl]
    gemm_intervals = [(k["start"], k["end"]) for k in gemms]
    overlap = []
    for ns, ne in nccl_intervals:
        for gs, ge in gemm_intervals:
            lo, hi = max(ns, gs), min(ne, ge)
            if hi > lo:
                overlap.append((lo, hi))
    nccl_end = max((k["end"] for k in nccl), default=None)
    first_consumer = min((k["start"] for k in consumer_kernels), default=None)
    nccl_launch_delays = [k["launch_to_gpu_start_ms"] for k in nccl]
    gemm_launch_delays = [k["launch_to_gpu_start_ms"] for k in gemms]
    wait_names = sorted({api["name"] for e in combine_events + replay_events for api in e["apis"]
                         if "WaitEvent" in api["name"] or "Synchronize" in api["name"] or "EventRecord" in api["name"]})
    instances.append({
        "rank": rank,
        "step": step,
        "mode": combine_events[0]["label"].rsplit("_", 1)[-1] if combine_events else None,
        "combine_cpu_range_ms": (combine_events[0]["end"] - combine_events[0]["start"]) / 1e6 if combine_events else None,
        "nccl_kernel_count": len(nccl),
        "nccl_residency_ms_union": interval_union_ms(nccl_intervals),
        "nccl_kernels": nccl,
        "replay_layers": sorted({e["layer"] for e in replay_events if e["layer"] is not None}),
        "replay_gemm_kernel_count": len(gemms),
        "replay_gemm_ms_union": interval_union_ms(gemm_intervals),
        "replay_gemm_kernels": gemms,
        "gpu_kernel_overlap_ms_union": interval_union_ms(overlap),
        "gpu_kernel_overlap": bool(overlap),
        "cuda_wait_api_names": wait_names,
        "nccl_kernel_start_delay_ms_min": min(nccl_launch_delays) if nccl_launch_delays else None,
        "nccl_kernel_start_delay_ms_max": max(nccl_launch_delays) if nccl_launch_delays else None,
        "replay_gemm_start_delay_ms_min": min(gemm_launch_delays) if gemm_launch_delays else None,
        "nccl_completion_to_first_consumer_kernel_ms": (first_consumer - nccl_end) / 1e6 if first_consumer is not None and nccl_end is not None else None,
        "consumer_kernel_count": len(consumer_kernels),
    })

summary = collections.Counter()
for item in instances:
    summary["rank_step_samples"] += 1
    summary["samples_with_nccl_kernel"] += bool(item["nccl_kernel_count"])
    summary["samples_with_replay_gemm"] += bool(item["replay_gemm_kernel_count"])
    summary["samples_with_overlap"] += item["gpu_kernel_overlap"]
    summary["nccl_kernel_count"] += item["nccl_kernel_count"]
    summary["replay_gemm_kernel_count"] += item["replay_gemm_kernel_count"]

out = {
    "source": path,
    "sample_scope": "P18 steps 20-29 (logged iterations 21-30), all captured EP ranks",
    "summary": dict(summary),
    "instances": instances,
}
print(json.dumps(out, indent=2))
