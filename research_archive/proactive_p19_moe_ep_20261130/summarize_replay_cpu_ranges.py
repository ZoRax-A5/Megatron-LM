#!/usr/bin/env python3
"""Summarize host NVTX wall ranges around each proactive FC1 prefetch."""
import glob
import json
import os
import re
import sqlite3
import statistics
import sys
from collections import defaultdict

root = sys.argv[1]
pattern = re.compile(r"small_N(\d+)_(.+)_r(\d+)$")
rows = []
for db in sorted(glob.glob(os.path.join(root, "small_N*_*/trace.sqlite"))):
    match = pattern.fullmatch(os.path.basename(os.path.dirname(db)))
    if not match:
        continue
    n, mode, rep = int(match.group(1)), match.group(2), int(match.group(3))
    conn = sqlite3.connect("file:" + os.path.abspath(db) + "?mode=ro", uri=True)
    by_layer = defaultdict(list)
    for start, end, label in conn.execute(
        "SELECT start,end,text FROM NVTX_EVENTS "
        "WHERE text LIKE 'P18_REPLAY_rank%_step%_layer%_mb0_%'"
    ):
        if end is None:
            continue
        m = re.match(r"P18_REPLAY_rank(\d+)_step(\d+)_layer(\d+)_mb0_", label or "")
        if not m or not 20 <= int(m.group(2)) <= 29:
            continue
        by_layer[int(m.group(3))].append((int(m.group(1)), int(m.group(2)), (end-start)/1e6))
    conn.close()
    layer_stats = {}
    for layer, values in sorted(by_layer.items()):
        durations = [x[2] for x in values]
        layer_stats[str(layer)] = {
            "rank_step_samples": len(durations),
            "mean_ms": statistics.mean(durations),
            "median_ms": statistics.median(durations),
            "p95_ms": sorted(durations)[min(len(durations)-1, int(.95*len(durations)))],
        }
    rows.append({"n":n,"mode":mode,"replicate":rep,"layer_cpu_range_ms":layer_stats})

groups = defaultdict(list)
for row in rows:
    for layer, stats in row["layer_cpu_range_ms"].items():
        groups[(row["n"], row["mode"], layer)].append(stats["mean_ms"])
summary = []
for (n,mode,layer), values in sorted(groups.items()):
    summary.append({"n":n,"mode":mode,"layer":int(layer),"independent_trace_count":len(values),
                    "trace_mean_cpu_range_ms_mean":statistics.mean(values),
                    "trace_mean_cpu_range_ms_sd":statistics.stdev(values) if len(values)>1 else 0})
print(json.dumps({"trace_rows":rows,"summary":summary,
                  "meaning":"host NVTX wall duration enclosing prefetch(), not CPU self-time; includes any host-side waits"},indent=2))
