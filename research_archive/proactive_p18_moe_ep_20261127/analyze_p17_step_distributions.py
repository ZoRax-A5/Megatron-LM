#!/usr/bin/env python3
"""Re-extract P17 local rank-0 interval timer samples without discarding tails."""
import json
import math
import pathlib
import re
import statistics
import sys

root = pathlib.Path(sys.argv[1])
rows = []
pattern = re.compile(
    r"\[(.*?)\].*?iteration\s+(\d+)/\s*50.*?elapsed time per iteration \(ms\):\s*([\d.]+)"
)
for path in sorted(root.glob("*.log")):
    match = re.fullmatch(r"(C0|Cnoop|C1|C2|C1serial)_r([123])\.log", path.name)
    if not match:
        continue
    mode, repeat = match.groups()
    samples = [
        {"timestamp": ts, "iteration": int(step), "ms": float(ms)}
        for ts, step, ms in pattern.findall(path.read_text(errors="replace"))
        if 21 <= int(step) <= 50
    ]
    values = [x["ms"] for x in samples]
    ordered = sorted(values)
    if not values:
        continue
    rows.append({
        "mode": mode,
        "repeat": int(repeat),
        "log": path.name,
        "first_log_timestamp": samples[0]["timestamp"],
        "last_log_timestamp": samples[-1]["timestamp"],
        "n_steps": len(samples),
        "mean_ms": statistics.mean(values),
        "median_ms": statistics.median(values),
        "p90_nearest_rank_ms": ordered[math.ceil(.90 * len(ordered)) - 1],
        "p95_nearest_rank_ms": ordered[math.ceil(.95 * len(ordered)) - 1],
        "max_ms": max(values),
        "max_iteration": samples[values.index(max(values))]["iteration"],
        "mean_without_steps_25_28_ms": statistics.mean(x["ms"] for x in samples if x["iteration"] not in (25, 28)),
        "step25_ms": next((x["ms"] for x in samples if x["iteration"] == 25), None),
        "step28_ms": next((x["ms"] for x in samples if x["iteration"] == 28), None),
        "samples": samples,
    })
json.dump({"source": str(root), "timer_scope": "P17 rank-0 Megatron interval-time; one log reports each step", "runs": rows}, sys.stdout, indent=2)
print()
