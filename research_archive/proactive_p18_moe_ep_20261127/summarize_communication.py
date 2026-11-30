#!/usr/bin/env python3
"""Summarize P18 target Combine payload/split sizes from rank-local observations."""
import collections
import glob
import json
import os
import re
import statistics
import sys

root = sys.argv[1]
groups = collections.defaultdict(list)
signatures = collections.defaultdict(list)
for path in glob.glob(os.path.join(root, "small_N*.combine.rank*.jsonl")):
    name = os.path.basename(path)
    match = re.fullmatch(r"small_N(\d+)_(.+)_r(\d+)\.combine\.rank(\d+)\.jsonl", name)
    if not match:
        continue
    n, mode, rep, rank = int(match.group(1)), match.group(2), int(match.group(3)), int(match.group(4))
    for line in open(path):
        row = json.loads(line)
        # Megatron's 1-based logged iteration 21..50 maps to P18's 0-based step 20..49.
        if not (20 <= int(row["step"]) <= 49) or "input_bytes" not in row:
            continue
        row.update(n=n, mode=mode, rep=rep, rank=rank)
        row["input_splits"] = [int(x) for x in row["input_splits"]]
        row["output_splits"] = [int(x) for x in row["output_splits"]]
        groups[(n, mode)].append(row)
        signatures[(n, rep, mode)].append((rank, int(row["step"]), row["input_shape"], row["input_splits"], row["output_splits"]))

result = []
for (n, mode), rows in sorted(groups.items()):
    per_rank = {}
    for rank in range(8):
        rs = [row for row in rows if row["rank"] == rank]
        if not rs:
            continue
        per_rank[str(rank)] = {
            "observations": len(rs),
            "input_tokens_mean": statistics.mean(row["input_shape"][0] for row in rs),
            "input_tokens_max": max(row["input_shape"][0] for row in rs),
            "send_bytes_mean": statistics.mean(row["input_bytes"] for row in rs),
            "peer_output_splits_mean": [
                statistics.mean(row["input_splits"][i] for row in rs) for i in range(8)
            ],
            "peer_input_splits_mean": [
                statistics.mean(row["output_splits"][i] for row in rs) for i in range(8)
            ],
        }
    all_tokens = [row["input_shape"][0] for row in rows]
    all_bytes = [row["input_bytes"] for row in rows]
    step_rank_max = []
    step_imbalances = []
    for rep in sorted({row["rep"] for row in rows}):
        for step in range(20, 50):
            vals = [row["input_shape"][0] for row in rows if row["rep"] == rep and row["step"] == step]
            if len(vals) == 8:
                step_rank_max.append(max(vals))
                step_imbalances.append(max(vals) / statistics.mean(vals) if statistics.mean(vals) else None)
    result.append({
        "n_replays": n,
        "mode": mode,
        "run_replicates_with_split_metadata": sorted({row["rep"] for row in rows}),
        "rank_step_observations": len(rows),
        "combine_input_tokens_mean": statistics.mean(all_tokens),
        "combine_input_tokens_max": max(all_tokens),
        "combine_send_bytes_mean": statistics.mean(all_bytes),
        "combine_input_token_max_rank_mean": statistics.mean(step_rank_max) if step_rank_max else None,
        "per_step_rank_max_over_mean_mean": statistics.mean(x for x in step_imbalances if x is not None) if step_imbalances else None,
        "per_step_rank_max_over_mean_max": max(x for x in step_imbalances if x is not None) if step_imbalances else None,
        "per_rank": per_rank,
    })
route_reproducibility = []
for n in (1, 2, 3):
    for rep in (1, 2, 3):
        candidates = {mode: sorted(signatures.get((n, rep, mode), [])) for mode in ("C1serial", "C2serial-stream", "C2")}
        present = [value for value in candidates.values() if value]
        route_reproducibility.append({
            "n_replays": n,
            "replicate": rep,
            "modes_with_full_split_metadata": [mode for mode, value in candidates.items() if value],
            "same_route_and_splits_across_modes": bool(len(present) == 3 and present[0] == present[1] == present[2]),
            "observations_per_mode": {mode: len(value) for mode, value in candidates.items()},
        })
print(json.dumps({"target_combine_steady_route_load": result, "route_reproducibility": route_reproducibility}, indent=2))
