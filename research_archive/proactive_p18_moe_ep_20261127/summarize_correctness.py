#!/usr/bin/env python3
"""Compact completeness summary for P18 full-rank snapshot comparisons."""
import glob
import json
import os
import collections

root = "/mnt/si002365wekc/zwx/code/recom/qwen3_bench/results/p18_20261127/correctness"
results = []
for path in sorted(glob.glob(os.path.join(root, "*_compare.json"))):
    if path.endswith("N2_rerun_compare.json"):
        continue
    data = json.load(open(path))
    violations = []
    covered = collections.defaultdict(lambda: [0, 0])
    for rank in data:
        for phase in ("initial", "observed"):
            for section, summary in rank[phase]["sections"].items():
                covered[phase + "/" + section][0] += summary["elements"]
                covered[phase + "/" + section][1] += summary["tensors"]
                violations.append(summary["violations"])
    results.append({
        "comparison": os.path.basename(path),
        "rank_count": len({x["rank"] for x in data}),
        "all_sections_zero_violations": not any(violations),
        "sections": {k: {"elements": v[0], "tensor_rank_copies": v[1]} for k, v in covered.items()},
    })

lifecycle = []
for path in sorted(glob.glob(os.path.join(root, "*.lifecycle.rank*.jsonl"))):
    rows = [json.loads(x) for x in open(path)]
    mode = os.path.basename(path).split("_N")[0]
    no_prefetch = mode in ("C2noop", "Cnoop")
    expected_calls = ["forward", "backward"] if no_prefetch else ["forward", "prefetch"]
    invalid = [r for r in rows if not r["released"] or r["state"] != "consumed"
               or r["cache_bytes_after_consume"] != 0 or r["calls"] != expected_calls
               or (not no_prefetch and not r["cached_grad_fn_at_consume"])]
    lifecycle.append({"file": os.path.basename(path), "instances": len(rows), "invalid": len(invalid)})

print(json.dumps({"comparisons": results, "lifecycle": lifecycle}, indent=2))
