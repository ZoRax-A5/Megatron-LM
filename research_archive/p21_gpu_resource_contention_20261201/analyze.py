#!/usr/bin/env python3
"""Aggregate matched GPU-clock measurements by independent launch."""

import argparse
import gzip
import json
import random
import statistics as stats
from collections import defaultdict
from pathlib import Path

MODES = {"comm", "gemm", "serial_cg", "serial_gc", "overlap"}


def percentile(ordered, fraction):
    position = (len(ordered) - 1) * fraction
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (position - low) * (ordered[high] - ordered[low])


def describe(values):
    rng = random.Random(2121)
    ordered = sorted(values)
    interval = None
    if len(values) >= 5:
        draws = sorted(stats.median(rng.choices(values, k=len(values))) for _ in range(10000))
        interval = [percentile(draws, q) for q in (0.025, 0.975)]
    return {
        "median": stats.median(values),
        "mean": stats.mean(values),
        "sd": stats.stdev(values) if len(values) > 1 else None,
        "range": [ordered[0], ordered[-1]],
        "iqr": [percentile(ordered, q) for q in (0.25, 0.75)],
        "bootstrap95": interval,
    }


def load(directory):
    records = [json.loads(gzip.decompress(p.read_bytes())) for p in sorted(directory.glob("rank*.json.gz"))]
    assert records
    first = records[0]
    assert not first["trace"]
    assert {rec["rank"] for rec in records} == set(range(first["size"]))
    assert all(
        (rec["size"], rec["repeat"], rec["trace"], rec["config"])
        == (first["size"], first["repeat"], False, first["config"])
        for rec in records
    )
    results = {}
    for cases in zip(*(rec["cases"] for rec in records), strict=True):
        config = cases[0]["case"]
        assert all(c["case"] == config and c["checks"] == dict.fromkeys(MODES, True) for c in cases)
        samples = defaultdict(dict)
        for rows in zip(*(case["rows"] for case in cases), strict=True):
            f = rows[0]
            assert all(
                (r["sample"], r["mode"], r["position"]) == (f["sample"], f["mode"], f["position"]) for r in rows
            )
            submits = [r["submit_ns"] for r in rows]
            row = {
                key: max(r[key] for r in rows)
                for key in f
                if key in ("c", "g", "joint", "c_offset", "g_offset", "c_finish", "g_finish")
            }
            row.update(submit_skew=(max(submits) - min(submits)) / 1000)
            for rank, r in enumerate(rows):
                if "c" in r:
                    row[f"c_rank{rank}"] = r["c"]
            assert row["joint"] > 0
            samples[f["sample"]][f["mode"]] = row

        metrics = defaultdict(list)
        for sample in samples.values():
            assert sample.keys() == MODES
            comm, gemm, overlap = (sample[mode] for mode in ("comm", "gemm", "overlap"))
            serial_cg, serial_gc = (sample[mode]["joint"] for mode in ("serial_cg", "serial_gc"))
            duration = overlap["joint"]
            metrics["comm_slowdown"].append(overlap["c"] / comm["c"])
            metrics["gemm_slowdown"].append(overlap["g"] / gemm["g"])
            metrics["comm_finish_slowdown"].append(overlap["c_finish"] / comm["c_finish"])
            metrics["gain_cg_pct"].append(100 * (1 - duration / serial_cg))
            metrics["gain_gc_pct"].append(100 * (1 - duration / serial_gc))
            metrics["gain_fast_serial_pct"].append(100 * (1 - duration / min(serial_cg, serial_gc)))
            metrics["ideal_us"].append(max(comm["joint"], gemm["joint"]))
            metrics["ideal_excess_us"].append(duration - metrics["ideal_us"][-1])
            for mode, row in sample.items():
                for key, value in row.items():
                    metrics[f"{mode}_{key}"].append(value)
            if config[0] == "p2p":
                for parity, name in ((0, "send"), (1, "recv")):
                    ranks = range(parity, first["size"], 2)
                    c0 = max(comm[f"c_rank{rank}"] for rank in ranks)
                    c1 = max(overlap[f"c_rank{rank}"] for rank in ranks)
                    metrics[f"{name}_slowdown"].append(c1 / c0)
        key = "/".join(map(str, (first["size"], *config)))
        results[key] = dict(
            n_samples=len(samples),
            repeat=first["repeat"],
            medians={key: stats.median(data) for key, data in metrics.items()},
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("directories", nargs="+", type=Path)
    args = parser.parse_args()
    groups = defaultdict(list)
    for directory in args.directories:
        env = dict(line.split("=", 1) for line in (directory / "env.txt").read_text().splitlines())
        for key, run in load(directory).items():
            intervention = (env.get("NCCL_ALGO", "auto"), env.get("NCCL_PROTO", "auto"))
            if "NCCL_MAX_CTAS" in env:
                intervention += ("ctas=" + env["NCCL_MAX_CTAS"],)
            groups["/".join((key, *intervention))].append(run)
    result = {}
    for key, runs in sorted(groups.items()):
        assert len(set(r["repeat"] for r in runs)) == len(runs), key
        result[key] = {
            "n": len(runs),
            "runs": runs,
            "metrics": {k: describe([r["medians"][k] for r in runs]) for k in runs[0]["medians"]},
        }
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
