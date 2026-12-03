"""Aggregate independent launches, retaining rank/step samples in their original runs."""

import argparse
import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path

from analyze_trace import analyze, pair
from compare import load_run

CASES = ("baseline", "ag", "rs", "ar", "dispatch", "combine", "p2p")
TOKENS_PER_STEP = 8 * 2048


def summarize_launch(directory):
    manifest, ranks = load_run(directory)
    warmup = manifest["warmup"]
    steps = list(zip(*(rows[warmup:] for rows in ranks.values()), strict=True))
    samples = [max(row["elapsed_ns"] for row in group) / 1_000_000 for group in steps]
    allocated = max(row["allocated"] for group in steps for row in group)
    reserved = max(row["reserved"] for group in steps for row in group)
    jobs = Counter()
    flops = Counter()
    work = {}
    early_layers = set()
    for rank, rows in ranks.items():
        work[rank] = [
            dict(loss=row["loss"], skip=row["skipped"], windows=row["windows"],
                 replay=[job[:4] for job in row["jobs"]]) for row in rows
        ]
        for row in rows[warmup:]:
            for layer, _, _, n_flops, mode, _ in row["jobs"]:
                if mode == "early":
                    early_layers.add(layer)
                key = f"{row['stage']}/{mode}"
                jobs[key] += 1
                flops[key] += n_flops
    warm_steps = samples
    median_ms = statistics.median(warm_steps)
    return dict(
        steps=len(warm_steps), median_ms=median_ms, step_ms=warm_steps,
        tokens_s=TOKENS_PER_STEP * 1000 / median_ms,
        allocated_gib=allocated / 2**30, reserved_gib=reserved / 2**30,
        jobs=dict(jobs), flops=dict(flops), early_layers=sorted(early_layers),
        workload_sha256=hashlib.sha256(json.dumps(work,sort_keys=True).encode()).hexdigest(),
    )


def stats(values):
    if not values:
        return None
    return dict(n=len(values), mean=statistics.mean(values), median=statistics.median(values),
                sd=statistics.stdev(values) if len(values) > 1 else None,
                minimum=min(values), maximum=max(values))


def summarize(root, trace_base=None):
    results = {name: dict(launches={}, comparisons={}, trace=None) for name in CASES}
    baseline = analyze(trace_base) if trace_base is not None else None
    for name, record in results.items():
        verify_path = root / "verify" / name / "comparison.json"
        record["verify"] = json.loads(verify_path.read_text()) if verify_path.is_file() else None
        if name == "baseline" and (root / "verify" / name / "exit.json").is_file():
            record["verify"] = dict(passed=json.loads((root / "verify" / name / "exit.json").read_text())["returncode"] == 0)
        trace_dir = root / "trace" / name
        if name == "baseline" and baseline:
            record["trace"] = baseline[0]
        elif baseline and (trace_dir / "trace.sqlite").is_file() and (trace_dir / "exit.json").is_file():
            report, jobs, windows = analyze(trace_dir)
            pair(report, jobs, windows, baseline)
            (trace_dir / "overlap.json").write_text(json.dumps(report, indent=2) + "\n")
            (trace_dir / "intervals.json").write_text(json.dumps(dict(jobs=list(jobs.values()),
                              windows=list(windows.values())), separators=(",",":")) + "\n")
            record["trace"] = report.copy()
            record["trace"]["paired"] = {
                k: v for k,v in report["paired"].items() if k != "sample"
            }
        for run in sorted((root / "perf").glob(f"r*/{name}")):
            status = run / "exit.json"
            if status.is_file() and json.loads(status.read_text())["returncode"] == 0:
                record["launches"][run.parent.name] = summarize_launch(run)
        record["metrics"] = {
            key: stats([run[key] for run in record["launches"].values()])
            for key in ("median_ms", "tokens_s", "allocated_gib", "reserved_gib")
        }

    for name, record in results.items():
        if name == "baseline":
            continue
        for i, run in record["launches"].items():
            b = results["baseline"]["launches"].get(i)
            if b is None:
                continue
            record["comparisons"][i] = dict(
                same_workload=b["workload_sha256"] == run["workload_sha256"],
                step_pct=100*(run["median_ms"]/b["median_ms"]-1),
                tokens_pct=100*(run["tokens_s"]/b["tokens_s"]-1),
                allocated_pct=100*(run["allocated_gib"]/b["allocated_gib"]-1),
                reserved_pct=100*(run["reserved_gib"]/b["reserved_gib"]-1),
            )
        deltas = [
            p["step_pct"] for p in record["comparisons"].values() if p["same_workload"]
        ]
        record["step_delta_pct"] = stats(deltas)
        # One additional paired launch when the initial effect is smaller than the
        # measured between-pair spread, or below one percentage point.
        record["near_noise"] = len(deltas) >= 3 and abs(statistics.median(deltas)) <= max(
            1.0, statistics.stdev(deltas)
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--trace-baseline", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = summarize(args.root, args.trace_baseline)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    for case, row in summary.items():
        print(case,len(row["launches"]),row["step_delta_pct"] if "step_delta_pct" in row else "baseline",
              row["trace"]["totals"].get("positive",0) if row["trace"] else None)
