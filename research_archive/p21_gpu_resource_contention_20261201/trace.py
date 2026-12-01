#!/usr/bin/env python3
"""Match NVTX-marked graph replays to same-process GPU kernel nodes."""

import argparse
import json
import re
import sqlite3
import statistics
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path


def parse(path):
    groups = defaultdict(list)
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        apis = defaultdict(list)
        for tid, start, corr in db.execute(
            """SELECT globalTid, start, correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME
            JOIN StringIds ON id=nameId WHERE value LIKE 'cudaGraphLaunch_%' ORDER BY start"""
        ):
            apis[tid].append((start, corr))
        nodes = defaultdict(list)
        for *kernel, pid, corr in db.execute(
            """SELECT k.start,k.end,s.value,short.value,k.deviceId,k.streamId,
            k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ,k.registersPerThread,
            k.staticSharedMemory,k.dynamicSharedMemory,k.globalPid,k.correlationId
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName
            JOIN StringIds short ON short.id=k.shortName
            WHERE k.graphNodeId>0 ORDER BY k.start"""
        ):
            nodes[pid >> 24, corr].append(tuple(kernel))
        ranges = db.execute("SELECT start,end,text,globalTid FROM NVTX_EVENTS WHERE text LIKE 'P21:%'")
        for start, end, label, tid in ranges:
            _, case, mode, rank, sample = label.split(":")
            launch_list = apis[tid]
            index = bisect_left(launch_list, (start,))
            submitted, corr = launch_list[index]
            assert start <= submitted <= end, label
            assert index + 1 == len(launch_list) or launch_list[index + 1][0] > end, label
            kernels = [k for k in nodes[tid >> 24, corr] if k[0] >= start and k[1] <= end]
            assert kernels and all(k[4] == kernels[0][4] for k in kernels), label
            rendezvous, *targets = kernels
            assert re.search(r"AllReduce.*u32", rendezvous[3]), (label, rendezvous[3])
            comm = [k for k in targets if k[3].lower().startswith("nccl")]
            gemm = [k for k in targets if "gemm" in k[3].lower()]
            assert len(comm) == (mode != "gemm"), (label, targets)
            assert len(gemm) == (mode != "comm"), (label, targets)
            assert all(
                any(tag in k[3].lower() for tag in ("sleep", "spin")) for k in targets if k not in comm + gemm
            ), targets
            intersection = 0
            if gemm and comm:
                c, g = comm[0], gemm[0]
                intersection = max(0, min(c[1], g[1]) - max(c[0], g[0]))
                if mode.startswith("serial"):
                    assert intersection == 0, label
                if intersection:
                    assert c[5] != g[5], label
            groups[(case, mode)].append(
                {
                    "rank": int(rank),
                    "sample": int(sample),
                    "api_ns": submitted,
                    "rendezvous_end_ns": rendezvous[1],
                    "comm": comm,
                    "gemm": gemm,
                    "intersection_us": intersection / 1000,
                }
            )

    summary = {}
    for (case, mode), rows in sorted(groups.items()):
        samples = defaultdict(list)
        for row in rows:
            samples[row["sample"]].append(row)
        skew = {}
        for clock, read in (
            ("submit", lambda r: r["api_ns"]),
            ("rendezvous_end", lambda r: r["rendezvous_end_ns"]),
            ("comm_start", lambda r: r["comm"][0][0] if r["comm"] else None),
            ("gemm_start", lambda r: r["gemm"][0][0] if r["gemm"] else None),
        ):
            spread = []
            for ranks in samples.values():
                values = [read(r) for r in ranks]
                if None not in values:
                    spread.append((max(values) - min(values)) / 1000)
            if spread:
                skew[clock] = [statistics.median(spread), max(spread)]
        kernel_summary = {}
        for kind in ("comm", "gemm"):
            kernels = [r[kind][0] for r in rows if r[kind]]
            if kernels:
                kernel_summary[kind] = {
                    "residency_us_median": statistics.median((k[1] - k[0]) / 1000 for k in kernels),
                    "launch_geometry": [list(t) for t in sorted({k[3:4] + k[6:] for k in kernels})],
                }
        summary[f"{case}/{mode}"] = {
            "ranks_by_sample": {i: sorted(r["rank"] for r in rr) for i, rr in samples.items()},
            "n": len(rows),
            "intersections": sum(r["intersection_us"] > 0 for r in rows),
            "intersection_us_median": statistics.median(r["intersection_us"] for r in rows),
            "skew_us_median_max": skew,
            "kernels": kernel_summary,
            "rows": rows,
        }
    assert summary
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(parse(args.sqlite), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
