"""Link rank-local NVTX, CUDA launches, and GPU intervals recorded by NSYS."""

import argparse
import bisect
import json
import re
import sqlite3
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from compare import load_run

OPS = {
    "ag": "allgather", "rs": "reducescatter", "ar": "allreduce", "p2p": "sendrecv",
    "dispatch": "sendrecv", "dispatch_probability": "sendrecv", "combine": "sendrecv",
}


def merged(intervals):
    result = []
    for start, end in sorted(intervals):
        if result and start <= result[-1][1]:
            result[-1][1] = max(end, result[-1][1])
        elif start < end:
            result.append([start, end])
    return result


def length(intervals):
    return sum(b - a for a, b in merged(intervals))


def is_gemm(name):
    return "nccl" not in name and ("gemm" in name or "xmma" in name)


def expected_nccl(site, name):
    normalized = re.sub("[^a-z]", "", name.lower())
    return "nccl" in normalized and (
        OPS[site] in normalized or site in ("dispatch", "combine", "dispatch_probability")
        and "alltoall" in normalized
    )


def analyze(folder):
    manifest, ranks = load_run(folder)
    warmup = manifest["warmup"]
    case = manifest["case"]
    db = sqlite3.connect(folder / "trace.sqlite")
    tables = {row[0] for row in db.execute("select name from sqlite_master where type='table'")}
    strings = dict(db.execute("select id,value from StringIds"))
    kernels = defaultdict(list)
    all_nccl = defaultdict(list)
    for a, b, pid, corr, device, context, stream, name in db.execute(
            "select start,end,globalPid,correlationId,deviceId,contextId,streamId,shortName "
            "from CUPTI_ACTIVITY_KIND_KERNEL"):
        proc = pid >> 24
        k = (a, b, proc, device, context, stream, corr, strings[name])
        kernels[proc, corr].append(k)
        if "nccl" in k[-1].lower():
            all_nccl[proc, device, context].append(k)

    launches = defaultdict(list)
    for table in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"):
        if table in tables:
            for a, tid, corr in db.execute(f"select start,globalTid,correlationId from {table}"):
                if (tid >> 24, corr) in kernels:
                    launches[tid].append((a, corr))
    for values in launches.values():
        values.sort()

    jobs, windows = {}, {}
    pids, nsys_steps = set(), set()
    named_nccl = defaultdict(set)
    for begin, end, label, tid in db.execute(
        "select start,end,text,globalTid from NVTX_EVENTS where text like 'P27|%' and end is not null"
    ):
        m = json.loads(label[4:])
        rank, step = m["rank"], m["step"]
        if step < warmup:
            continue
        pids.add(tid >> 24)
        if m["kind"] == "step":
            nsys_steps.add((rank,step))
            continue
        calls = launches[tid]
        first = bisect.bisect_left(calls, (begin, -1))
        last = bisect.bisect_right(calls, (end, float("inf")))
        children = {kernel for _, corr in calls[first:last] for kernel in kernels[tid >> 24, corr]}
        if m["kind"] == "comm":
            children = sorted(x for x in children if expected_nccl(m["site"], x[-1]))
            named_nccl[m["site"]].update(children)
            windows[rank,step,m["window"]] = dict(meta=m, kernels=children, ns=length(x[:2] for x in children),
                                                        host_start_ns=begin, host_end_ns=end)
        else:
            children = sorted(x for x in children if is_gemm(x[-1].lower()))
            jobs[rank,step,m["layer"],m["mb"]] = dict(meta=m, kernels=children, ns=length(x[:2] for x in children))

    expected_jobs = {(rank, row["step"], job[0], job[1]): job for rank, rows in ranks.items()
                     for row in rows[warmup:] for job in row["jobs"]}
    expected_steps = {(rank, row["step"]) for rank, rows in ranks.items() for row in rows[warmup:]}
    expected_windows = {(rank, row["step"], f"{site}:{ordinal}") for rank, rows in ranks.items()
                        for row in rows[warmup:] for site, n in row["windows"].items()
                        for ordinal in range(1,n+1)}
    site_counts = Counter(data["meta"]["site"] for data in windows.values() if data["kernels"])
    site_residency = Counter()
    for data in windows.values():
        site_residency[data["meta"]["site"]] += data["ns"]
    absent_windows = Counter(key[2].split(":")[0] for key in expected_windows
                             if key not in windows or not windows[key]["kernels"])
    totals = Counter()
    for key, row in jobs.items():
        rows = row["kernels"]
        metadata = row["meta"]
        row["overlap_ns"] = 0
        row["other_ns"] = 0
        row["other_kernels"] = []
        row["target_ns"] = None
        target = windows.get((*key[:2], metadata["site"]))
        if target is not None:
            row["target_ns"] = target["ns"]
        hits, other, other_kernels = [], [], set()
        target_set = set(target["kernels"]) if target is not None else set()
        for gemm in rows:
            for comm in all_nccl[gemm[2:5]]:
                lo, hi = max(gemm[0], comm[0]), min(gemm[1], comm[1])
                if lo < hi and gemm[5] != comm[5]:
                    if comm in target_set:
                        hits.append((lo, hi))
                    else:
                        other.append((lo, hi))
                        other_kernels.add(comm)
        row["overlap_ns"] = length(hits)
        row["other_ns"] = length(other)
        row["other_kernels"] = sorted(other_kernels)
        totals["gemm_ns"] += row["ns"]
        totals["target_overlap_ns"] += row["overlap_ns"]
        totals["other_overlap_ns"] += row["other_ns"]
        if metadata["timing"] == "early":
            totals["early"] += 1
            totals["early_flops"] += metadata["flops"]
            totals["early_gemm_ns"] += row["ns"]
        if row["overlap_ns"]:
            totals["positive"] += 1
            totals["positive_flops"] += metadata["flops"]
            totals["positive_with_other_nccl"] += bool(row["other_ns"])
        totals["total_flops"] += metadata["flops"]

    compatibility, errors = set(), set()
    if "DIAGNOSTIC_EVENT" in tables:
        for severity, msg, process in db.execute(
                "select distinct severity,text,globalPid from DIAGNOSTIC_EVENT where severity in (2,3)"):
            if process is None or process >> 24 in pids:
                if severity == 3 or re.search(
                    "dropped|lost|incomplete|overflow|no CUDA events|no NVTX events|"
                    "profiling might have not been started", msg, re.I
                ):
                    errors.add(msg)
                else:
                    compatibility.add(msg)
    by_dispatch = defaultdict(dict)
    for window in windows.values():
        meta = window["meta"]
        if meta["site"] in ("dispatch", "dispatch_probability"):
            key = tuple(meta[k] for k in ("rank", "step", "layer", "mb"))
            by_dispatch[key][meta["site"]] = window
    dispatch_gaps = [
        v["dispatch_probability"]["host_start_ns"]-v["dispatch"]["host_end_ns"]
        for v in by_dispatch.values() if v.keys() == {"dispatch", "dispatch_probability"}
    ]
    counts = dict(totals)
    counts.update(jobs=len(jobs), expected_jobs=len(expected_jobs),
                  matched_jobs=sum(bool(row["kernels"]) for row in jobs.values()),
                  early_with_target=sum(row["target_ns"] is not None and row["target_ns"] > 0 for row in jobs.values()))
    complete = (nsys_steps == expected_steps and jobs.keys() == expected_jobs.keys()
                and windows.keys() == expected_windows and not errors and not absent_windows)
    complete &= all(expected_jobs[key][2:6] == [
        row["meta"]["tokens"],row["meta"]["flops"],row["meta"]["timing"],row["meta"]["site"]
    ] for key,row in jobs.items() if key in expected_jobs)
    complete &= all(row["kernels"] or row["meta"]["tokens"] == 0 for row in jobs.values())
    summary = dict(case=case, complete=complete, sites=dict(site_counts), absent_windows=dict(absent_windows),
                   kernel_names={site: sorted({k[-1] for k in ks}) for site,ks in named_nccl.items()},
                   totals=counts, nccl_kernel_sums_ns=dict(site_residency),
                   dispatch_host_gap=dict(n=len(dispatch_gaps), median_ns=statistics.median(dispatch_gaps)
                                          if dispatch_gaps else None),
                   trace_errors=sorted(errors), notices=sorted(compatibility))
    return summary, jobs, windows


def pair(summary, jobs, windows, baseline):
    base, bjobs, bwindows = baseline
    paired, comm_ratios = [], []
    for key, job in jobs.items():
        if not job["overlap_ns"] or key not in bjobs:
            continue
        reference = bjobs[key]
        if reference["meta"]["tokens"] != job["meta"]["tokens"] or not reference["ns"]:
            continue
        paired.append(dict(rank=key[0],step=key[1],layer=key[2],mb=key[3],
                           ratio=job["ns"]/reference["ns"], overlap_ns=job["overlap_ns"],
                           other_ns=job["other_ns"], baseline_other_ns=reference["other_ns"]))
        past = bwindows.get((*key[:2],job["meta"]["site"]))
        if past and past["ns"] and job["target_ns"]:
            comm_ratios.append(job["target_ns"]/past["ns"])
    isolated = [row["ratio"] for row in paired if not row["other_ns"] and not row["baseline_other_ns"]]
    summary["paired"] = dict(
        n=len(paired), gemm_ratio_median=statistics.median(x["ratio"] for x in paired) if paired else None,
        comm_n=len(comm_ratios), comm_ratio_median=statistics.median(comm_ratios) if comm_ratios else None,
        clean_n=len(isolated), clean_gemm_ratio_median=statistics.median(isolated) if isolated else None,
        sample=paired,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    summary, jobs, windows = analyze(args.run)
    if args.baseline:
        pair(summary, jobs, windows, analyze(args.baseline))
    (args.run / "overlap.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.run / "intervals.json").write_text(json.dumps(dict(jobs=list(jobs.values()),
        windows=list(windows.values())), separators=(",",":")) + "\n")
    print(json.dumps({k:v for k,v in summary.items() if k != "paired"}, indent=2))
