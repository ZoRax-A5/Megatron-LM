"""Recheck selected historical NCCL CTA counts directly in exported SQLite traces."""

import argparse
import json
import sqlite3
import subprocess
import sys
from collections import Counter
from pathlib import Path


def read_trace(path):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        return list(
            db.execute(
                """SELECT k.start,k.end,k.deviceId,k.streamId,s.value,k.gridX*k.gridY*k.gridZ,
            k.blockX*k.blockY*k.blockZ FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds s ON s.id=k.shortName WHERE s.value LIKE 'nccl%'"""
            )
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("historical_root", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cases = [
        "proactive_p10_20261120/4b_s2/trace.sqlite",
        "proactive_p10_20261120/small_s2/trace.sqlite",
        "proactive_p10_20261120/sp_control/trace.sqlite",
        "proactive_p11_20261120/p11_4b_C1late_trace_conn1/trace.sqlite",
        "proactive_p12_20261120/p12_4b_C1_trace_conn1/trace.sqlite",
        "proactive_p14_20261124/p14_4b_C0_trace_conn1_pp2/trace.sqlite",
        "proactive_p15_20261124/p15_4b_C0_trace_conn1_tp2/trace.sqlite",
        "p17_20261124/ep2_trace.sqlite",
        "p17_20261124/ep8_trace.sqlite",
    ]
    out = {
        "all_nccl_in_trace": {
            case: [
                [*signature, n]
                for signature, n in sorted(Counter(x[4:] for x in read_trace(args.historical_root / case)).items())
            ]
            for case in cases
        }
    }
    phases = {}
    for stage, pattern in (
        ("p19", "proactive_p19*/data/nsys_analysis/small_*.json"),
        ("p20", "proactive_p20*/data/nsys_analysis/layer1_*.json"),
    ):
        totals = Counter()
        used = []
        for j in sorted(args.archive.glob(pattern)):
            if j.name.endswith(".summary.json"):
                continue
            source = json.loads(j.read_text())
            recorded = Path(source.get("trace", source.get("source")))
            path = args.historical_root / Path(*recorded.parts[recorded.parts.index("results") + 1 :])
            known = {row[:4]: row[4:] for row in read_trace(path)}
            if stage == "p19":
                annotated = [("TARGET_COMBINE", k) for item in source["instances"] for k in item["nccl_kernels"]]
            else:
                annotated = [
                    (ph["kind"], k)
                    for item in source["rank_step_rows"]
                    for ph in item["phases"]
                    if ph["kind"].startswith("DISPATCH_")
                    for k in ph["kernels"]
                    if "nccl" in k["name"].lower()
                ]
            for phase, k in annotated:
                signature = known[tuple(k[field] for field in ("start", "end", "device", "stream"))]
                totals[(phase, *signature)] += 1
            used.append(str(path))
        phases[stage] = {"traces": used, "histogram": [[*sig, n] for sig, n in sorted(totals.items())]}
    p18 = args.historical_root / "p18_20261127/nsys/small_N1_C2_r3/trace.sqlite"
    correction = next(args.archive.glob("proactive_p19*/analyze_nsys_trace.py"))
    p18_labels = json.loads(subprocess.check_output([sys.executable, str(correction), str(p18)], text=True))
    known = {row[:4]: row[4:] for row in read_trace(p18)}
    hist = Counter(
        known[tuple(k[field] for field in ("start", "end", "device", "stream"))]
        for item in p18_labels["instances"]
        for k in item["nccl_kernels"]
    )
    phases["p18_rechecked"] = {"trace": str(p18), "histogram": [[*sig, n] for sig, n in sorted(hist.items())]}
    out["historical_annotated"] = phases
    args.output.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
