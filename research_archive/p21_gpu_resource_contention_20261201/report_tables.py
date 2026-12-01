#!/usr/bin/env python3
"""Render report tables directly from P21 summaries."""

import argparse
import json
from pathlib import Path


def absolute(metrics, key):
    v = metrics[key]
    if v["sd"] is None:
        return f"{v['median']:.1f}"
    return f"{v['median']:.1f} ± {v['sd']:.1f}"


def relative(metrics, key, factor, baseline=0):
    v = metrics[key]
    bound = v["bootstrap95"]
    value = factor * (v["median"] - baseline)
    interval_text = f" [{factor * (bound[0] - baseline):+.1f}, {factor * (bound[1] - baseline):+.1f}]" if bound else ""
    return f"{value:+.1f}{interval_text}"


def table(records, reference):
    print(
        "| 配置 | n | C 单跑→并发 μs | G 单跑→并发 μs | 串行 C→G / G→C μs | 并发联合 μs | 通信 Δ% | GEMM Δ% | 联合收益 % |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key, record in sorted(records.items(), key=lambda item: order(item[0])):
        metrics = record["metrics"]
        config = key.replace("/auto/auto", "").replace("/auto/", "/")
        if reference:
            config = key.split("/")[1].upper()
        fields = [
            config,
            str(record["n"]),
            f"{absolute(metrics, 'comm_c')} → {absolute(metrics, 'overlap_c')}",
            f"{absolute(metrics, 'gemm_g')} → {absolute(metrics, 'overlap_g')}",
            f"{absolute(metrics, 'serial_cg_joint')} / {absolute(metrics, 'serial_gc_joint')}",
            absolute(metrics, "overlap_joint"),
            relative(metrics, "comm_slowdown", 100, 1),
            relative(metrics, "gemm_slowdown", 100, 1),
            relative(metrics, "gain_fast_serial_pct", 1),
        ]
        print("| " + " | ".join(fields) + " |")


def order(key):
    n, op, mib, shape, *conditions = key.split("/")
    return -int(n), float(mib), ("ag", "rs", "ar", "a2a", "a2av", "p2p").index(op), shape, conditions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("screen", type=Path)
    parser.add_argument("extension", type=Path)
    args = parser.parse_args()
    print("### 8 卡 4 MiB 横向对照\n")
    table(json.loads(args.screen.read_text()), reference=True)
    print("\n### 定向扩展\n")
    table(json.loads(args.extension.read_text()), reference=False)


if __name__ == "__main__":
    main()
