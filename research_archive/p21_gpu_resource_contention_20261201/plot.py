#!/usr/bin/env python3
"""Plot measured slowdown, benefit, and message-size prediction errors."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("screen", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    screen = json.loads(args.screen.read_text())
    modeled = json.loads(args.predictions.read_text())["predictions"]
    rows = [screen[f"8/{op}/4/qkv/auto/auto"]["metrics"] for op in ("ag", "rs", "ar", "a2a", "p2p")]

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    for metric, offset, scale, base, label, color in (
        ("comm_slowdown", -0.23, 100, 1, "Communication slowdown", "#37758d"),
        ("gemm_slowdown", 0, 100, 1, "GEMM slowdown", "#ad533c"),
        ("gain_fast_serial_pct", 0.23, 1, 0, "Makespan benefit", "#39754d"),
    ):
        values = [row[metric] for row in rows]
        median = [scale * (row["median"] - base) for row in values]
        err = [[scale * abs(row["median"] - row["bootstrap95"][i]) for row in values] for i in (0, 1)]
        ax.errorbar([i + offset for i in range(5)], median, yerr=err, fmt="o", color=color, label=label)
    ax.axhline(0, color="0.55", linewidth=0.8)
    ax.set_xticks(range(5), ["AG", "RS", "AR", "A2A", "P2P"])
    ax.set_ylabel("Percent vs. matched control")
    ax.set_title("8 GPUs, 4 MiB, QKV")
    ax.legend(loc="upper left", fontsize=8, frameon=False)

    held_out = [r for r in modeled.values() if r["message_holdout"]]
    actual = [r["measured_joint_us"] for r in held_out]
    bx.scatter(actual, [r["ideal_us"] for r in held_out], marker="x", color="#777573", label="No contention")
    bx.scatter(actual, [r["modeled_joint_us"] for r in held_out], color="#37758d", label="Two-rate model")
    extent = [min(actual) * 0.6, max(actual) * 1.1]
    bx.plot(extent, extent, linewidth=0.8, color="0.55")
    bx.set_xlabel("Measured makespan (μs)")
    bx.set_ylabel("Predicted makespan (μs)")
    bx.set_title("Held-out message sizes")
    bx.legend(fontsize=8, frameon=False)
    fig.savefig(args.output, dpi=180)


if __name__ == "__main__":
    main()
