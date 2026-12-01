#!/usr/bin/env python3
"""Evaluate a two-rate model on configurations held out from calibration."""

import argparse
import json
import statistics
from pathlib import Path


def med(rec, key):
    return rec["metrics"][key]["median"]


def rates(rec):
    c, g = [med(rec, f"overlap_{task}") for task in ("c", "g")]
    common = min(c, g)
    # During the common interval, the time lost is t * (1 - rate).
    return [(med(rec, solo) - concurrent + common) / common for solo, concurrent in (("comm_c", c), ("gemm_g", g))]


def predict(rec, rate):
    c = med(rec, "comm_c")
    g = med(rec, "gemm_g")
    time_to_first_finish = min(c / rate[0], g / rate[1])
    maximum_duration = max(c + time_to_first_finish * (1 - rate[0]), g + time_to_first_finish * (1 - rate[1]))
    graph_overhead = max(med(rec, "comm_joint") - c, med(rec, "gemm_joint") - g)
    return maximum_duration + graph_overhead


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("screen", type=Path)
    parser.add_argument("extended", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    screen = json.loads(args.screen.read_text())
    holdout = json.loads(args.extended.read_text())
    calibration = {key.split("/")[1]: rates(rec) for key, rec in screen.items()}
    predictions = {}
    for key, rec in holdout.items():
        world, op, mib, shape, *conditions = key.split("/")
        if op not in calibration or len(conditions) != 2:
            continue
        rate = calibration[op]
        if min(rate) <= 0:
            raise RuntimeError(f"Non-positive fitted relative rate for {op}: {rate}")
        ideal = med(rec, "ideal_us")
        modeled = predict(rec, rate)
        actual = med(rec, "overlap_joint")
        serial = min(med(rec, "serial_cg_joint"), med(rec, "serial_gc_joint"))
        predictions[key] = {
            "measured_joint_us": actual,
            "serial_us": serial,
            "ideal_us": ideal,
            "modeled_joint_us": modeled,
            "modeled_error_pct": 100 * (modeled / actual - 1),
            "ideal_error_pct": 100 * (ideal / actual - 1),
            "modeled_sign_matches": (modeled < serial) == (actual < serial),
            "message_holdout": world == "8" and mib != "4" and shape == "qkv" and conditions == ["auto", "auto"],
        }

    def evaluate(entries):
        return {
            "n": len(entries),
            "model_median_absolute_pct": statistics.median(abs(r["modeled_error_pct"]) for r in entries),
            "ideal_median_absolute_pct": statistics.median(abs(r["ideal_error_pct"]) for r in entries),
            "gain_direction_matches": sum(r["modeled_sign_matches"] for r in entries),
        }

    messages = {key: row for key, row in predictions.items() if row["message_holdout"]}
    byte_classes = sorted({key.split("/")[2] for key in messages})
    result = {
        "relative_rates": calibration,
        "predictions": predictions,
        "message_holdout": evaluate(list(messages.values())),
        "message_holdout_by_mib": {
            mib: evaluate([row for key, row in messages.items() if key.split("/")[2] == mib]) for mib in byte_classes
        },
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
