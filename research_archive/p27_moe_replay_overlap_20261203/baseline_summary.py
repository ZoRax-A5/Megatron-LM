"""Compare native BL, on-demand RO and all six P27 CO paths."""

import argparse
import json
from pathlib import Path

from baseline_suite import ORDERS
from compare import load_run
from summarize import CASES, stats, summarize_launch

METRICS = ("median_ms", "tokens_s", "allocated_gib", "reserved_gib")


def matched_config(manifest, expected, native):
    def training_args(d):
        argv = d["argv"]
        return argv[argv.index("--tensor-model-parallel-size"):]

    reference = training_args(expected).copy()
    if native:
        for flag in ("--recompute-granularity", "--recompute-modules"):
            start = reference.index(flag)
            del reference[start:start + 2]
    assert training_args(manifest) == reference
    for key, value in expected["env"].items():
        if key not in {"P27_CASE", "P27_OUT", "P27_MODE"}:
            assert manifest["env"][key] == value, key


def check_workload(test, reference, native):
    manifest, ranks = test
    original, ref_ranks = reference
    matched_config(manifest, original, native)
    fields = ("step", "stage", "microbatches", "loss", "windows", "skipped", "should_exit")
    for rank, rows in ranks.items():
        for row, base in zip(rows, ref_ranks[rank], strict=True):
            assert all(row[k] == base[k] for k in fields), (rank, row["step"], manifest["case"])
            assert not row["skipped"] and not row["should_exit"]
            jobs = [job[:4] for job in row["jobs"]]
            expected = [] if native else [job[:4] for job in base["jobs"]]
            assert jobs == expected, (rank, row["step"], manifest["case"])


def change(value, baseline):
    return {k: 100 * (value[k] / baseline[k] - 1) for k in METRICS}


def summarize(out, historical):
    exact = json.loads((out / "verify/bl/comparison.json").read_text())
    assert exact["passed"] and exact["paired_rank_steps"] == 24
    historical_ro = load_run(historical.parent / "data/main/perf/r1/baseline")
    history = json.loads(historical.read_text())
    same_block = {}
    ro_vs_bl = []
    recompute_cost_ms = []
    for index, order in enumerate(ORDERS, 1):
        block = out / "perf" / f"r{index}"
        result = {}
        for name in order:
            case = block / name
            check_workload(load_run(case), historical_ro, native=name == "bl")
            result[name] = summarize_launch(case)
        assert all(r["steps"] == 12 for r in result.values())
        same_block[str(index)] = result
        ro_vs_bl.append(change(result["baseline"], result["bl"]))
        recompute_cost_ms.append(result["baseline"]["median_ms"] - result["bl"]["median_ms"])

    baseline = {case: {metric: stats([block[case][metric] for block in same_block.values()])
                       for metric in METRICS}
                for case in ("bl", "baseline")}
    comparisons = {}
    for case in CASES[1:]:
        record = history[case]
        historical_pairs = list(record["comparisons"].values())
        assert len(historical_pairs) >= 3 and all(pair["same_workload"] for pair in historical_pairs)
        new = [b for b in same_block.values() if case in b]
        assert len(new) == 1
        block = new[0]
        actual = block[case]
        direct_baseline = block["bl"]
        direct_ro = block["baseline"]
        old_pairs = {
            "median_ms": [p["step_pct"] for p in historical_pairs],
            "tokens_s": [p["tokens_pct"] for p in historical_pairs],
            "allocated_gib": [p["allocated_pct"] for p in historical_pairs],
            "reserved_gib": [p["reserved_pct"] for p in historical_pairs],
        }
        # Transfer each historical CO/RO ratio through each newly measured RO/BL ratio.
        # The resulting range describes sensitivity to the two observed sets of launches.
        transferred = {
            k: stats([100 * ((1 + measured[k] / 100) * (1 + old / 100) - 1)
                      for measured in ro_vs_bl for old in old_pairs[k]])
            for k in METRICS
        }
        direct_cost_ms = direct_ro["median_ms"] - direct_baseline["median_ms"]
        direct_saved_ms = direct_ro["median_ms"] - actual["median_ms"]
        comparisons[case] = dict(
            historical_launch_count=len(historical_pairs),
            historical_step_ms_saved_vs_ro=stats([
                history["baseline"]["launches"][i]["median_ms"] - record["launches"][i]["median_ms"]
                for i in record["comparisons"]
            ]),
            historical_co_vs_ro={k: stats(v) for k, v in old_pairs.items()},
            direct_block=next(i for i, b in same_block.items() if b is block),
            direct_co_vs_ro=change(actual, direct_ro),
            direct_co_vs_bl=change(actual, direct_baseline),
            transferred_co_vs_bl=transferred,
            direct_time_ms=dict(bl=direct_baseline["median_ms"], ro=direct_ro["median_ms"],
                                co=actual["median_ms"]),
            direct_step_ms_saved_vs_ro=direct_saved_ms,
            direct_recompute_cost_hidden_pct=100 * direct_saved_ms / direct_cost_ms if direct_cost_ms > 0 else None,
        )

    return dict(
        exact=exact, measured_launches=sum(len(b) for b in same_block.values()),
        blocks=same_block, baseline=baseline, ro_vs_bl_raw=ro_vs_bl,
        ro_vs_bl={k: stats([p[k] for p in ro_vs_bl]) for k in METRICS},
        recompute_cost_ms=stats(recompute_cost_ms),
        recompute_cost_ms_raw=recompute_cost_ms,
        historical_ro_vs_new_ro_median={k: 100 * (
            baseline["baseline"][k]["median"] / history["baseline"]["metrics"][k]["median"] - 1)
            for k in METRICS},
        paths=comparisons,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--historical", type=Path, default=Path(__file__).with_name("summary.json"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.root, args.historical)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
