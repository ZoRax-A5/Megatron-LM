"""Summarize no-profiler run records and one NSYS trace per CTA condition."""

import json
import re
import sqlite3
import statistics
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = Path(
    "/mnt/si002365wekc/zwx/code/recom/qwen3_bench/results/p23_nccl_cta_replay_training_20261201"
)


def median_range(values: list[float]) -> dict[str, float]:
    return {"median": statistics.median(values), "min": min(values), "max": max(values)}


def perf(condition: str) -> list[dict[str, object]]:
    result = []
    for repeat in range(1, 4):
        case = RAW / f"perf_{condition}_r{repeat}"
        text = (case / "train.log").read_text()
        times = [
            float(value)
            for value in re.findall(r"elapsed time per iteration \(ms\): ([\d.]+)", text)
        ]
        if len(times) != 10:
            raise RuntimeError((case, len(times)))
        ranks = [json.loads((case / f"rank{rank}.json").read_text()) for rank in range(8)]
        if any(len(row["steps"]) != 10 for row in ranks):
            raise RuntimeError(f"step count mismatch in {case}")
        steady = times[5:]
        target_sizes = []
        target_replay = []
        correct = True
        losses = []
        for rank, row in enumerate(ranks):
            for step in row["steps"]:
                correct &= step["qkv_calls"] == 312
                correct &= len(step["reduce_scatter"]) == 37
                expected_hit = int(step["iteration"] > 0)
                correct &= step["released"] == 1 and step["hits"] == expected_hit
                correct &= step["trigger_count"] == expected_hit
                correct &= all(sync["async_enabled"] for sync in step["sync"])
                correct &= step["losses"] is not None
            step = row["steps"][-1]
            sync = next(x for x in step["sync"] if x["group"] == 35)
            rs = step["reduce_scatter"][35]
            target_sizes.append(
                {
                    "rank": rank,
                    "bucket_numel": sync["bucket_numel"],
                    "bucket_dtype": sync["bucket_dtype"],
                    "rs_tensor_numel": rs["tensor_numel"],
                    "rs_tensor_bytes": rs["tensor_bytes"],
                    "rs_tensor_dtype": rs["tensor_dtype"],
                }
            )
            losses.append([x["losses"] for x in row["steps"]])
        if not correct:
            raise RuntimeError(f"sidecar invariants failed in {case}")
        result.append(
            {
                "repeat": repeat,
                "step_ms": median_range(steady),
                "steady_step_samples_ms": steady,
                "step_samples_ms_all": times,
                "all_rank_invariants_pass": correct,
                "rank0_last_step_target_bucket": target_sizes[0],
                "target_bucket_sizes_all_ranks": target_sizes,
                "losses_by_rank_step": losses,
            }
        )
    return result


def trace(condition: str) -> dict[str, object]:
    case = RAW / f"trace_{condition}"
    conn = sqlite3.connect(case / "trace.sqlite")
    kernels = {}
    for row in conn.execute(
        """select globalPid, correlationId, start, end, gridX, gridY, gridZ,
                  blockX, blockY, blockZ, shortName from CUPTI_ACTIVITY_KIND_KERNEL"""
    ):
        pid, corr, start, end, gx, gy, gz, bx, by, bz, name_id = row
        kernels[(pid >> 24, corr, start, end)] = {
            "start": start,
            "end": end,
            "grid": [gx, gy, gz],
            "block": [bx, by, bz],
            "cta": gx * gy * gz,
            "name": conn.execute("select value from StringIds where id=?", (name_id,)).fetchone()[
                0
            ],
        }
    attribution = json.loads((case / "nvtx_attribution.json").read_text())
    target_rows = []
    op_ctas = defaultdict(Counter)
    op_counts = Counter()
    op_examples = {}
    for rank_str, events in attribution.items():
        rank = int(rank_str)
        group = next(e for e in events if e["kind"] == "grad_sync" and e.get("group") == 35)
        replay = next(
            e
            for e in events
            if e["kind"] == "prefetch" and e.get("layer") == 1 and e.get("stage") == ["prefetch", 7]
        )
        rs_kernels = [k for k in group["kernels"] if "ReduceScatter" in k["name"]]
        gemm_kernels = [k for k in replay["kernels"] if "gemm" in k["name"].lower()]
        if len(rs_kernels) != 1 or len(gemm_kernels) != 1:
            raise RuntimeError((condition, rank, rs_kernels, gemm_kernels))
        rs = kernels[
            (
                rs_kernels[0]["pid"],
                rs_kernels[0]["correlation"],
                rs_kernels[0]["start"],
                rs_kernels[0]["end"],
            )
        ]
        gemm = kernels[
            (
                gemm_kernels[0]["pid"],
                gemm_kernels[0]["correlation"],
                gemm_kernels[0]["start"],
                gemm_kernels[0]["end"],
            )
        ]
        overlap_ns = max(0, min(rs["end"], gemm["end"]) - max(rs["start"], gemm["start"]))
        finish = next(e for e in events if e["kind"] == "grad_finish" and e.get("group") == 35)
        target_rows.append(
            {
                "rank": rank,
                "rs": {**rs, "duration_us": (rs["end"] - rs["start"]) / 1000},
                "gemm": {**gemm, "duration_us": (gemm["end"] - gemm["start"]) / 1000},
                "replay_prefetch_kernel_duration_us": sum(
                    (k["end"] - k["start"]) / 1000
                    for k in replay["kernels"]
                    if "nccl" not in k["name"].lower()
                ),
                "overlap_us": overlap_ns / 1000,
                "gradient_sync_group35_bucket_numel": None,
                "finish_api_wall_us": (finish["cpu_end"] - finish["cpu_start"]) / 1000,
            }
        )
        # Count distinct kernels under the captured step ranges, not nested NVTX duplicates.
        step = next(e for e in events if e["kind"] == "step")
        seen = set()
        for k in step["kernels"]:
            name = k["name"].lower()
            if "nccl" not in name:
                continue
            identity = (k["pid"], k["correlation"], k["start"], k["end"])
            if identity in seen:
                continue
            seen.add(identity)
            op = next(
                (
                    key
                    for key in (
                        "allgather",
                        "reducescatter",
                        "allreduce",
                        "alltoall",
                        "sendrecv",
                        "broadcast",
                    )
                    if key in name.replace("_", "")
                ),
                "unclassified",
            )
            info = kernels[identity]
            op_ctas[op][info["cta"]] += 1
            op_counts[op] += 1
            op_examples.setdefault(op, {"kernel": info["name"], "block": info["block"]})
    starts = [row["rs"]["start"] for row in target_rows]
    ends = [row["rs"]["end"] for row in target_rows]
    target_ctas = Counter(row["rs"]["cta"] for row in target_rows)
    conn.close()
    return {
        "condition": condition,
        "target_group": 35,
        "target_rank_rows": target_rows,
        "rank_local_rs_kernel_us": median_range([x["rs"]["duration_us"] for x in target_rows]),
        "rank_local_gemm_kernel_us": median_range([x["gemm"]["duration_us"] for x in target_rows]),
        "rank_local_overlap_us": median_range([x["overlap_us"] for x in target_rows]),
        "target_rs_cta_distribution": dict(sorted(target_ctas.items())),
        "ranks_with_actual_rs_gemm_overlap": sum(x["overlap_us"] > 0 for x in target_rows),
        "cross_rank_rs_kernel_envelope_us": (max(ends) - min(starts)) / 1000,
        "all_captured_step_nccl_cta_counts": {
            op: {
                "kernel_count": op_counts[op],
                "cta_distribution": dict(sorted(counts.items())),
                "example": op_examples[op],
            }
            for op, counts in sorted(op_ctas.items())
        },
    }


def main() -> None:
    default_perf = perf("default")
    cap8_perf = perf("cap8")
    pairs = []
    for a, b in zip(default_perf, cap8_perf):
        d = a["step_ms"]["median"] - b["step_ms"]["median"]
        pairs.append(
            {
                "repeat": a["repeat"],
                "default_minus_cap8_ms": d,
                "cap8_change_pct": 100 * d / a["step_ms"]["median"],
            }
        )
    all_losses_equal = all(
        default_perf[index]["losses_by_rank_step"] == cap8_perf[index]["losses_by_rank_step"]
        for index in range(3)
    )
    step_summaries = {}
    for condition, rows in (("default", default_perf), ("cap8", cap8_perf)):
        values = [row["step_ms"]["median"] for row in rows]
        step_summaries[condition] = {
            "median_of_run_medians_ms": statistics.median(values),
            "mean_of_run_medians_ms": statistics.mean(values),
            "sample_sd_ms": statistics.stdev(values),
            "min_ms": min(values),
            "max_ms": max(values),
        }
    data = {
        "performance": {
            "default": default_perf,
            "cap8": cap8_perf,
            "paired": pairs,
            "step_summary": step_summaries,
            "paired_loss_logs_equal": all_losses_equal,
        },
        "trace": {"default": trace("default"), "cap8": trace("cap8")},
    }
    (HERE / "data/summary.json").write_text(json.dumps(data, indent=2) + "\n")
    for cond in ("default", "cap8"):
        print(cond, "step medians", [x["step_ms"]["median"] for x in data["performance"][cond]])
        print(
            cond,
            "trace rs/gemm/overlap",
            data["trace"][cond]["rank_local_rs_kernel_us"],
            data["trace"][cond]["rank_local_gemm_kernel_us"],
            data["trace"][cond]["rank_local_overlap_us"],
        )
        print(
            cond,
            "CTA",
            {
                op: row["cta_distribution"]
                for op, row in data["trace"][cond]["all_captured_step_nccl_cta_counts"].items()
            },
        )
    print("paired", pairs)


if __name__ == "__main__":
    main()
