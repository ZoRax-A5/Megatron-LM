"""Summarize P24 no-profiler runs and NSYS CTA/overlap observations."""

import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]
RESULTS = WORKSPACE / "qwen3_bench/results/p24_nccl_cta_adaptive_overlap_20261202"
DATA = HERE / "data"
DATA.mkdir(exist_ok=True)


def median(values):
    return statistics.median(values) if values else None


runs = []
for path in sorted(RESULTS.glob("perf_*_r*")):
    match = re.fullmatch(r"perf_(native|replay|ondemand)_(default|cta8|cta32)_r([1-3])", path.name)
    if not match:
        continue
    scenario, cta, repeat = match.group(1), match.group(2), int(match.group(3))
    log = (path / "train.log").read_text(errors="replace")
    step_ms = [float(x) for x in re.findall(r"elapsed time per iteration \(ms\):\s*([0-9.]+)", log)]
    if len(step_ms) != 10:
        raise RuntimeError(f"{path}: expected 10 logged steps; found {len(step_ms)}")
    rank_rows = [json.loads(file.read_text()) for file in sorted(path.glob("rank[0-7].json"))]
    if len(rank_rows) != 8 or any(len(row["steps"]) != 10 for row in rank_rows):
        raise RuntimeError(f"{path}: incomplete rank sidecars")
    steady = step_ms[5:10]
    allocated = max(step["allocated"] for row in rank_rows for step in row["steps"])
    reserved = max(step["reserved"] for row in rank_rows for step in row["steps"])
    replay_ok = None
    if scenario == "replay":
        replay_ok = all(
            step["hits"] == 3 and step["released"] == 24
            for row in rank_rows
            for step in row["steps"][5:]
        )
        if not replay_ok:
            raise RuntimeError(f"{path}: replay correctness/lifecycle gate failed")
    if "number of skipped iterations:   0" not in log or "number of nan iterations:   0" not in log:
        raise RuntimeError(f"{path}: training log reported skip or NaN")
    runs.append(
        dict(
            scenario=scenario,
            cta=cta,
            repeat=repeat,
            path=str(path),
            step_samples_ms=step_ms,
            steady_samples_ms=steady,
            steady_median_ms=median(steady),
            allocated_peak_bytes=allocated,
            reserved_peak_bytes=reserved,
            active_replay_lifecycle_pass=replay_ok,
            rank_sidecars=len(rank_rows),
        )
    )

expected = 21
if len(runs) != expected:
    raise RuntimeError(f"expected {expected} formal runs, got {len(runs)}")

summary = {}
for key in sorted({(row["scenario"], row["cta"]) for row in runs}):
    selected = [row for row in runs if (row["scenario"], row["cta"]) == key]
    samples = [row["steady_median_ms"] for row in sorted(selected, key=lambda row: row["repeat"])]
    summary[f"{key[0]}:{key[1]}"] = dict(
        n_runs=len(selected),
        run_medians_ms=samples,
        mean_ms=statistics.mean(samples),
        sd_ms=statistics.stdev(samples),
        median_ms=median(samples),
        range_ms=[min(samples), max(samples)],
        allocated_peak_gib=[row["allocated_peak_bytes"] / 2**30 for row in selected],
        reserved_peak_gib=[row["reserved_peak_bytes"] / 2**30 for row in selected],
    )
for scenario in ("native", "replay"):
    base = summary[f"{scenario}:default"]["median_ms"]
    for cta in ("cta8", "cta32"):
        value = summary[f"{scenario}:{cta}"]["median_ms"]
        summary[f"{scenario}:{cta}"]["relative_change_pct_vs_default"] = (value / base - 1) * 100
        paired = []
        for repeat in (1, 2, 3):
            left = next(
                x["steady_median_ms"]
                for x in runs
                if x["scenario"] == scenario and x["cta"] == "default" and x["repeat"] == repeat
            )
            right = next(
                x["steady_median_ms"]
                for x in runs
                if x["scenario"] == scenario and x["cta"] == cta and x["repeat"] == repeat
            )
            paired.append((right / left - 1) * 100)
        summary[f"{scenario}:{cta}"]["paired_change_pct"] = paired
        summary[f"{scenario}:{cta}"]["paired_median_change_pct"] = median(paired)

ondemand = summary["ondemand:default"]["median_ms"]
active = summary["replay:default"]["median_ms"]
summary["replay:default"]["relative_change_pct_vs_ondemand_default"] = (active / ondemand - 1) * 100
summary["replay:default"]["round_change_pct_vs_ondemand_default"] = [
    (
        next(
            x["steady_median_ms"]
            for x in runs
            if x["scenario"] == "replay" and x["cta"] == "default" and x["repeat"] == repeat
        )
        / next(
            x["steady_median_ms"]
            for x in runs
            if x["scenario"] == "ondemand" and x["cta"] == "default" and x["repeat"] == repeat
        )
        - 1
    )
    * 100
    for repeat in (1, 2, 3)
]

# Correctness digests cover every rank, step, gradient-shard element and
# parameter element in the designated deterministic verification runs.
exact = {}
for mode in ("verify_native", "verify_ondemand", "verify_replay_scan"):
    exact[mode] = {}
    for file in sorted((RESULTS / mode).glob("exact_rank[0-7].json")):
        rank = file.stem.replace("exact_rank", "")
        exact[mode][rank] = json.loads(file.read_text())
    if len(exact[mode]) != 8:
        raise RuntimeError(f"{mode}: expected exact hashes for all 8 ranks")
correctness = {}
reference = exact["verify_native"]
for mode in ("verify_ondemand", "verify_replay_scan"):
    comparisons = []
    for rank in sorted(reference):
        if len(reference[rank]) != len(exact[mode][rank]):
            raise RuntimeError(f"{mode} rank {rank}: step count mismatch")
        for native_row, candidate_row in zip(reference[rank], exact[mode][rank]):
            comparisons.append(
                dict(
                    loss_equal=native_row["loss"] == candidate_row["loss"],
                    reduced_gradients_equal=(
                        native_row["reduced_gradients"]["sha256"]
                        == candidate_row["reduced_gradients"]["sha256"]
                    ),
                    parameters_equal=(
                        native_row["parameters"]["sha256"] == candidate_row["parameters"]["sha256"]
                    ),
                )
            )
    if not all(all(row.values()) for row in comparisons):
        raise RuntimeError(f"{mode}: deterministic correctness comparison failed")
    correctness[mode] = dict(
        rank_count=8,
        rank_steps=len(comparisons),
        exact_loss_equal=all(row["loss_equal"] for row in comparisons),
        exact_gradient_shard_sha256_equal=all(
            row["reduced_gradients_equal"] for row in comparisons
        ),
        exact_parameter_sha256_equal=all(row["parameters_equal"] for row in comparisons),
    )
memory = {}
for mode in ("verify_native", "verify_ondemand", "verify_replay_scan"):
    rank_values = [
        json.loads(file.read_text())["steps"][-1]["allocated"]
        for file in sorted((RESULTS / mode).glob("rank[0-7].json"))
    ]
    memory[mode] = dict(
        max_rank_peak_allocated_gib=max(rank_values) / 2**30,
        mean_rank_peak_allocated_gib=statistics.mean(rank_values) / 2**30,
    )
memory["active_vs_native_saved_mib"] = (
    memory["verify_native"]["max_rank_peak_allocated_gib"]
    - memory["verify_replay_scan"]["max_rank_peak_allocated_gib"]
) * 1024
memory["active_vs_ondemand_max_rank_delta_mib"] = (
    memory["verify_replay_scan"]["max_rank_peak_allocated_gib"]
    - memory["verify_ondemand"]["max_rank_peak_allocated_gib"]
) * 1024

(DATA / "formal_runs.json").write_text(json.dumps(runs, indent=2) + "\n")
(DATA / "performance_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
(DATA / "correctness_summary.json").write_text(json.dumps(correctness, indent=2) + "\n")
(DATA / "memory_summary.json").write_text(json.dumps(memory, indent=2) + "\n")

trace_summary = {}
for scenario in ("native", "replay"):
    for cta in ("default", "cta8", "cta32"):
        path = RESULTS / f"trace_{scenario}_{cta}"
        if not path.exists():
            raise RuntimeError(f"missing trace diagnostics: {path}")
        kernels = json.loads((path / "nccl_kernels.json").read_text())
        counts = Counter((row["operation"], row["cta_count"]) for row in kernels)
        by_rank = json.loads((path / "kernel_pairs.json").read_text())
        rank_summaries = json.loads((path / "trace_analysis.json").read_text())
        target_tasks = [
            row
            for row in json.loads((path / "tasks.json").read_text())
            if row["stage"] == "prefetch"
        ]
        target_group = json.loads((path / "target_group_overlap.json").read_text())
        rank0_sidecar = json.loads((path / "rank0.json").read_text())["steps"][1]
        group0_sync = next(row for row in rank0_sidecar["sync"] if row["group"] == 0)
        group0_rs = rank0_sidecar["reduce_scatter"][0]
        trace_summary[f"{scenario}:{cta}"] = dict(
            nccl_kernel_count=len(kernels),
            cta_frequency={f"{op}:{n}": count for (op, n), count in sorted(counts.items())},
            nccl_gemm_kernel_pairs=by_rank,
            rank_native_rs_gemm_intersection_ms={
                str(row["rank"]): row["dp_native_compute_intersect_ms"] for row in rank_summaries
            },
            rank_active_replay_rs_intersection_ms={
                str(row["rank"]): row["dp_replay_intersect_ms"] for row in rank_summaries
            },
            replay_target_task_count=len(target_tasks),
            replay_target_overlap_ranks=sorted(
                {row["rank"] for row in target_tasks if row["dp_actual_ms"] > 0}
            ),
            replay_target_overlap_ms_by_rank={
                str(rank): sum(row["dp_actual_ms"] for row in target_tasks if row["rank"] == rank)
                for rank in range(8)
            },
            target_group0=dict(
                bucket_numel=group0_sync["bucket_numel"],
                bucket_dtype=group0_sync["bucket_dtype"],
                rs_tensor_numel=group0_rs["tensor_numel"],
                rs_tensor_bytes=group0_rs["tensor_bytes"],
                rank_intersections=target_group,
                overlap_ranks=[
                    row["rank"] for row in target_group if row["overlapping_kernel_pairs"] > 0
                ],
                overlap_union_ms_by_rank={
                    str(row["rank"]): row["replay_gemm_rs_intersection_union_ms"]
                    for row in target_group
                },
            ),
        )
(DATA / "trace_matrix_summary.json").write_text(json.dumps(trace_summary, indent=2) + "\n")
print(f"summarized {len(runs)} formal runs and six traces")
