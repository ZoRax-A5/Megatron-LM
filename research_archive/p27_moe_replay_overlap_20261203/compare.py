"""Audit complete rank/step digests and the fixed FC1 workload."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

WORLD = 8


def load_run(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    steps = manifest["warmup"] + manifest["steps"]
    if json.loads((folder / "exit.json").read_text())["returncode"] != 0:
        raise ValueError(f"{folder} failed to complete")
    ranks = {}
    for rank in range(WORLD):
        if not (folder / f"complete.rank{rank}").exists():
            raise ValueError(f"Missing completion marker for rank {rank} in {folder}")
        sidecar = folder / f"rank{rank}.jsonl"
        if sidecar.is_file():
            with sidecar.open() as stream:
                rows = [json.loads(line) for line in stream]
        else:
            with gzip.open(sidecar.with_suffix(".jsonl.gz"), "rt") as stream:
                rows = [json.loads(line) for line in stream]
        if [row["step"] for row in rows] != list(range(steps)):
            raise ValueError(f"Incomplete step sequence on rank {rank} in {folder}")
        ranks[rank] = rows
    return manifest, ranks


def compare(baseline, active):
    a, b = load_run(baseline), load_run(active)
    if a[0]["steps"] != b[0]["steps"] or a[0]["warmup"] != b[0]["warmup"]:
        raise ValueError("Different training schedules")
    native = b[0]["case"] == "bl"
    errors, counts, totals = [], Counter(), Counter()
    for rank, base_steps in a[1].items():
        for left, right in zip(base_steps, b[1][rank], strict=True):
            step = left["step"]

            def check(condition, message):
                if not condition:
                    errors.append([rank, step, message])

            check(left["stage"] == right["stage"], "pipeline stage")
            check(left["pipeline_loss"] == right["pipeline_loss"], "pipeline loss")
            check(left["loss"] == right["loss"], "reported loss")
            check(not left["skipped"] and not right["skipped"], "skipped optimizer")
            check(left["windows"] == right["windows"], "native window counts")
            if native:
                check(not right["jobs"], "BL must have zero FC1 replay")
            else:
                check([job[:4] for job in left["jobs"]] == [job[:4] for job in right["jobs"]],
                      "FC1 layer/microbatch/tokens/FLOPs")
            check(all(job[4] == "ondemand" for job in left["jobs"]), "baseline timing")
            for layer, mb, tokens, flops, style, window in right["jobs"]:
                counts[f"{right['stage']}/{style}"] += 1
                totals[f"{right['stage']}/{style}"] += flops
                check((style == "ondemand" and window is None) or
                      (style == "early" and window.split(":")[0] == b[0]["case"]),
                      f"Replay target {layer}/{mb}")

            def digest(field, expected, actual):
                check(expected is not None and actual is not None and expected == actual
                      and expected["finite"] and actual["finite"] and expected["elements"] > 0, field)

            fields = ["gradients", "updated", "master"]
            if not step:
                fields.append("initial")
            for field in fields:
                digest(field, left.get(field), right.get(field))
            check(left["observed"].keys() == right["observed"].keys(), "observation sections")
            check({"inputs", "router", "dispatch_preprocess", "token_dispatch", "dispatch_postprocess",
                   "combine_preprocess", "token_combine", "combine_postprocess", "ep_splits"}
                  <= left["observed"].keys(), "MoE observation coverage")
            for field, expected in left["observed"].items():
                if field == "ep_splits":
                    check(expected == right["observed"].get(field), field)
                else:
                    digest(field, expected, right["observed"].get(field))
    return dict(passed=not errors, mismatch_count=len(errors), examples=errors[:50],
                paired_rank_steps=WORLD * len(a[1][0]), jobs=dict(counts), flops=dict(totals))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("active", type=Path)
    args = parser.parse_args()
    result = compare(args.baseline, args.active)
    print(json.dumps(result, indent=2))
    raise SystemExit(not result["passed"])
