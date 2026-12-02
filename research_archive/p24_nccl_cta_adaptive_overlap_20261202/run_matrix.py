"""Run the seven P24 no-profiler conditions in three interleaved rounds."""

import json
import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]
RESULTS = WORKSPACE / "qwen3_bench/results/p24_nccl_cta_adaptive_overlap_20261202"
CONDITIONS = [
    ("native", "default"),
    ("native", "cta8"),
    ("native", "cta32"),
    ("replay", "default"),
    ("replay", "cta8"),
    ("replay", "cta32"),
    ("ondemand", "default"),
]


def main():
    schedule = []
    for repeat in range(1, 4):
        rows = list(CONDITIONS)
        random.Random(2400 + repeat).shuffle(rows)
        schedule.extend((repeat, scenario, cta) for scenario, cta in rows)
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "data/performance_schedule.json").write_text(
        json.dumps([dict(repeat=r, scenario=s, cta=c) for r, s, c in schedule], indent=2) + "\n"
    )
    for repeat, scenario, cta in schedule:
        output = RESULTS / f"perf_{scenario}_{cta}_r{repeat}"
        subprocess.run(
            [
                sys.executable,
                str(HERE / "run_case.py"),
                scenario,
                cta,
                "perf",
                str(output),
                "--steps",
                "10",
            ],
            check=True,
        )
        rank_files = list(output.glob("rank[0-7].json"))
        if len(rank_files) != 8:
            raise RuntimeError(f"{output}: expected eight rank sidecars, got {len(rank_files)}")
        for path in rank_files:
            rank = json.loads(path.read_text())
            if len(rank["steps"]) != 10:
                raise RuntimeError(f"{path}: expected 10 steps")
            if scenario == "replay":
                for step in rank["steps"][5:]:
                    if step["hits"] != 3 or step["released"] != 24:
                        raise RuntimeError(f"{path}: Replay lifecycle invariant failed")
        print(f"P24_MATRIX_OK {repeat} {scenario} {cta}", flush=True)


if __name__ == "__main__":
    main()
