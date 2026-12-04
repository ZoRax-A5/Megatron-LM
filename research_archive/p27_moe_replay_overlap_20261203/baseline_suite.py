"""Measure native BL and matched RO, with one same-block CO check per path."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from compare import compare

HERE = Path(__file__).resolve().parent
ORDERS = (
    ("bl", "ag", "baseline", "rs"),
    ("baseline", "ar", "bl", "dispatch"),
    ("bl", "combine", "baseline", "p2p"),
    ("baseline", "bl"),
)


def run(mode, case, out, warmup, steps):
    status = out / "exit.json"
    if status.exists():
        return json.loads(status.read_text())["returncode"]
    command = [sys.executable, str(HERE / "run.py"), mode, case, str(out),
               "--warmup", str(warmup), "--steps", str(steps)]
    print(f"{mode} {case} -> {out}", flush=True)
    return subprocess.run(command).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--reference", type=Path, required=True, help="Original P27 runs/main")
    args = parser.parse_args()
    out, reference = args.out, args.reference
    native = out / "verify" / "bl"
    if run("verify", "bl", native, 0, 3):
        raise SystemExit("Native BL verification failed")
    result = compare(reference / "verify" / "baseline", native)
    (native / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    if not result["passed"]:
        raise SystemExit(f"BL numerical gate failed: {result['examples'][:5]}")
    print(f"BL vs RO exact on {result['paired_rank_steps']} rank-steps", flush=True)
    for index, order in enumerate(ORDERS, 1):
        for case in order:
            folder = out / "perf" / f"r{index}" / case
            if run("perf", case, folder, 5, 12):
                raise SystemExit(f"Performance run failed at {folder}; preserve it before retrying")


if __name__ == "__main__":
    main()
