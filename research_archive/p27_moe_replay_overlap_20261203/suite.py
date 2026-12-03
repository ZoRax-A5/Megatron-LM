"""Run correctness, diagnostics, then three independent blocked performance rounds."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from compare import compare

HERE = Path(__file__).resolve().parent
CASES = ["baseline", "ag", "rs", "ar", "dispatch", "combine", "p2p"]
ORDER = [
    ["baseline", "ag", "rs", "ar", "dispatch", "combine", "p2p"],
    ["combine", "dispatch", "ar", "p2p", "rs", "ag", "baseline"],
    ["rs", "p2p", "combine", "baseline", "ag", "dispatch", "ar"],
]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path)
parser.add_argument("--verify-steps", type=int, default=3)
parser.add_argument("--warmup", type=int, default=5)
parser.add_argument("--steps", type=int, default=12)
parser.add_argument("--inventory", type=Path, required=True)
args = parser.parse_args()
args.root.mkdir(exist_ok=True, parents=True)
inventory = json.loads(args.inventory.read_text())
if not inventory["complete"] or not all(inventory["sites"].get(c, 0) for c in CASES[1:]):
    raise SystemExit("The NSYS inventory did not confirm all six native paths.")
status = {}

def save_status():
    (args.root / "status.json").write_text(json.dumps(status, indent=2) + "\n")


def launch(mode, case, folder, warmup, steps):
    if (folder / "exit.json").exists():
        return json.loads((folder / "exit.json").read_text())["returncode"]
    print(f"{mode} {case} -> {folder}", flush=True)
    return subprocess.run([sys.executable, str(HERE / "run.py"), mode, case,
                           str(folder), "--warmup", str(warmup), "--steps", str(steps)]).returncode


base = args.root / "verify" / "baseline"
if launch("verify", "baseline", base, 0, args.verify_steps):
    raise SystemExit("Baseline correctness run failed.")
approved = {"baseline"}
for case in CASES[1:]:
    directory = args.root / "verify" / case
    rc = launch("verify", case, directory, 0, args.verify_steps)
    outcome = dict(passed=False, returncode=rc) if rc else compare(base, directory)
    (directory / "comparison.json").write_text(json.dumps(outcome, indent=2) + "\n")
    status[case] = {"correctness": outcome["passed"], "trace": None, "performance": []}
    if outcome["passed"]:
        approved.add(case)
    save_status()
    print(f"verify {case} passed={outcome['passed']}", flush=True)

status["baseline"] = {"correctness": True, "trace": True, "performance": []}
for case in CASES[1:]:
    if case in approved:
        folder = args.root / "trace" / case
        status[case]["trace"] = launch("trace", case, folder, 1, 2) == 0
        save_status()

for index, order in enumerate(ORDER, start=1):
    for case in order:
        if case in approved:
            folder = args.root / "perf" / f"r{index}" / case
            status[case]["performance"].append(launch("perf", case, folder, args.warmup, args.steps))
            save_status()
