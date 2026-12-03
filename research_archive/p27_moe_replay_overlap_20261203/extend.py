"""Add a matched performance launch for cases near the observed between-launch noise."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from summarize import CASES, summarize

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path)
args = parser.parse_args()
results = summarize(args.root)
selected = [case for case in reversed(CASES[1:]) if results[case]["near_noise"]]
summary = dict(selected=selected, reason="median paired absolute delta <= max(1 percentage point, paired SD)",
               launch_status={})
report = args.root / "extension.json"
report.write_text(json.dumps(summary, indent=2) + "\n")
if selected:
    for case in [*selected[:1], "baseline", *selected[1:]]:
        out = args.root / "perf" / "r4" / case
        print(f"Repeat near noise: {case}", flush=True)
        status = subprocess.run([sys.executable, str(HERE / "run.py"), "perf", case, str(out),
                                 "--warmup", "5", "--steps", "12"])
        summary["launch_status"][case] = status.returncode
        report.write_text(json.dumps(summary, indent=2) + "\n")
