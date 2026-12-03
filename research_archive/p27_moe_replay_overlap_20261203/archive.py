"""Package the small evidence files for Git and inventory local NSYS binaries."""

import argparse
import gzip
import hashlib
import json
import shutil
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("raw", type=Path)
parser.add_argument("out", type=Path)
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
direct = {"comparison.json", "manifest.json", "exit.json", "overlap.json", "status.json",
          "extension.json", "gpu_before.csv", "gpu_after.csv"}
compressed = {"train.log", "intervals.json"}
traces = []
for source in sorted(args.raw.rglob("*")):
    if not source.is_file():
        continue
    relative = source.relative_to(args.raw)
    destination = args.out / relative
    if source.suffix in {".nsys-rep", ".sqlite"}:
        with source.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        traces.append(dict(path=str(source), absolute_path=str(source.resolve()),
                           bytes=source.stat().st_size, sha256=digest))
    elif source.name in direct or source.name.startswith("complete.rank"):
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    elif source.name in compressed or source.match("rank*.jsonl"):
        destination.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as reader, destination.with_suffix(destination.suffix + ".gz").open("wb") as writer:
            with gzip.GzipFile(filename="", mode="wb", fileobj=writer, mtime=0) as payload:
                shutil.copyfileobj(reader, payload)
(args.out / "trace_manifest.json").write_text(json.dumps(traces, indent=2) + "\n")
