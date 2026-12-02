"""Copy reproducibility artifacts and hashes into the P24 research archive."""

import gzip
import hashlib
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]
RESULTS = WORKSPACE / "qwen3_bench/results/p24_nccl_cta_adaptive_overlap_20261202"
DATA = HERE / "data"
RAW = DATA / "raw"
RAW.mkdir(parents=True, exist_ok=True)


def compressed_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with (
        source.open("rb") as inp,
        gzip.open(target.with_suffix(target.suffix + ".gz"), "wb", compresslevel=6) as out,
    ):
        shutil.copyfileobj(inp, out)


def copy_run(name: str, keep_exact: bool = False) -> None:
    source = RESULTS / name
    dest = RAW / name
    dest.mkdir(parents=True, exist_ok=True)
    for filename in ("manifest.json",):
        shutil.copy2(source / filename, dest / filename)
    for filename in ("train.log",):
        compressed_copy(source / filename, dest / filename)
    for file in sorted(source.glob("rank[0-7].json")):
        compressed_copy(file, dest / file.name)
    if keep_exact:
        for file in sorted(source.glob("exact_rank[0-7].json")):
            compressed_copy(file, dest / file.name)


for scenario in ("native", "replay", "ondemand"):
    for cta in ("default",) if scenario == "ondemand" else ("default", "cta8", "cta32"):
        for repeat in (1, 2, 3):
            copy_run(f"perf_{scenario}_{cta}_r{repeat}")
for name in ("verify_native", "verify_ondemand", "verify_replay_scan"):
    copy_run(name, keep_exact=True)

for scenario in ("native", "replay"):
    for cta in ("default", "cta8", "cta32"):
        name = f"trace_{scenario}_{cta}"
        source = RESULTS / name
        dest = RAW / name
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / "manifest.json", dest / "manifest.json")
        compressed_copy(source / "train.log", dest / "train.log")
        for file in sorted(source.glob("rank[0-7].json")):
            compressed_copy(file, dest / file.name)
        for filename in ("trace_analysis.json", "kernel_pairs.json", "target_group_overlap.json"):
            shutil.copy2(source / filename, dest / filename)
        for filename in ("tasks.json", "comm.json", "nvtx_attribution.json"):
            compressed_copy(source / filename, dest / filename)
        compressed_copy(source / "nccl_kernels.json", dest / "nccl_kernels.json")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


artifacts = []
for scenario in ("native", "replay"):
    for cta in ("default", "cta8", "cta32"):
        name = f"trace_{scenario}_{cta}"
        for filename in ("trace.nsys-rep", "trace.sqlite"):
            file = RESULTS / name / filename
            artifacts.append(
                dict(
                    scenario=scenario,
                    cta=cta,
                    kind=filename,
                    server_path=str(file),
                    bytes=file.stat().st_size,
                    sha256=sha256(file),
                    generated_by=(
                        "python research_archive/p24_nccl_cta_adaptive_overlap_20261202/run_case.py "
                        f"{scenario} {cta} trace <output> --steps 3"
                    ),
                )
            )
(DATA / "trace_artifacts.json").write_text(json.dumps(artifacts, indent=2) + "\n")

failures = []
for name in ("verify_replay", "verify_replay_diag", "verify_replay_all", "verify_replay_debug"):
    source = RESULTS / name
    if source.exists():
        dest = RAW / "failed_pilots" / name
        dest.mkdir(parents=True, exist_ok=True)
        for filename in ("manifest.json", "train.log"):
            if (source / filename).exists():
                if filename == "train.log":
                    compressed_copy(source / filename, dest / filename)
                else:
                    shutil.copy2(source / filename, dest / filename)
        failures.append(
            dict(
                run=name,
                disposition="excluded from results",
                reason="first target-hook implementation only found the still-pending layer 1 checkpoint at bucket 35; layers 2/3 backward had already consumed their handles",
                archive_path=str(dest.relative_to(HERE)),
                source_log=str(source / "train.log"),
            )
        )
(DATA / "failed_pilots.json").write_text(json.dumps(failures, indent=2) + "\n")
print(f"archived formal runs, correctness evidence, six traces, {len(artifacts)} trace artifacts")
