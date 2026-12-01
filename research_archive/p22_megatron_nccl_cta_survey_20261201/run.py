"""Run one warm-up and three annotated native Megatron training steps."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("dense", "moe", "pp2"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    repo = HERE.parents[1]
    bench = repo.parent / "qwen3_bench"
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    for key in tuple(env):
        if key.startswith("NCCL_") and any(
            word in key for word in ("CTAS", "NCHANNELS", "CTA_POLICY", "_ALGO", "_PROTO", "P2P_NCHANNELS")
        ):
            env.pop(key)
    env.pop("AB_CONVERTED", None)
    env.update(
        CTA_REPO=str(repo),
        CTA_BENCH=str(bench),
        PYTHONPATH=str(repo),
        CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7",
        CUDA_DEVICE_MAX_CONNECTIONS="2" if args.model == "moe" else "1",
        NCCL_DEBUG="TRACE",
        NCCL_DEBUG_SUBSYS="TUNING,COLL,P2P,ENV",
        NCCL_DEBUG_FILE=str(output / "nccl.%h.%p.log"),
        OMP_NUM_THREADS="2",
        NVTE_ALLOW_NONDETERMINISTIC_ALGO="0",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
    )
    if args.model == "dense":
        env["AB_CONVERTED"] = str(bench / "results/qwen4b_ab_20261118/converted")
        env["QWEN_BENCH_CASE"] = str(output)
    flags = json.loads((HERE / "configs.json").read_text())[args.model]
    cmd = [
        "nsys",
        "profile",
        "--trace=cuda,nvtx",
        "--sample=none",
        "--cpuctxsw=none",
        "--cuda-event-trace=false",
        "--capture-range=cudaProfilerApi",
        "--capture-range-end=none",
        "--output",
        str(output / "trace"),
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node=8",
        str(HERE / "entry.py"),
        *flags,
        "--profile",
        "--profile-step-start",
        "1",
        "--profile-step-end",
        "4",
        "--profile-ranks",
        *map(str, range(8)),
    ]
    selected = {k: v for k, v in env.items() if k.startswith(("NCCL_", "CUDA_", "CTA_", "NVTE_", "AB_"))}
    (output / "manifest.json").write_text(json.dumps(dict(command=cmd, env=selected), indent=2) + "\n")
    with (output / "train.log").open("w") as log:
        subprocess.run(cmd, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=420)
    subprocess.run(
        ["nsys", "export", "--type=sqlite", "--output", str(output / "trace.sqlite"), str(output / "trace.nsys-rep")],
        check=True,
        stdout=subprocess.DEVNULL,
    )


if __name__ == "__main__":
    main()
