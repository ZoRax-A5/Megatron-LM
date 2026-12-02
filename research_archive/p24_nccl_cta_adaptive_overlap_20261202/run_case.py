"""Run one P24 real Megatron NCCL CTA condition."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]
BENCH = WORKSPACE / "qwen3_bench"
REPO = WORKSPACE / "Megatron-LM-layerwise"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scenario", choices=("native", "replay", "ondemand"))
    parser.add_argument("cta", choices=("default", "cta8", "cta32"))
    parser.add_argument("phase", choices=("verify", "trace", "perf"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=3)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)

    config = json.loads((BENCH / "results/qwen4b_ab_20261118/model_config.json").read_text())
    opts = SimpleNamespace(
        gpus=8,
        megatron=REPO,
        seed=1234,
        iters=args.steps,
        seq_length=2048,
        micro_batch=1,
        global_batch=32,
        sequence_parallel=False,
        overlap=False,
    )
    sys.path.insert(0, str(BENCH))
    import bench

    command = bench.command(opts, config, 2, 1)
    command[command.index(str(REPO / "pretrain_gpt.py"))] = str(HERE / "entry.py")
    command += ["--overlap-grad-reduce", "--ddp-bucket-size", "40000000"]
    if args.scenario != "native":
        command += [
            "--recompute-granularity",
            "selective",
            "--recompute-layer-config",
            '{"0":["attn_qkv"],"1":["attn_qkv"],"2":["attn_qkv"]}',
        ]
    if args.scenario == "replay":
        command += [
            "--proactive-recompute",
            "--proactive-recompute-max-cached-checkpoints",
            "3",
            "--proactive-recompute-dp-bucket",
            "35",
        ]

    env = os.environ.copy()
    for key in tuple(env):
        if key.startswith("NCCL_") and any(
            part in key
            for part in ("CTAS", "NCHANNELS", "CTA_POLICY", "_ALGO", "_PROTO", "P2P_NCHANNELS")
        ):
            env.pop(key)
    env.update(
        CTA_BENCH=str(BENCH),
        QWEN_BENCH_MEGATRON=str(REPO),
        QWEN_BENCH_CASE=str(out),
        AB_CONVERTED=str(BENCH / "results/qwen4b_ab_20261118/converted"),
        P24_PHASE="timeline" if args.phase == "trace" else "perf",
        P24_SCENARIO=args.scenario,
        P24_ACTIVE_REPLAY="1" if args.scenario == "replay" else "0",
        P10_CAPTURE_STEP="2",
        P10_POC="C1",
        CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7",
        CUDA_DEVICE_MAX_CONNECTIONS="1",
        OMP_NUM_THREADS="2",
        NCCL_DEBUG="WARN",
        NVTE_ALLOW_NONDETERMINISTIC_ALGO="0",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
    )
    if args.phase == "verify":
        env["P24_EXACT"] = "1"
    if args.cta == "cta8":
        env["NCCL_MIN_CTAS"] = "8"
        env["NCCL_MAX_CTAS"] = "8"
    elif args.cta == "cta32":
        env["NCCL_MIN_CTAS"] = "32"
        env["NCCL_MAX_CTAS"] = "32"
    if args.phase == "trace":
        env["NCCL_DEBUG"] = "INFO"
        env["NCCL_DEBUG_SUBSYS"] = "TUNING,COLL"
        command = [
            "nsys",
            "profile",
            "--trace=cuda,nvtx",
            "--sample=none",
            "--cpuctxsw=none",
            "--capture-range=cudaProfilerApi",
            "--capture-range-end=none",
            "--wait=all",
            "--export=sqlite",
            "-o",
            str(out / "trace"),
            *command,
        ]
    manifest = {
        "scenario": args.scenario,
        "cta": args.cta,
        "phase": args.phase,
        "steps": args.steps,
        "command": command,
        "tracked_env": {
            key: value
            for key, value in env.items()
            if key.startswith(("NCCL_", "CUDA_", "NVTE_", "P24_", "P10_", "AB_", "QWEN_", "CTA_"))
        },
        "training_source": str(REPO),
        "training_source_commit": subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
        ).strip(),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with (out / "train.log").open("w") as log:
        subprocess.run(
            command,
            cwd=REPO,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=1200,
        )
    if args.phase == "trace":
        assert (out / "trace.sqlite").exists()
        assert (out / "trace.nsys-rep").exists()
    print(f"PASS {args.scenario} {args.cta} {args.phase} {out}", flush=True)


if __name__ == "__main__":
    main()
