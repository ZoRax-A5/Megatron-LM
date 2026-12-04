"""Launch one P27 job on the fixed 32-layer MoE configuration."""

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("mode", choices=("preflight", "verify", "trace", "perf"))
parser.add_argument("case", choices=("bl", "baseline", "ag", "rs", "ar", "dispatch", "combine", "p2p"))
parser.add_argument("out", type=Path)
parser.add_argument("--warmup", type=int, default=0)
parser.add_argument("--steps", type=int, default=3, help="Measured steps after warmup")
parser.add_argument("--no-sp", action="store_true")
args = parser.parse_args()
out = args.out.resolve()
out.mkdir(parents=True, exist_ok=False)
settings = dict(
    P27_CASE=args.case, P27_MODE=args.mode, P27_OUT=str(out), P27_WARMUP=str(args.warmup),
    P27_STEPS=str(args.steps), CUDA_DEVICE_MAX_CONNECTIONS="1", NCCL_DEBUG="WARN",
    NVTE_ALLOW_NONDETERMINISTIC_ALGO="0", CUBLAS_WORKSPACE_CONFIG=":4096:8",
    OMP_NUM_THREADS="2", PYTHONPATH=str(REPO),
)
env = {key: val for key, val in os.environ.items() if not key.startswith("NCCL_")}
env.update(settings)
target = REPO / "pretrain_gpt.py" if args.mode == "preflight" else HERE / "entry.py"
command = [
    sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=8",
    str(target), "--tensor-model-parallel-size", "2", "--pipeline-model-parallel-size", "2",
    "--expert-model-parallel-size", "2", "--expert-tensor-parallel-size", "1",
    "--num-layers", "32", "--hidden-size", "512", "--ffn-hidden-size", "2048",
    "--num-attention-heads", "8", "--seq-length", "2048", "--max-position-embeddings", "2048",
    "--micro-batch-size", "1", "--global-batch-size", "8",
    "--train-iters", str(args.warmup + args.steps), "--lr-decay-iters", "32",
    "--eval-interval", "1000", "--eval-iters", "0", "--lr", "0.0001", "--min-lr", "0.00001",
    "--lr-decay-style", "cosine", "--log-interval", "1", "--num-experts", "8",
    "--moe-router-topk", "2", "--moe-token-dispatcher-type", "alltoall", "--moe-grouped-gemm",
    "--disable-bias-linear", "--mock-data", "--tokenizer-type", "NullTokenizer",
    "--vocab-size", "1024", "--bf16", "--seed", "42", "--use-distributed-optimizer",
    "--overlap-grad-reduce",
    "--overlap-param-gather", "--ddp-bucket-size", "2000000", "--distributed-timeout-minutes", "3",
]
if args.case != "bl":
    index = command.index("--use-distributed-optimizer")
    command[index:index] = ["--recompute-granularity", "selective", "--recompute-modules", "moe_fc1"]
if not args.no_sp:
    command.append("--sequence-parallel")
if args.mode == "trace":
    command = [
        "nsys", "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
        "--capture-range=cudaProfilerApi", "--capture-range-end=none", "--wait=all",
        "--export=sqlite", "-o", str(out / "trace"), *command,
    ]
(out / "manifest.json").write_text(json.dumps(dict(
    mode=args.mode, case=args.case, warmup=args.warmup, steps=args.steps,
    sp=not args.no_sp, argv=command, command=shlex.join(command), env=settings,
    source_commit=(HERE / "base_commit.txt").read_text().strip(),
    entry_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
), indent=2) + "\n")


def telemetry(phase):
    command = ["nvidia-smi", "--query-gpu=index,temperature.gpu,pstate,clocks.sm,clocks.mem,power.draw",
               "--format=csv"]
    with (out / f"gpu_{phase}.csv").open("w") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)


if args.mode == "perf":
    telemetry("before")
with (out / "train.log").open("w") as log:
    result = subprocess.run(["timeout", "--kill-after=20s", "20m", *command],
                            cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
if args.mode == "perf":
    telemetry("after")
(out / "exit.json").write_text(json.dumps({"returncode": result.returncode}) + "\n")
sys.exit(result.returncode)
