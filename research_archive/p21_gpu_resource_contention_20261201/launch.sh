#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mode=$1
root=$(realpath -m "$2")
matrix=$3
repeat=$4
shift 4
gpus=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
IFS=, read -ra devices <<< "$gpus"
export CUDA_VISIBLE_DEVICES="$gpus" OMP_NUM_THREADS=1 CUDA_DEVICE_MAX_CONNECTIONS=8
export NCCL_DEBUG=WARN
dest="$root/$matrix-$mode-$repeat"
mkdir -p "$dest"
cmd=(torchrun --standalone --nproc-per-node="${#devices[@]}" benchmark.py --matrix "$matrix" --repeat "$repeat" --output "$dest")
if [[ "$mode" == trace ]]; then
    export NCCL_DEBUG=TRACE NCCL_DEBUG_SUBSYS=INIT,GRAPH,TUNING,COLL,P2P
    env | sort | awk '/^(NCCL_|CUDA_VISIBLE_DEVICES=|CUDA_DEVICE_MAX_CONNECTIONS=|TORCH_NCCL_|OMP_NUM_THREADS=)/' > "$dest/env.txt"
    timeout --kill-after=15s 240s nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --cuda-graph-trace=node \
        --force-overwrite=true --output="$dest/kernels" "${cmd[@]}" --trace --samples 5 "$@" > "$dest/run.log" 2>&1
    nsys export --type=sqlite --output="$dest/kernels.sqlite" --force-overwrite=true "$dest/kernels.nsys-rep" >> "$dest/run.log" 2>&1
elif [[ "$mode" == perf ]]; then
    env | sort | awk '/^(NCCL_|CUDA_VISIBLE_DEVICES=|CUDA_DEVICE_MAX_CONNECTIONS=|TORCH_NCCL_|OMP_NUM_THREADS=)/' > "$dest/env.txt"
    timeout --kill-after=15s 240s "${cmd[@]}" "$@" > "$dest/run.log" 2>&1
else
    exit 2
fi
