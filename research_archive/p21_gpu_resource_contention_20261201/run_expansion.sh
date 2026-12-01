#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=$(realpath "$1")
shift
run_matrix() {
    local matrix=$1
    local sqlite="$root/$matrix-trace-0/kernels.sqlite"
    local ranks=8
    if [[ "$matrix" == scale4 ]]; then ranks=4; fi
    if [[ ! -s "$sqlite" ]]; then
        ./launch.sh trace "$root" "$matrix" 0 || return
    fi
    python trace.py "$sqlite" "data/${matrix}_trace0.json" || return
    for repeat in {0..4}; do
        dest="$root/$matrix-perf-$repeat"
        if [[ -s "$dest/rank$((ranks - 1)).json.gz" ]]; then
            continue
        fi
        ./launch.sh perf "$root" "$matrix" "$repeat" || return
    done
}
mkdir -p data
nvidia-smi --query-gpu=timestamp,index,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu,memory.used --format=csv -l 1 > "$root/telemetry_expansion.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
if (($# == 0)); then set -- protocol algorithm ctacap expand scale4 counter small; fi
for stage in "$@"; do
    case "$stage" in
        protocol) NCCL_PROTO=reducescatter:Simple run_matrix protocol || printf 'FAILED %s\n' "$stage" ;;
        algorithm) NCCL_ALGO=allreduce:Tree NCCL_PROTO=allreduce:LL run_matrix algorithm || printf 'FAILED %s\n' "$stage" ;;
        ctacap) NCCL_MAX_CTAS=8 run_matrix ctacap || printf 'FAILED %s\n' "$stage" ;;
        scale4) CUDA_VISIBLE_DEVICES=0,1,2,3 run_matrix scale4 || printf 'FAILED %s\n' "$stage" ;;
        counter)
            CUDA_VISIBLE_DEVICES=0 ncu --kernel-name regex:gemm --launch-count 1 \
                --metrics sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,dram__bytes.sum,lts__t_bytes.sum \
                python -c 'import torch; x=torch.ones((2048,2560),device="cuda",dtype=torch.bfloat16); w=torch.ones((3072,2560),device="cuda",dtype=torch.bfloat16); torch.mm(x,w.T); torch.cuda.synchronize()' \
                > "$root/ncu_probe.log" 2>&1 || printf 'NCU probe unavailable, see ncu_probe.log\n'
            ;;
        expand|small) run_matrix "$stage" || printf 'FAILED %s\n' "$stage" ;;
        *) exit 2 ;;
    esac
done
