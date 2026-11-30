#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_DEVICE_MAX_CONNECTIONS=${P18_CONNECTIONS:-2}
export NCCL_DEBUG=WARN OMP_NUM_THREADS=4
ENTRY=${P18_ENTRY:-research_archive/proactive_p18_moe_ep_20261127/p18_entry.py}
TRAIN_ITERS=${P18_TRAIN_ITERS:-50}
if [[ ${P18_CONFIG:-small} == large ]]; then
  HIDDEN=1024
  FFN=4096
  HEADS=16
else
  HIDDEN=512
  FFN=2048
  HEADS=8
fi
torchrun --standalone --nproc_per_node=8 "$ENTRY" \
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 \
  --expert-model-parallel-size 8 \
  --num-layers 6 --hidden-size "$HIDDEN" --ffn-hidden-size "$FFN" \
  --num-attention-heads "$HEADS" --seq-length 2048 --max-position-embeddings 2048 \
  --micro-batch-size 1 --global-batch-size 32 --train-iters "$TRAIN_ITERS" \
  --eval-interval 1000 --eval-iters 0 --lr 0.0001 --min-lr 0.00001 \
  --lr-decay-style cosine --log-interval 1 --num-experts 8 --moe-router-topk 2 \
  --moe-token-dispatcher-type alltoall --moe-grouped-gemm --disable-bias-linear \
  --mock-data --tokenizer-type NullTokenizer --vocab-size 1024 --bf16 --seed 42 \
  --deterministic-mode --recompute-granularity selective --recompute-modules moe_fc1 "$@"
