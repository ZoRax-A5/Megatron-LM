#!/usr/bin/env bash
set -euo pipefail
ROOT=/mnt/si002365wekc/zwx/code/recom/qwen3_bench/results/p19_20261130/phase_correctness
BASE=/mnt/si002365wekc/zwx/code/recom/qwen3_bench/results/p17_gate_b_20261126/C0_conn2/step0
mkdir -p "$ROOT"
export P18_CONFIG=small P18_CONNECTIONS=2 P18_SNAPSHOT=1 P18_TRACE=0 P18_TRAIN_ITERS=3
export P18_ENTRY=research_archive/proactive_p19_moe_ep_20261130/p18_entry.py
export P17_ENTRY="$P18_ENTRY" P17_SNAPSHOT=0 P17_QUIET=1
export P19_ASYNC_REPLAY=1 P19_TRACE_TIMING=0 P19_RECORD_TOPOLOGY=1 P19_RECORD_GC=1
export NCCL_ALGO=Ring NVTE_ALLOW_NONDETERMINISTIC_ALGO=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
run_case() {
  local n="$1" mode="$2" delay="$3" tag="$4"
  local out="$ROOT/$tag"
  mkdir -p "$out"
  export P18_MODE="$mode" P18_N="$n" P19_DELAY_MS="$delay"
  export P18_OUTPUT="$out/out" P17_OUTPUT="$out/out" P17_VERIFY_OUT="$out/out" P18_TENSOR_OUT="$out"
  bash research_archive/proactive_p19_moe_ep_20261130/p18_launch.sh > "$out/train.log" 2>&1
  python research_archive/proactive_p17_moe_ep_20261124/gate_a_20261126/compare.py "$BASE" "$out/step0" > "$out/compare.json"
  python - "$out" "$n" "$mode" "$delay" <<'PY'
import json,sys,glob
out,n,mode,delay=sys.argv[1:]
data=json.load(open(out+'/compare.json'))
violations=[]
for rank in data:
  for phase in ('initial','observed'):
    for section,summary in rank[phase]['sections'].items():
      if summary['violations']: violations.append((rank['rank'],phase,section,summary['violations']))
life=[]
for f in glob.glob(out+'/out.lifecycle.rank*.jsonl'):
  life += [json.loads(x) for x in open(f)]
expected=['forward','prefetch']
print(json.dumps({'n':int(n),'mode':mode,'delay_ms':float(delay),'ranks':len(data),'zero_violations':not violations,'violation_examples':violations[:5],'lifecycle_instances':len(life),'lifecycle_invalid':sum(not (x['released'] and x['cache_bytes_after_consume']==0 and x['cached_grad_fn_at_consume'] and x['calls']==expected) for x in life)}))
invalid_lifecycle=sum(not (x['released'] and x['cache_bytes_after_consume']==0 and x['cached_grad_fn_at_consume'] and x['calls']==expected) for x in life)
sys.exit(1 if violations or invalid_lifecycle or len(data)!=8 else 0)
PY
}
for n in 1 3; do
  run_case "$n" C2serial-async 0 "C2serial-async_N${n}"
  for delay in 0 0.25 0.7 1.2; do
    run_case "$n" C2 "$delay" "C2_N${n}_delay${delay}ms"
  done
done
