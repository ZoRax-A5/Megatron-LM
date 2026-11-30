#!/usr/bin/env python3
"""Summarize independent P20 Cserial-dispatch/Cdispatch run pairs."""
import glob, json, math, os, re, statistics, sys
from collections import defaultdict

root=sys.argv[1]
def pct(xs,q):
    ys=sorted(xs)
    return ys[max(0, math.ceil(q*len(ys))-1)] if ys else None

runs=[]
for d in sorted(glob.glob(os.path.join(root,"small_N1_*"))):
    sp=os.path.join(d,"status.json")
    if not os.path.exists(sp): continue
    st=json.load(open(sp))
    if st.get("exit_code")!=0: continue
    critical=[]
    pat=re.compile(r"iteration\s+(\d+)/\s*50\s+\|.*?elapsed time per iteration \(ms\):\s*([0-9.]+)")
    for line in open(os.path.join(d,"train.log"),errors="ignore"):
        m=pat.search(line)
        if m and 21<=int(m.group(1))<=50: critical.append(float(m.group(2)))
    if len(critical)<25:
        raise RuntimeError(f"incomplete steady log samples in {d}: {len(critical)}")
    run_mean=statistics.mean(critical)
    prefetch=[]
    for f in glob.glob(d+".prefetch_cost.rank*.jsonl"):
        for line in open(f):
            x=json.loads(line)
            # P20 current_step is zero-based; logger iterations 21..50 map to
            # active step IDs 20..49 after the first 20 warmup iterations.
            if 20<=x.get("step",-1)<=49: prefetch.append(x)
    runs.append({"run":os.path.basename(d),"mode":st["mode"],"replicate":st["replicate"],
      "complete_steady_steps":len(critical),"step_mean_ms":run_mean,
      "step_median_ms":statistics.median(critical),"step_p95_ms":pct(critical,.95),
      "step_max_ms":max(critical),"step_sd_ms":statistics.stdev(critical),
      "tokens_per_step":65536,"token_throughput":65536*1000/run_mean,
      "step_values_ms":critical,"prefetch_samples":len(prefetch),
      "prefetch_wall_median_ms":statistics.median([x['wall_ms'] for x in prefetch]) if prefetch else None,
      "prefetch_thread_cpu_median_ms":statistics.median([x['thread_cpu_ms'] for x in prefetch]) if prefetch else None,
      "prefetch_estimated_off_cpu_median_ms":statistics.median([x['estimated_off_cpu_ms'] for x in prefetch]) if prefetch else None,
      "timing_scope":"Megatron logged elapsed time per iteration; single reported logger value, not an independently captured max over ranks"})

serial={r["replicate"]:r for r in runs if r["mode"]=="Cserial-dispatch"}
dispatch={r["replicate"]:r for r in runs if r["mode"]=="Cdispatch"}
reps=sorted(serial.keys() & dispatch.keys())
deltas=[dispatch[i]["step_mean_ms"]-serial[i]["step_mean_ms"] for i in reps]
sd=statistics.stdev(deltas) if len(deltas)>1 else 0
tcrit={2:4.303,3:3.182,4:2.776,5:2.776,6:2.571,7:2.447,8:2.365,9:2.306,10:2.262}.get(len(deltas))
ci=[statistics.mean(deltas)-tcrit*sd/math.sqrt(len(deltas)),statistics.mean(deltas)+tcrit*sd/math.sqrt(len(deltas))] if tcrit else None
summary={"runs":runs,"paired_replicates":reps,"paired_step_mean_delta_ms":deltas,
 "mean_paired_delta_ms":statistics.mean(deltas) if deltas else None,
 "sd_paired_delta_ms":sd if len(deltas)>1 else None,
 "median_paired_delta_ms":statistics.median(deltas) if deltas else None,
 "range_paired_delta_ms":[min(deltas),max(deltas)] if deltas else None,
 "descriptive_paired_t_95pct_interval_ms":ci,
 "relative_mean_delta_pct":100*statistics.mean(deltas)/statistics.mean([serial[i]["step_mean_ms"] for i in reps]) if reps else None,
 "aggregation":"one logged Megatron elapsed-time value per steady iteration; independent run pair is inferential repeat"}
by=defaultdict(list)
for r in runs: by[r['mode']].append(r)
summary['groups']={m:{'independent_runs':len(rs),'step_mean_ms':statistics.mean(x['step_mean_ms'] for x in rs),
 'step_mean_sd_ms':statistics.stdev(x['step_mean_ms'] for x in rs) if len(rs)>1 else None,
 'step_median_ms':statistics.mean(x['step_median_ms'] for x in rs),
 'step_p95_ms':statistics.mean(x['step_p95_ms'] for x in rs),
 'token_throughput':statistics.mean(x['token_throughput'] for x in rs),
 'prefetch_wall_median_ms':statistics.mean(x['prefetch_wall_median_ms'] for x in rs if x['prefetch_wall_median_ms'] is not None) if any(x['prefetch_wall_median_ms'] is not None for x in rs) else None,
 'prefetch_thread_cpu_median_ms':statistics.mean(x['prefetch_thread_cpu_median_ms'] for x in rs if x['prefetch_thread_cpu_median_ms'] is not None) if any(x['prefetch_thread_cpu_median_ms'] is not None for x in rs) else None} for m,rs in by.items()}
print(json.dumps(summary,indent=2))
