#!/usr/bin/env python3
"""Summarize P20 trace repeats without treating rank-steps as independent runs."""
import glob,json,os,statistics,sys

analysis,raw_root=sys.argv[1:3]
def med(xs):return statistics.median(xs) if xs else None
def per_trace(path):
    x=json.load(open(path)); rows=x['rank_step_rows'];
    def stat(vals):return med(vals)
    def residency(key):return [sum(k['end']-k['start'] for k in r[key])/1e6 for r in rows]
    def overlap():return [r['payload_replay_overlap_ms'] for r in rows]
    def prefetch(vals):return [z for r in rows for z in r['replay_prefetch_host_ms']]
    sk=x.get('rank_skew_by_step',[])
    def skew(kind,key):return [r[key] for r in sk if r['collective']==kind]
    host_skews=[]
    message_host_gaps=[]
    for phase_kind,short in [('DISPATCH_A2A_token_payload','payload'),('DISPATCH_A2A_routing_probabilities','probabilities')]:
        for step in sorted({r['step'] for r in rows}):
            spans=[]
            for row in rows:
                if row['step']!=step:continue
                ev=next((p for p in row['phases'] if p['kind']==phase_kind),None)
                if ev:spans.append((ev['start'],ev['end']))
            if len(spans)==8:
                host_skews.append((short,(max(a for a,b in spans)-min(a for a,b in spans))/1e6,
                                   (max(b for a,b in spans)-min(b for a,b in spans))/1e6))
    for row in rows:
        payload=next((p for p in row['phases'] if p['kind']=='DISPATCH_A2A_token_payload'),None)
        probs=next((p for p in row['phases'] if p['kind']=='DISPATCH_A2A_routing_probabilities'),None)
        if payload and probs:message_host_gaps.append((probs['start']-payload['end'])/1e6)
    def host_skew(which,index):return [t[index] for t in host_skews if t[0]==which]
    label=os.path.basename(path).replace('layer1_','').replace('.json','')
    mode,rep=label.rsplit('_r',1)
    return {'trace':label,'mode':mode,'replicate':int(rep),'rank_steps':len(rows),
      'payload_nccl_residency_median_ms':stat(residency('payload_nccl')),
      'probability_nccl_residency_median_ms':stat(residency('probabilities_nccl')),
      'replay_gemm_residency_median_ms':stat([sum(k['end']-k['start'] for k in r['replay_gemm_kernels'])/1e6 for r in rows]),
      'replay_overlap_rank_steps':sum(v>0 for v in overlap()),
      'replay_overlap_median_ms':stat(overlap()),
      'payload_to_fc1_median_ms':stat([r['payload_completion_to_fc1_gemm_ms'] for r in rows if r['payload_completion_to_fc1_gemm_ms'] is not None]),
      'probability_to_fc1_median_ms':stat([r['probabilities_completion_to_fc1_gemm_ms'] for r in rows if r['probabilities_completion_to_fc1_gemm_ms'] is not None]),
      'prefetch_host_median_ms':stat(prefetch([r['replay_prefetch_host_ms'] for r in rows])),
      'payload_kernel_start_skew_median_ms':stat(skew('DISPATCH_A2A_token_payload','kernel_start_skew_ms')),
      'payload_kernel_completion_skew_median_ms':stat(skew('DISPATCH_A2A_token_payload','kernel_completion_skew_ms')),
      'prob_kernel_start_skew_median_ms':stat(skew('DISPATCH_A2A_routing_probabilities','kernel_start_skew_ms')),
      'prob_kernel_completion_skew_median_ms':stat(skew('DISPATCH_A2A_routing_probabilities','kernel_completion_skew_ms')),
      'payload_host_start_skew_median_ms':stat(host_skew('payload',1)),
      'payload_host_end_skew_median_ms':stat(host_skew('payload',2)),
      'prob_host_start_skew_median_ms':stat(host_skew('probabilities',1)),
      'prob_host_end_skew_median_ms':stat(host_skew('probabilities',2)),
      'payload_to_probability_host_gap_median_ms':stat(message_host_gaps)}

traces=[per_trace(p) for p in sorted(glob.glob(os.path.join(analysis,'layer1_*.json'))) if not p.endswith('.summary.json')]
groups={}
for mode in sorted({r['mode'] for r in traces}):
    runs=[r for r in traces if r['mode']==mode]
    keys=[k for k in runs[0] if k not in ('trace','mode','replicate','rank_steps')]
    groups[mode]={'independent_traces':len(runs),'trace_median_means':{k:(statistics.mean(r[k] for r in runs if r[k] is not None) if any(r[k] is not None for r in runs) else None) for k in keys},
      'trace_median_sd':{k:(statistics.stdev(r[k] for r in runs if r[k] is not None) if len([r for r in runs if r[k] is not None])>1 else None) for k in keys}}
summary={'trace_repeats':traces,'grouped_by_mode':groups,
 'inference_unit':'independent NSYS trace/run; rank-step rows are descriptive within-run observations'}
out=os.path.join(analysis,'dispatch_analysis_summary.json')
json.dump(summary,open(out,'w'),indent=2)
print(json.dumps(summary,indent=2))
