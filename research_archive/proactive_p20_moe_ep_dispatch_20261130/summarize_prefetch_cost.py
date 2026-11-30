#!/usr/bin/env python3
"""Summarize P20 unprofiled Replay wall/thread CPU and separately profiled call stacks."""
import glob,json,os,statistics,sys
root=sys.argv[1]
def summarize(rows):
 out={'samples':len(rows)}
 for key in ('wall_ms','thread_cpu_ms','estimated_off_cpu_ms','python_frame_self_cpu_ms','c_frame_self_cpu_ms'):
  vals=[r[key] for r in rows if r.get(key) is not None]
  out[key]={'n':len(vals),'mean':statistics.mean(vals) if vals else None,
            'sd':statistics.stdev(vals) if len(vals)>1 else 0.0,
            'median':statistics.median(vals) if vals else None,
            'min':min(vals) if vals else None,'max':max(vals) if vals else None}
 return out
rows=[]
for f in glob.glob(os.path.join(root,'out.prefetch_cost.rank*.jsonl')):
 rows.extend(json.loads(x) for x in open(f))
steady=[r for r in rows if r['step']>=5]
cprofile=[]
cprofroot=sys.argv[2] if len(sys.argv)>2 else ''
if cprofroot:
 for f in glob.glob(os.path.join(cprofroot,'out.prefetch_cost.rank*.jsonl')):
  cprofile.extend(json.loads(x) for x in open(f))
summary={'unprofiled_run':summarize(steady),'unprofiled_all_steps':summarize(rows),
         'steady_step_ids':sorted({r['step'] for r in steady}),
         'profiled_diagnostic':summarize(cprofile),
         'profiled_diagnostic_caveat':'cProfile instrumentation itself substantially perturbs this Python-heavy path; use stacks qualitatively, not its durations as an unprofiled estimate.',
         'profiled_top_self_functions':sorted(
             [fn for r in cprofile for fn in r.get('profile_top_self',[])],
             key=lambda x:x['self_cpu_ms'],reverse=True)[:25]}
print(json.dumps(summary,indent=2))
