#!/usr/bin/env python3
"""Summarize independent-run performance pairs, tails, GC, telemetry and NVLink deltas."""
import glob, json, math, os, re, statistics, sys
from collections import defaultdict

root=sys.argv[1]
runs=[]
def percentile(values,q):
 s=sorted(values)
 return s[min(len(s)-1,math.ceil(q*len(s))-1)] if s else None

def nvlink_payload(path):
 if not os.path.exists(path):return {}
 gpu=-1; rows={}
 for line in open(path,errors='ignore'):
  m=re.search(r'GPU (\d+):',line)
  if m:gpu=int(m.group(1));continue
  m=re.search(r'Link (\d+): Data (Tx|Rx): ([\d,]+) KiB',line)
  if m and gpu>=0:rows[(gpu,int(m.group(1)),m.group(2))]=int(m.group(3).replace(',',''))
 return rows

for d in sorted(glob.glob(root+'/*')):
 if not os.path.isdir(d):continue
 statusp=os.path.join(d,'status.json')
 if not os.path.exists(statusp):continue
 status=json.load(open(statusp))
 if status.get('exit_code')!=0:continue
 timing=defaultdict(dict); host=defaultdict(dict)
 for f in glob.glob(os.path.join(d,'out.timings.rank*.jsonl')):
  rank=int(os.path.basename(f).split('rank')[-1].split('.')[0])
  for line in open(f):
   x=json.loads(line);it=x.get('iteration')
   if isinstance(it,int) and 21<=it<=50:timing[it][rank]=x['interval_seconds']*1000
 for f in glob.glob(os.path.join(d,'out.topology.rank*.jsonl')):
  for line in open(f):
   x=json.loads(line);it=x.get('iteration')
   if isinstance(it,int) and x.get('host_train_step_ms') is not None:host[it][x['rank']]=x['host_train_step_ms']
 steps={i:max(v.values()) for i,v in timing.items() if len(v)==8}
 if len(steps)<20:continue
 vals=list(steps.values()); med=statistics.median(vals)
 gc_events=[]
 replicate=int(status.get('replicate',0))
 for f in glob.glob(os.path.join(d,'out.gc.rank*.jsonl')):
  for line in open(f):
   x=json.loads(line)
   reliable_marker=x.get('instrumentation')=='generation-keyed monotonic start/stop'
   # Replicate 3+ used the corrected generation-keyed stack callback; a few
   # files predate its explicit metadata tag. Exclude the known-bad id(info)
   # instrumentation from reps 1-2.
   corrected_untagged=(replicate>=3 and x.get('generation')==2 and (x.get('duration_ms') or 0)>50)
   if (reliable_marker or corrected_untagged) and isinstance(x.get('iteration'),int):gc_events.append(x)
 gc_by_log_iter=defaultdict(list)
 for x in gc_events:gc_by_log_iter[x['iteration']+1].append(x['duration_ms'] or 0)
 outliers=[]
 for it,v in sorted(steps.items(),key=lambda x:-x[1])[:5]:
  if v>=1.5*med:
   outliers.append({'iteration':it,'critical_step_ms':v,'rank_timer_spread_ms':max(timing[it].values())-min(timing[it].values()),
                    'local_host_train_step_max_ms':max(host[it].values()) if it in host else None,
                    'gc_max_event_ms':max(gc_by_log_iter[it]) if gc_by_log_iter.get(it) else None,
                    'gc_event_count':len(gc_by_log_iter.get(it,[]))})
 before=nvlink_payload(os.path.join(d,'nvlink_before.txt'));after=nvlink_payload(os.path.join(d,'nvlink_after.txt'))
 link_delta=sum(max(0,after[k]-v) for k,v in before.items() if k in after)
 telemetry=[]
 for f in glob.glob(os.path.join(d,'telemetry.jsonl')):
  telemetry=[json.loads(line) for line in open(f)]
 gpu=[g for x in telemetry for g in x.get('gpus',[])]
 runs.append({'run':os.path.basename(d),'config':status.get('config','small'),'mode':status['mode'],'n':status['n'],
  'replicate':status['replicate'],'steps':len(steps),'mean_ms':statistics.mean(vals),'median_ms':med,
  'p95_ms':percentile(vals,.95),'max_ms':max(vals),'outliers':outliers,
  'host_train_step_samples':sum(len(v) for v in host.values()),
  'gc_instrumentation_samples':len(gc_events),'nvlink_payload_counter_sum_tx_rx_kib':link_delta,
  'telemetry_samples':len(telemetry),
  'mean_gpu_clock_mhz':statistics.mean(x['graphics_clock_mhz'] for x in gpu) if gpu else None,
  'mean_gpu_power_w_per_device':statistics.mean(x['power_w'] for x in gpu) if gpu else None,
  'mean_cpu_busy_pct':statistics.mean(x['cpu_busy_pct'] for x in telemetry if x.get('cpu_busy_pct') is not None) if telemetry else None})

by=defaultdict(list)
for r in runs:by[(r['config'],r['n'],r['mode'])].append(r)
groups=[]
for (cfg,n,mode),rs in sorted(by.items()):
 groups.append({'config':cfg,'n':n,'mode':mode,'runs':len(rs),
  'run_mean_ms_mean':statistics.mean(x['mean_ms'] for x in rs),'run_mean_ms_sd':statistics.stdev(x['mean_ms'] for x in rs) if len(rs)>1 else 0,
  'run_median_ms_mean':statistics.mean(x['median_ms'] for x in rs),'run_median_ms_sd':statistics.stdev(x['median_ms'] for x in rs) if len(rs)>1 else 0,
  'run_p95_ms_mean':statistics.mean(x['p95_ms'] for x in rs),'run_p95_ms_sd':statistics.stdev(x['p95_ms'] for x in rs) if len(rs)>1 else 0,
  'run_max_ms_mean':statistics.mean(x['max_ms'] for x in rs),'tail_iterations':{
   str(it):sum(any(t['iteration']==it for t in x['outliers']) for x in rs)
   for it in sorted({t['iteration'] for x in rs for t in x['outliers']})}})

paired=[]
for n in (1,3):
 serial={x['replicate']:x for x in by.get(('small',n,'C2serial-stream'),[])}
 concurrent={x['replicate']:x for x in by.get(('small',n,'C2'),[])}
 reps=sorted(serial.keys() & concurrent.keys())
 diffs=[concurrent[i]['mean_ms']-serial[i]['mean_ms'] for i in reps]
 tcrit={2:4.303,3:3.182,4:2.776,5:2.776,6:2.571,7:2.447,8:2.365,9:2.306,10:2.262}.get(len(diffs))
 sd=statistics.stdev(diffs) if len(diffs)>1 else 0
 ci=[statistics.mean(diffs)-tcrit*sd/math.sqrt(len(diffs)),statistics.mean(diffs)+tcrit*sd/math.sqrt(len(diffs))] if tcrit else None
 paired.append({'n':n,'paired_replicates':reps,'c2_minus_serial_stream_step_ms':diffs,
  'mean_delta_ms':statistics.mean(diffs) if diffs else None,'sd_delta_ms':sd,
  'median_delta_ms':statistics.median(diffs) if diffs else None,'range_ms':[min(diffs),max(diffs)] if diffs else None,
  'descriptive_95pct_paired_t_interval_ms':ci,
  'relative_change_pct_vs_serial_stream':100*statistics.mean(diffs)/statistics.mean([serial[i]['mean_ms'] for i in reps]) if diffs else None})
print(json.dumps({'runs':runs,'groups':groups,'paired_effects':paired},indent=2))
