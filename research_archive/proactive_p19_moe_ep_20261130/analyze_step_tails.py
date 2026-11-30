#!/usr/bin/env python3
"""Run-level and step-level analysis of P18/P19 rank-barrier interval timers."""
import glob, json, os, statistics, sys
from collections import defaultdict

root = sys.argv[1]
runs = []
for directory in sorted(glob.glob(os.path.join(root, '*'))):
    if not os.path.isdir(directory):
        continue
    timings = defaultdict(dict)
    for path in glob.glob(directory + '.timings.rank*.jsonl') + glob.glob(os.path.join(directory, 'out.timings.rank*.jsonl')):
        base = os.path.basename(path)
        rank = int(base.split('rank')[-1].split('.')[0])
        with open(path) as f:
            for line in f:
                row=json.loads(line)
                if row.get('iteration',0) >= 21:
                    timings[row['iteration']][rank]=row['interval_seconds']*1000
    steps={it:max(ranks.values()) for it,ranks in timings.items() if len(ranks)==8}
    if len(steps)<10:
        continue
    ordered=sorted(steps.values())
    p95=ordered[min(len(ordered)-1, int(0.95*len(ordered)))]
    metadata={}
    for mp in [os.path.join(directory,'status.json'),os.path.join(directory,'run.json')]:
        if os.path.exists(mp):
            metadata=json.load(open(mp)); break
    outliers=[]
    med=statistics.median(steps.values())
    for it,v in sorted(steps.items(),key=lambda x:-x[1])[:5]:
        if v >= 1.5*med:
            ranks=timings[it]
            outliers.append({'iteration':it,'max_rank_ms':v,'median_rank_ms':statistics.median(ranks.values()),'rank_spread_ms':max(ranks.values())-min(ranks.values())})
    config = metadata.get('config') or os.path.basename(directory).split('_N', 1)[0]
    runs.append({'run':os.path.basename(directory),'config':config,'mode':metadata.get('mode'),'n':metadata.get('n',metadata.get('n_replays')),'replicate':metadata.get('replicate'),'steps':len(steps),'mean_ms':statistics.mean(steps.values()),'median_ms':med,'p95_ms':p95,'max_ms':max(steps.values()),'outliers':outliers})

groups=defaultdict(list)
for row in runs: groups[(row['config'],row['mode'],row['n'])].append(row)
summary=[]
for (config,mode,n),rows in sorted(groups.items(),key=str):
    summary.append({'config':config,'mode':mode,'n':n,'runs':len(rows),'run_mean_ms_mean':statistics.mean(r['mean_ms'] for r in rows),'run_mean_ms_sd':statistics.stdev(r['mean_ms'] for r in rows) if len(rows)>1 else 0,'run_median_ms_mean':statistics.mean(r['median_ms'] for r in rows),'run_p95_ms_mean':statistics.mean(r['p95_ms'] for r in rows),'run_max_ms_mean':statistics.mean(r['max_ms'] for r in rows),'tail_steps':{str(it):sum(any(x['iteration']==it for x in r['outliers']) for r in rows) for it in sorted({x['iteration'] for r in rows for x in r['outliers']})}})
print(json.dumps({'runs':runs,'groups':summary},indent=2))
