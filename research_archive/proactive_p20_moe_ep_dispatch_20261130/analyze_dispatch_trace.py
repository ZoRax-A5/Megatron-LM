#!/usr/bin/env python3
"""Join P20 target Dispatch/Replay NVTX events to runtime APIs and GPU kernels."""
import collections, json, os, re, sqlite3, sys, statistics, bisect
path, out = sys.argv[1:3]
conn = sqlite3.connect('file:' + os.path.abspath(path) + '?mode=ro', uri=True)
conn.execute('PRAGMA cache_size=-30000')
dispatch_pat = re.compile(r'P20_(DISPATCH_METADATA_GATHER|DISPATCH_A2A_[A-Za-z_]+|DISPATCH_POSTPROCESS|EXPERT_FC1_ENTRY)_rank(\d+)_step(\d+)_layer3_mb0(?:_call\d+)?')
replay_pat = re.compile(r'P20_PREFETCH_rank(\d+)_step(\d+)_layer(\d+)_mb0_')
events=[]
for start,end,label,tid in conn.execute("select start,end,text,globalTid from NVTX_EVENTS where text like 'P20_%'"):
    if end is None: continue
    dm=dispatch_pat.match(label or '')
    rm=replay_pat.match(label or '')
    if dm:
        kind,rank,step=dm.groups(); layer=3
    elif rm:
        rank,step,layer=rm.groups(); kind='PREFETCH'
    else: continue
    rank,step,layer=int(rank),int(step),int(layer)
    if step<20: continue
    events.append(dict(start=start,end=end,label=label,kind=kind,rank=rank,step=step,layer=layer,tid=tid,pid=tid>>32))
if not events: raise RuntimeError('No steady P20 target events')
tids=sorted({e['tid'] for e in events}); lo=min(e['start'] for e in events)-2_000_000; hi=max(e['end'] for e in events)+2_000_000
slots=','.join('?' for _ in tids)
api=[]
query=f"""select r.start,r.end,r.globalTid,r.correlationId,r.nameId,s.value from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on s.id=r.nameId where r.globalTid in ({slots}) and r.start between ? and ?"""
for start,end,tid,corr,nid,name in conn.execute(query,(*tids,lo,hi)):
    api.append(dict(start=start,end=end,tid=tid,corr=corr,name=name,pid=tid>>32))
api_by_tid=collections.defaultdict(list)
for a in api: api_by_tid[a['tid']].append(a)
for values in api_by_tid.values(): values.sort(key=lambda x:x['start'])
api_starts={tid:[a['start'] for a in values] for tid,values in api_by_tid.items()}
launch=[a for a in api if 'LaunchKernel' in a['name'] or a['name'].startswith('cuLaunchKernel')]
bycorr=collections.defaultdict(list)
for a in launch: bycorr[(a['pid'],a['corr'])].append(a)
for values in bycorr.values(): values.sort(key=lambda x:x['start'])
conn.execute('create temp table wanted_corr(correlationId integer primary key)')
conn.executemany('insert or ignore into wanted_corr values (?)',((a['corr'],) for a in launch if a['corr'] is not None))
kernels=[]
for start,end,dev,stream,corr,gpid,nid,name in conn.execute("""select k.start,k.end,k.deviceId,k.streamId,k.correlationId,k.globalPid,k.shortName,s.value from CUPTI_ACTIVITY_KIND_KERNEL k join wanted_corr w on w.correlationId=k.correlationId join StringIds s on s.id=k.shortName"""):
    kernels.append(dict(start=start,end=end,device=dev,stream=stream,corr=corr,pid=gpid>>32,name=name))
kernels_by_corr=collections.defaultdict(list)
for k in kernels:kernels_by_corr[(k['pid'],k['corr'])].append(k)
for event in events:
    values=api_by_tid.get(event['tid'],[]); starts=api_starts.get(event['tid'],[])
    left=bisect.bisect_left(starts,event['start']); right=bisect.bisect_right(starts,event['end'])
    event['apis']=[a for a in values[left:right] if a['end']<=event['end']]
for event in events:
    event['kernels']=[]
    for a in event['apis']:
        if 'LaunchKernel' not in a['name'] and not a['name'].startswith('cuLaunchKernel'): continue
        # Correlation IDs can be reused, including across host threads. Join each GPU kernel
        # to its closest preceding same-process launch API before attaching it to this NVTX.
        for kernel in kernels_by_corr.get((event['pid'],a['corr']),[]):
            # CUPTI correlation IDs can be reused in long traces. Reject a
            # kernel far outside the NVTX range around this specific call.
            if kernel['start'] < event['start']-5_000_000 or kernel['start'] > event['end']+5_000_000:
                continue
            preceding=[x for x in bycorr.get((event['pid'],a['corr']),[]) if x['start']<=kernel['start']]
            if not preceding: continue
            match=max(preceding,key=lambda x:x['start'])
            if match['start']==a['start'] and match['tid']==a['tid']:
                event['kernels'].append({**kernel,'api_start':a['start'],'api_name':a['name'],
                                         'launch_to_gpu_ms':(kernel['start']-a['start'])/1e6})
    unique={(k['start'],k['end'],k['device'],k['stream'],k['name']):k for k in event['kernels']}
    event['kernels']=list(unique.values())
    event['host_ms']=(event['end']-event['start'])/1e6
    event['gpu_kernel_count']=len(event['kernels'])
    event['gpu_residency_ms']=sum(k['end']-k['start'] for k in event['kernels'])/1e6
    event['kernel_names']=[k['name'] for k in sorted(event['kernels'],key=lambda x:x['start'])]
    event['stream_ids']=sorted({k['stream'] for k in event['kernels']})
    event['sync_apis']=[dict(name=a['name'],start=a['start'],end=a['end'],duration_ms=(a['end']-a['start'])/1e6)
                        for a in event['apis'] if 'WaitEvent' in a['name'] or 'Synchronize' in a['name'] or 'EventRecord' in a['name']]
    event['runtime_apis']=[dict(name=a['name'],duration_ms=(a['end']-a['start'])/1e6)
                           for a in event['apis']]
    event['runtime_api_wall_ms']=sum(a['duration_ms'] for a in event['runtime_apis'])

def union_ms(intervals):
    items=sorted((a,b) for a,b in intervals if b>a)
    if not items:return 0.0
    start,end=items[0]; total=0
    for a,b in items[1:]:
        if a<=end:end=max(end,b)
        else:total+=end-start;start,end=a,b
    return (total+end-start)/1e6

def overlap_ms(a,b):
    return union_ms([(max(x['start'],y['start']),min(x['end'],y['end'])) for x in a for y in b])
rows=[]
for rank,step in sorted({(e['rank'],e['step']) for e in events}):
    es=[e for e in events if e['rank']==rank and e['step']==step]
    bykind=collections.defaultdict(list)
    for e in es:bykind[e['kind']].append(e)
    message_events=sorted([e for e in es if e['kind'].startswith('DISPATCH_A2A')],key=lambda x:x['start'])
    pre=bykind['PREFETCH']
    nccl=[k for e in message_events for k in e['kernels'] if 'nccl' in k['name'].lower()]
    replay_kernels=[k for e in pre for k in e['kernels']]
    replay_gemms=[k for k in replay_kernels if 'gemm' in k['name'].lower()]
    payload=next((e for e in message_events if 'token_payload' in e['label']),None)
    probs=next((e for e in message_events if 'routing_probabilities' in e['label']),None)
    exp=next(iter(bykind['EXPERT_FC1_ENTRY']),None)
    post=next(iter(bykind['DISPATCH_POSTPROCESS']),None)
    fc1_gemms=[k for k in (exp['kernels'] if exp else []) if 'gemm' in k['name'].lower()]
    first_fc1=min(fc1_gemms,key=lambda x:x['start']) if fc1_gemms else None
    payload_nccl=[k for k in (payload or {}).get('kernels',[]) if 'nccl' in k['name'].lower()]
    probs_nccl=[k for k in (probs or {}).get('kernels',[]) if 'nccl' in k['name'].lower()]
    # The first Expert FC1 GEMM consumes dispatched token payload. The routed
    # probabilities are consumed later in the unpermute/combine path and must
    # not be treated as an FC1 prerequisite.
    payload_complete=max(payload_nccl,key=lambda x:x['end']) if payload_nccl else None
    probs_complete=max(probs_nccl,key=lambda x:x['end']) if probs_nccl else None
    rows.append(dict(rank=rank,step=step,
        phases=[{k:e[k] for k in ('kind','layer','label','start','end','host_ms','runtime_api_wall_ms','runtime_apis','gpu_kernel_count','gpu_residency_ms','kernel_names','stream_ids','sync_apis','kernels')} for e in es],
        payload_nccl=payload_nccl,probabilities_nccl=probs_nccl,replay_gemm_kernels=replay_gemms,
        first_expert_fc1_gemm=first_fc1,
        payload_replay_overlap_ms=overlap_ms(payload_nccl,replay_kernels) if payload else 0.0,
        probabilities_replay_overlap_ms=overlap_ms(probs_nccl,replay_kernels) if probs else 0.0,
        total_dispatch_replay_overlap_ms=overlap_ms(nccl,replay_kernels),
        payload_completion_to_fc1_gemm_ms=(first_fc1['start']-payload_complete['end'])/1e6 if first_fc1 and payload_complete else None,
        probabilities_completion_to_fc1_gemm_ms=(first_fc1['start']-probs_complete['end'])/1e6 if first_fc1 and probs_complete else None,
        dispatch_payload_host_ms=payload['host_ms'] if payload else None,
        dispatch_probs_host_ms=probs['host_ms'] if probs else None,
        dispatch_postprocess_host_ms=post['host_ms'] if post else None,
        expert_forward_host_ms=exp['host_ms'] if exp else None,
        replay_prefetch_host_ms=[e['host_ms'] for e in pre],
        replay_all_gpu_kernel_ms=union_ms([(k['start'],k['end']) for k in replay_kernels])))
# Run-level independent repetition identifiers come from parent folder trace basename.
rank_skew=[]
for step in sorted({r['step'] for r in rows}):
    for kind in ('DISPATCH_METADATA_GATHER','DISPATCH_A2A_token_payload','DISPATCH_A2A_routing_probabilities'):
        intervals=[]
        for r in rows:
            if r['step']!=step:continue
            ev=next((e for e in r['phases'] if e['kind']==kind or (kind=='DISPATCH_A2A_token_payload' and e['kind']=='DISPATCH_A2A_token_payload') or (kind=='DISPATCH_A2A_routing_probabilities' and e['kind']=='DISPATCH_A2A_routing_probabilities')),None)
            if ev is None:continue
            ks=[k for k in ev['kernels'] if 'nccl' in k['name'].lower()]
            if ks:intervals.append((r['rank'],min(k['start'] for k in ks),max(k['end'] for k in ks)))
        if intervals:
            rank_skew.append(dict(step=step,collective=kind,ranks=len(intervals),
                kernel_start_skew_ms=(max(x[1] for x in intervals)-min(x[1] for x in intervals))/1e6,
                kernel_completion_skew_ms=(max(x[2] for x in intervals)-min(x[2] for x in intervals))/1e6))
summary={
    'trace':path,'event_count':len(events),'rank_steps':len(rows),'steps':sorted({r['step'] for r in rows}),
    'kind_counts':dict(collections.Counter(e['kind'] for e in events)),
    'phase_host_medians_ms':{k:statistics.median(e['host_ms'] for e in events if e['kind']==k) for k in sorted({e['kind'] for e in events})},
    'rank_step_rows':rows,'rank_skew_by_step':rank_skew,
}
with open(out,'w') as f:json.dump(summary,f,indent=2)
print(json.dumps({k:v for k,v in summary.items() if k!='rank_step_rows'},indent=2))
