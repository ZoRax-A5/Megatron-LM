#!/usr/bin/env python3
"""Summarize per-rank message splits and Expert FC1 input identity from P20 logs."""
import glob,json,os,statistics,sys,collections
root=sys.argv[1]; rows=[]
def load(kind):
 out=[]
 for f in glob.glob(os.path.join(root,f'out.dispatch.rank*.jsonl')):
  out.extend(json.loads(line) for line in open(f))
 return out
records=load('dispatch')
records=[r for r in records if 20<=r.get('step',-1)<=29 and r.get('layer')==3 and r.get('microbatch')==0]
by=collections.defaultdict(dict)
for r in records:
 by[(r['rank'],r['step'])][r['kind'] if r['kind']!='ep_all_to_all' else f"ep_all_to_all_{r['message']}"]=r

def nums(xs):return [int(str(x)) for x in xs] if xs is not None else None
for (rank,step),d in sorted(by.items()):
 payload=d.get('ep_all_to_all_token_payload');probs=d.get('ep_all_to_all_routing_probabilities')
 pre=d.get('dispatch_preprocess_output');post=d.get('dispatch_postprocess_to_expert_input');fc1=d.get('expert_fc1_consumer_host_call')
 rows.append({'rank':rank,'step':step,'dispatch_groups':{k:pre.get(k) for k in ('ep_group','tp_group','tp_ep_group')} if pre else None,
  'metadata_gather':d.get('dispatch_metadata_gather'),
  'payload':payload,'probabilities':probs,
  'postprocess_output':post,'expert_fc1_host_input':fc1,
  'payload_to_expert_storage_pointer_equal':bool(post and fc1 and post['expert_fc1_input']['storage_ptr']==fc1['input']['storage_ptr']),
  'payload_splits_match_probability_splits':bool(payload and probs and nums(payload.get('input_split_sizes_send'))==nums(probs.get('input_split_sizes_send')) and nums(payload.get('output_split_sizes_receive'))==nums(probs.get('output_split_sizes_receive')))} )
summary={'trace_run_root':root,'rank_step_count':len(rows),'ranks':sorted({r['rank'] for r in rows}),
 'steps':sorted({r['step'] for r in rows}),
 'all_rank_steps_have_metadata_payload_probs_postprocess_fc1':all(all(r.get(k) for k in ('metadata_gather','payload','probabilities','postprocess_output','expert_fc1_host_input')) for r in rows),
 'payload_to_fc1_storage_pointer_matches':sum(r['payload_to_expert_storage_pointer_equal'] for r in rows),
 'payload_and_probability_split_vectors_match':sum(r['payload_splits_match_probability_splits'] for r in rows),
 'rank_steps':rows}
messages={}
for name in ('metadata_gather','payload','probabilities'):
 vals=[r[name] for r in rows if r.get(name)]
 if not vals:continue
 first=vals[0]
 messages[name]={
  'group':first.get('group'),'input_shape':first.get('input',{}).get('shape'),
  'input_dtype':first.get('input',{}).get('dtype'),'input_bytes':first.get('input',{}).get('bytes'),
  'output_shape_min_rows':min(v.get('output',{}).get('shape',[0])[0] for v in vals),
  'output_shape_max_rows':max(v.get('output',{}).get('shape',[0])[0] for v in vals),
  'output_dtype':first.get('output',{}).get('dtype'),
  'output_bytes_min':min(v.get('output',{}).get('bytes',0) for v in vals),
  'output_bytes_max':max(v.get('output',{}).get('bytes',0) for v in vals)}
payload=[r['payload'] for r in rows if r.get('payload')]
split_max_over_mean=[]
for v in payload:
 splits=[int(x) for x in v.get('input_split_sizes_send',[])]
 if splits and sum(splits):split_max_over_mean.append(max(splits)/(sum(splits)/len(splits)))
by_step=collections.defaultdict(list)
for r in rows:
 if r.get('payload'):by_step[r['step']].append([int(x) for x in r['payload'].get('input_split_sizes_send',[])])
expert_counts=[]
for step,source_vectors in by_step.items():
 if len(source_vectors)==8 and all(len(v)==8 for v in source_vectors):
  counts=[sum(v[i] for v in source_vectors) for i in range(8)]
  expert_counts.append({'step':step,'routed_assignments_per_expert':counts,
   'max_over_mean':max(counts)/(sum(counts)/len(counts)) if sum(counts) else None,
   'coefficient_of_variation':statistics.pstdev(counts)/statistics.mean(counts) if statistics.mean(counts) else None})
summary['message_summary']=messages
summary['router_load_summary']={'source_split_max_over_source_mean_median':statistics.median(split_max_over_mean) if split_max_over_mean else None,
 'global_assignments_by_expert_and_step':expert_counts,
 'global_expert_max_over_mean_median':statistics.median(x['max_over_mean'] for x in expert_counts) if expert_counts else None,
 'global_expert_max_over_mean_max':max(x['max_over_mean'] for x in expert_counts) if expert_counts else None,
 'all_source_split_sums_match_payload_rows':all(sum(map(int,r['payload'].get('input_split_sizes_send',[])))==r['payload'].get('input',{}).get('shape',[None])[0] for r in rows if r.get('payload')),
 'all_receive_split_sums_match_payload_output_rows':all(sum(map(int,r['payload'].get('output_split_sizes_receive',[])))==r['payload'].get('output',{}).get('shape',[None])[0] for r in rows if r.get('payload'))}
with open(sys.argv[2],'w') as f:json.dump(summary,f,indent=2)
print(json.dumps({k:v for k,v in summary.items() if k!='rank_steps'},indent=2))
