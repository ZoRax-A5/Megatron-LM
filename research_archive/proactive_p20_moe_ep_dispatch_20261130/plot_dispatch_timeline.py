#!/usr/bin/env python3
"""Plot selected GPU-kernel intervals from one rank/step in each trace."""
import json, os, sys
import matplotlib.pyplot as plt

root=sys.argv[1]; out=sys.argv[2]
fig,axs=plt.subplots(2,1,figsize=(10,4.8),sharex=True,constrained_layout=True)
for ax,mode in zip(axs,('Cdispatch_r3','Cserial-dispatch_r3')):
    p=os.path.join(root,f'layer1_{mode}.json'); data=json.load(open(p))
    row=next(r for r in data['rank_step_rows'] if r['rank']==0 and r['step']==20)
    origin=min(k['start'] for k in row['payload_nccl'])
    lanes=[]
    for key,label,color in [('payload_nccl','Token payload A2A','#3977b8'),
                            ('replay_gemm_kernels','Layer 1 FC1 Replay','#df8b2d'),
                            ('probabilities_nccl','Routing probabilities A2A','#6f9e54')]:
        ks=row[key]
        for k in ks:
            lanes.append((label,(k['start']-origin)/1e6,(k['end']-k['start'])/1e6,color))
    fc=row.get('first_expert_fc1_gemm')
    if fc: lanes.append(('Layer 3 Expert FC1 first GEMM',(fc['start']-origin)/1e6,(fc['end']-fc['start'])/1e6,'#875aa5'))
    labels=[]
    for i,(label,start,dur,color) in enumerate(lanes):
        ax.barh(i,dur,left=start,height=.58,color=color)
        labels.append(label)
    ax.set_yticks(range(len(labels)),labels,fontsize=8)
    ax.set_title(f'{mode.replace("_r3", "")} · rank 0 · step 20',loc='left',fontsize=9)
    ax.grid(axis='x',alpha=.25)
    ax.axvline(0,color='black',lw=.7,alpha=.5)
axs[-1].set_xlabel('GPU timeline relative to first token-payload NCCL kernel (ms)')
fig.savefig(out,format='svg')
