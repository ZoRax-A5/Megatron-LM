#!/usr/bin/env python3
"""Create a compact SVG timeline for one real EP8 Combine × FC1 replay sample."""
import glob
import json
import os
import re
import sqlite3
import sys

analysis_root, trace_root, out_path = sys.argv[1:]
candidate = None
for path in sorted(glob.glob(os.path.join(analysis_root, "small_N3_C2_r*.json"))):
    obj = json.load(open(path))
    for row in obj["instances"]:
        if row["gpu_kernel_overlap"] and row["nccl_kernels"] and row["replay_gemm_kernels"]:
            layers = {k.get("nvtx_layer") for k in row["replay_gemm_kernels"]
                      if any(n["start"] < k["end"] and k["start"] < n["end"] for n in row["nccl_kernels"])}
            if 1 in layers:
                candidate = (path, row)
                break
    if candidate:
        break
if not candidate:
    raise RuntimeError("No N=3 C2 sample with a real FC1/NCCL overlap")

analysis_path, row = candidate
tag = os.path.basename(analysis_path).removesuffix(".json")
trace_db = os.path.join(trace_root, tag, "trace.sqlite")
conn = sqlite3.connect("file:" + os.path.abspath(trace_db) + "?mode=ro", uri=True)
rank, step = row["rank"], row["step"]
labels = {}
for start, end, text in conn.execute(
    "SELECT start,end,text FROM NVTX_EVENTS WHERE text LIKE 'P18_%rank%_step%'"
):
    if end is None:
        continue
    m = re.match(r"P18_(TARGET_COMBINE|REPLAY|COMBINE_CONSUMER)_rank(\d+)_step(\d+)_layer(\d+)?", text or "")
    if m and int(m.group(2)) == rank and int(m.group(3)) == step:
        labels.setdefault((m.group(1), int(m.group(4) or 0)), []).append((start, end))
conn.close()

nccl = row["nccl_kernels"]
gemms = row["replay_gemm_kernels"]
consumer = min((k["start"] for (kind, _), spans in labels.items() if kind == "COMBINE_CONSUMER"
                for _start, _end in spans for k in row.get("consumer_kernels", [])), default=None)
# The analyzer stores consumer launch time as a gap from the local NCCL end.
nccl_end = max(k["end"] for k in nccl)
gap = row.get("nccl_completion_to_first_consumer_kernel_ms")
consumer = nccl_end + gap * 1e6 if gap is not None else None
origin = min([k["start"] for k in nccl] + [k["start"] for k in gemms])
end_time = consumer or max(k["end"] for k in gemms)
span_ms = (end_time-origin)/1e6
width, left, right = 1120, 220, 30
plot_w = width-left-right
scale = plot_w/max(span_ms*1.08, 1.0)
def x(t): return left+(t-origin)/1e6*scale

items = []
def rect(y, start, end, color, label, title=""):
    items.append(f'<rect x="{x(start):.1f}" y="{y}" width="{max(1,x(end)-x(start)):.1f}" height="20" rx="3" fill="{color}"><title>{title or label}</title></rect>')
    items.append(f'<text x="{x(start)+4:.1f}" y="{y+14}" fill="white" font-size="11">{label}</text>')

rows = [("NCCL SendRecv (GPU)", 72), ("FC1 replay layer 1 GEMM", 116),
        ("FC1 replay layer 2 GEMM", 160), ("FC1 replay layer 3 GEMM", 204),
        ("Combine → consumer", 248)]
for label,y in rows: items.append(f'<text x="12" y="{y+14}" font-size="13">{label}</text>')
for k in nccl:
    rect(72,k["start"],k["end"],"#2563eb",f'{(k["end"]-k["start"])/1e6:.3f} ms')
for layer,y in ((1,116),(2,160),(3,204)):
    for k in gemms:
        if k.get("nvtx_layer")==layer:
            rect(y,k["start"],k["end"],"#d97706",f'{(k["end"]-k["start"])/1e6*1000:.0f} μs')
for layer in (1,2,3):
    for start,end in labels.get(("REPLAY",layer),[]):
        rect(292+(layer-1)*22,start,end,"#6b7280",f'L{layer} host prefetch {((end-start)/1e6):.2f} ms')
    if ("REPLAY",layer) in labels:
        items.append(f'<text x="12" y="{306+(layer-1)*22}" font-size="12">Replay host call L{layer}</text>')
if consumer is not None:
    cx=x(consumer)
    items.append(f'<line x1="{cx:.1f}" y1="52" x2="{cx:.1f}" y2="274" stroke="#dc2626" stroke-width="2" stroke-dasharray="6,4"/>')
    items.append(f'<text x="{cx+5:.1f}" y="270" font-size="11" fill="#991b1b">first consumer kernel</text>')
ticks=range(0,int(span_ms)+2)
for ms in ticks:
    t=origin+ms*1e6
    if t <= end_time:
        xx=x(t);items.append(f'<line x1="{xx:.1f}" y1="52" x2="{xx:.1f}" y2="280" stroke="#e5e7eb"/>')
        items.append(f'<text x="{xx:.1f}" y="42" text-anchor="middle" font-size="11">+{ms} ms</text>')
svg=f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="380" viewBox="0 0 {width} 380">
<rect width="100%" height="100%" fill="white"/><text x="12" y="20" font-size="15" font-weight="bold">EP8 Combine × FC1 Replay: {tag}, rank {rank}, step {step}</text>
{''.join(items)}<text x="12" y="365" font-size="11" fill="#555">GPU kernel intervals come from Nsight; grey bars show host NVTX wall ranges, not GPU execution time.</text></svg>'''
os.makedirs(os.path.dirname(out_path),exist_ok=True)
open(out_path,"w").write(svg)
print(json.dumps({"trace":tag,"rank":rank,"step":step,"target_nccl_kernel_ms":row["nccl_residency_ms_union"],
                  "replay_gemm_ms":row["replay_gemm_ms_union"],"overlap_ms":row["gpu_kernel_overlap_ms_union"],
                  "consumer_gap_ms":gap,"svg":out_path},indent=2))
