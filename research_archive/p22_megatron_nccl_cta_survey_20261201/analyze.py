"""Join Megatron NVTX call metadata, CUPTI launch geometry, and NCCL tuning evidence."""

import argparse
import gzip
import json
import re
import sqlite3
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path

TUNING = re.compile(
    r"(AllGather|ReduceScatter|AllReduce): (\d+) Bytes -> Algo (\w+) proto (\w+) channel\{Lo\.\.Hi\}=\{(\d+)\.\.(\d+)\}"
)
NAMES = {"AllGather": "AG", "ReduceScatter": "RS", "AllReduce": "AR"}
OP_FROM_NAME = {**NAMES, "SendRecv": "SENDRECV", "Broadcast": "BCAST"}


def ranges(db):
    by_process = defaultdict(list)
    for start, end, text, tid in db.execute(
        "SELECT start,end,text,globalTid FROM NVTX_EVENTS WHERE text LIKE 'CTA|%' AND end IS NOT NULL"
    ):
        by_process[tid >> 24].append((start, end, tid, json.loads(text[4:])))
    for items in by_process.values():
        items.sort(key=lambda row: row[0])
    return by_process


def kernel_rows(db):
    by_id = defaultdict(list)
    for start, tid, correlation in db.execute(
        """SELECT r.start,r.globalTid,r.correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME r
        JOIN StringIds s ON s.id=r.nameId WHERE s.value LIKE '%LaunchKernel%'"""
    ):
        by_id[tid >> 24, correlation].append((start, tid))
    for start, end, name, pid, cid, dev, stream, gx, gy, gz, bx, by, bz in db.execute(
        """SELECT k.start,k.end,s.value,k.globalPid,k.correlationId,k.deviceId,k.streamId,
        k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
        WHERE s.value LIKE 'nccl%' ORDER BY k.start"""
    ):
        prior = [(t, tid) for t, tid in by_id[pid >> 24, cid] if t <= start]
        api, tid = max(prior, default=(None, None))
        op = next((v for label, v in OP_FROM_NAME.items() if label in name), "UNKNOWN")
        yield dict(
            start=start,
            end=end,
            name=name,
            pid=pid >> 24,
            gpu=dev,
            stream=stream,
            api=api,
            tid=tid,
            op=op,
            grid=[gx, gy, gz],
            ctas=gx * gy * gz,
            block=[bx, by, bz],
        )


def compatible(kernel, meta):
    return meta["op"] == kernel["op"] or (meta["op"] in {"A2A", "P2P"} and kernel["op"] == "SENDRECV")


def attribute(k, items):
    if k["api"] is None:
        return None, None, "no_launch"
    same = [x for x in items if x[0] <= k["api"] <= x[1] and x[2] == k["tid"]]
    launches = [x for x in same if x[3]["kind"] == "comm" and compatible(k, x[3])]
    bucket = next((x for x in reversed(same) if x[3]["kind"] == "bucket"), None)
    if len(launches) == 1:
        return launches[0][3], bucket, "direct"
    if bucket and not launches:
        calls = [
            m
            for b, e, tid, m in items
            if bucket[0] <= b <= e <= bucket[1]
            and e <= k["api"]
            and tid == k["tid"]
            and m["kind"] == "comm"
            and compatible(k, m)
        ]
        if len(calls) == 1:
            return calls[0], bucket, "single_call_bucket"
    known_phase = next((x[3] for x in reversed(same) if x[3]["kind"] in ("phase", "step")), None)
    return known_phase, bucket, "unmatched"


def read_tuning(directory):
    counts = Counter()
    for path in sorted(directory.glob("nccl.*.log")):
        with path.open(errors="replace") as file:
            for line in file:
                match = TUNING.search(line)
                if match:
                    name, count, algo, proto, first, last = match.groups()
                    counts[(NAMES[name], int(count), int(last) - int(first) + 1, algo, proto)] += 1
    return counts


def add_tuning(row, options):
    if "bytes" not in row or row["op"] not in {"AG", "RS", "AR"}:
        return
    # NCCL logs per-rank send count for AG, receive count for RS, and full count for AR.
    bytes_ = row["bytes"][1 if row["op"] == "AG" else 0]
    candidates = options.get((row["op"], bytes_, row["ctas"]), set())
    row["nccl_tuning_bytes"] = bytes_
    row["tuning_candidates"] = [list(x) for x in sorted(candidates)]
    if len(candidates) == 1:
        row["algorithm"], row["protocol"] = next(iter(candidates))


def survey(directory):
    tuning = read_tuning(directory)
    options = defaultdict(set)
    for op, count, cta, algo, proto in tuning:
        options[op, count, cta].add((algo, proto))
    captured = []
    with sqlite3.connect((directory / "trace.sqlite").resolve().as_uri() + "?mode=ro", uri=True) as db:
        marks = ranges(db)
        starts = {p: [x[0] for x in items] for p, items in marks.items()}
        step_ranges = {p: [x for x in items if x[3]["kind"] == "step"] for p, items in marks.items()}
        for kernel in kernel_rows(db):
            pid = kernel["pid"]
            time = kernel["api"] if kernel["api"] is not None else kernel["start"]
            step = next((x for x in step_ranges.get(pid, ()) if x[0] <= time <= x[1]), None)
            if not step:
                continue
            left = bisect_right(starts[pid], step[0]) - 1
            right = bisect_right(starts[pid], time)
            meta, bucket, match = attribute(kernel, marks[pid][left:right])
            row = {**kernel, **step[3], "op": kernel["op"], "match": match}
            if meta:
                row.update(meta)
            if bucket:
                row["bucket"] = bucket[3]["bucket"]
                row["bucket_type"] = bucket[3]["name"]
            row["algorithm"] = None
            row["protocol"] = None
            add_tuning(row, options)
            captured.append(row)
    return captured, [[*key, n] for key, n in sorted(tuning.items())]


def key(row, keep_step=False, keep_mb=True):
    fields = ["rank", "phase", "layer", "op", "site", "ordinal", "peers", "dtype", "bucket", "bucket_type"]
    if keep_mb:
        fields.append("mb")
    if keep_step:
        fields.append("step")
    direction = [item[:2] for item in row.get("transfers", ())]
    return json.dumps([*(row.get(field) for field in fields), direction], separators=(",", ":"))


def summarize(rows):
    totals = defaultdict(Counter)
    site_totals = defaultdict(Counter)
    coverage = Counter()
    strata = defaultdict(list)
    same_call = defaultdict(list)
    mb_sets = defaultdict(list)
    for row in rows:
        phase, op = row["phase"], row["op"]
        totals[f"{phase}/{op}"][row["ctas"]] += 1
        coverage[op, row["match"], bool(row["protocol"])] += 1
        if row["match"] not in {"direct", "single_call_bucket"}:
            continue
        code = next(
            (s.rsplit(":", 1)[0] for s in row["site"] if s.startswith("token_dispatcher.py:")),
            row["site"][0] if row["site"] else "",
        )
        site_totals[f"{phase}/{op}/{row['dtype']}/{code}"][row["ctas"]] += 1
        strata[(phase, op, row["dtype"], tuple(row["site"]), tuple(row["peers"]))].append(row)
        same_call[key(row)].append(row)
        if row["mb"] is not None:
            mb_sets[key(row, keep_step=True, keep_mb=False)].append(row)

    def compare(groups, by):
        result = defaultdict(Counter)
        examples = []
        observed = {r["step"] for r in rows}
        for group in groups.values():
            indexes = {r[by] for r in group}
            if len(indexes) != len(group) or len(indexes) < 2 or (by == "step" and indexes != observed):
                continue
            first = group[0]
            op = first["op"]
            ctas = {r["ctas"] for r in group}
            sizes = {tuple(r["bytes"]) for r in group}
            splits = {(tuple(r.get("peer_send_bytes", ())), tuple(r.get("peer_recv_bytes", ()))) for r in group}
            count = result[first["phase"] + "/" + op]
            count["matched"] += 1
            count["message_varies"] += len(sizes) > 1
            count["split_varies"] += len(splits) > 1
            count["cta_varies"] += len(ctas) > 1
            at_size = defaultdict(set)
            for r in group:
                at_size[tuple(r["bytes"])].add(r["ctas"])
            count["same_bytes_different_cta"] += any(len(value) > 1 for value in at_size.values())
            if len(ctas) > 1:
                count["cta_varies_and_message_varies"] += len(sizes) > 1
                examples.append(
                    [
                        {
                            k: r.get(k)
                            for k in (
                                "step",
                                "mb",
                                "rank",
                                "phase",
                                "layer",
                                "op",
                                "dtype",
                                "ordinal",
                                "site",
                                "bytes",
                                "peer_send_bytes",
                                "peer_recv_bytes",
                                "ctas",
                            )
                        }
                        for r in group
                    ]
                )
        return result, examples[:40]

    steps, step_examples = compare(same_call, "step")
    micro, mb_examples = compare(mb_sets, "mb")
    signatures = [
        {
            "phase": ph,
            "op": op,
            "dtype": dt,
            "site": code,
            "peers": peers,
            "ctas": dict(Counter(x["ctas"] for x in group)),
            "bytes_min_max_by_operand": [[min(vals), max(vals)] for vals in zip(*(x["bytes"] for x in group))],
            "algorithm_protocol": [
                [*pair, n] for pair, n in Counter((x["algorithm"], x["protocol"]) for x in group).items()
            ],
            "threads_per_block": dict(Counter(x["block"][0] * x["block"][1] * x["block"][2] for x in group)),
        }
        for (ph, op, dt, code, peers), group in sorted(strata.items())
    ]
    return dict(
        signatures=signatures,
        ctas_by_phase=totals,
        ctas_by_site=site_totals,
        attribution=[[*k, v] for k, v in sorted(coverage.items())],
        matched_across_steps=steps,
        matched_across_microbatches=micro,
        cta_change_examples_steps=step_examples,
        cta_change_examples_microbatches=mb_examples,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()
    rows, tuning = survey(args.directory)
    if not rows:
        raise RuntimeError("No NCCL kernels attributed to marked training steps")
    with gzip.open(args.output, "wt") as out:
        json.dump(rows, out, separators=(",", ":"))
    args.summary.write_text(json.dumps(dict(**summarize(rows), tuning=tuning), indent=2) + "\n")


if __name__ == "__main__":
    main()
