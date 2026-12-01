#!/usr/bin/env python3
"""Measure matched NCCL and BF16 GEMM CUDA graphs on one node."""

import argparse
import ctypes as ct
import gzip
import json
import os
import random
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

MODES = ("comm", "gemm", "serial_cg", "serial_gc", "overlap")
CONFIG = json.loads(Path(__file__).with_name("matrix.json").read_text())


class TimingEvent:
    """CUDA graph event with an externally readable device timestamp."""

    runtime = ct.CDLL("libcudart.so.12")

    def __init__(self):
        self.handle = ct.c_void_p()
        self.check(self.runtime.cudaEventCreate(ct.byref(self.handle)))

    @staticmethod
    def check(code):
        if code:
            raise RuntimeError(f"CUDA Runtime error {code}")

    def record(self):
        # cudaEventRecordExternal retains a real timestamp node in the graph.
        stream = ct.c_void_p(torch.cuda.current_stream().cuda_stream)
        self.check(self.runtime.cudaEventRecordWithFlags(self.handle, stream, ct.c_uint(1)))

    def us_to(self, end):
        ms = ct.c_float()
        self.check(self.runtime.cudaEventElapsedTime(ct.byref(ms), self.handle, end.handle))
        return ms.value * 1000

    def close(self):
        self.check(self.runtime.cudaEventDestroy(self.handle))


class Payload:
    """Use exact BF16 rank/destination markers for full output checks."""

    def __init__(self, op, mib, rank, size, device):
        self.op, self.rank, self.size = op, rank, size
        dtype = torch.bfloat16
        count = int(mib * 2**19)
        assert count % (2 * size) == 0
        self.send = torch.empty(count, device=device, dtype=dtype)
        self.recv = torch.empty_like(self.send)
        self.expected = torch.empty_like(self.recv)
        self.send.fill_(rank + 1)
        if op == "ag":
            self.send = self.send[: count // size]
            for src, chunk in enumerate(self.expected.chunk(size)):
                chunk.fill_(src + 1)
        elif op == "rs":
            self.recv = self.recv[: count // size]
            self.expected = self.expected[: count // size]
            for dst, chunk in enumerate(self.send.chunk(size)):
                chunk.fill_(rank + dst + 1)
            self.expected.fill_(size * (size + 1) // 2 + rank * size)
        elif op == "ar":
            self.recv = self.send
            self.expected.fill_(size * (size + 1) // 2)
        elif op in ("a2a", "a2av"):
            base = count // size

            def split(src, dst):
                if op == "a2a":
                    return base
                # Two rotating hot destinations. Rows and columns retain total bytes.
                offset = (dst - src) % size
                if offset == 1:
                    return base * 3 // 2
                if offset == 2:
                    return base // 2
                return base

            self.input_splits = [split(rank, dst) for dst in range(size)]
            self.output_splits = [split(src, rank) for src in range(size)]
            for dst, chunk in enumerate(self.send.split(self.input_splits)):
                chunk.fill_(rank * size + dst + 1)
            for src, chunk in enumerate(self.expected.split(self.output_splits)):
                chunk.fill_(src * size + rank + 1)
        elif op == "p2p":
            self.expected.fill_(rank if rank % 2 else rank + 1)
        else:
            raise ValueError(op)
        self.template = self.send.clone()

    def submit(self):
        op = self.op
        if op == "ag":
            work = dist.all_gather_into_tensor(self.recv, self.send, async_op=True)
        elif op == "rs":
            work = dist.reduce_scatter_tensor(self.recv, self.send, async_op=True)
        elif op == "ar":
            work = dist.all_reduce(self.send, async_op=True)
        elif op in ("a2a", "a2av"):
            work = dist.all_to_all_single(self.recv, self.send, self.output_splits, self.input_splits, async_op=True)
        else:
            send = self.rank % 2 == 0
            operation = dist.P2POp(dist.isend if send else dist.irecv, self.send if send else self.recv, self.rank ^ 1)
            for request in dist.batch_isend_irecv([operation]):
                request.wait()
            return
        work.wait()

    def validate(self):
        if self.op != "p2p" or self.rank % 2:
            assert torch.equal(self.recv, self.expected), (self.op, self.rank)


class Trial:
    """Capture explicit fork, optional serialization, and completion join."""

    def __init__(self, mode, payload, gemm, origin, streams, delay, rendezvous):
        comm, compute = streams
        self.graph = torch.cuda.CUDAGraph()
        self.t = {name: TimingEvent() for name in ("start", "cb", "ce", "gb", "ge", "end")}
        self.has_comm = mode != "gemm"
        self.has_gemm = mode != "comm"
        with torch.cuda.graph(self.graph, stream=origin):
            dist.all_reduce(rendezvous, async_op=True).wait()
            self.t["start"].record()
            first = "g" if mode == "serial_gc" else "c"
            for task in (first, "c" if first == "g" else "g"):
                if task == "c" and self.has_comm:
                    with torch.cuda.stream(comm):
                        comm.wait_stream(compute if mode == "serial_gc" else origin)
                        self.t["cb"].record()
                        payload.submit()
                        self.t["ce"].record()
                if task == "g" and self.has_gemm:
                    with torch.cuda.stream(compute):
                        compute.wait_stream(comm if mode == "serial_cg" else origin)
                        if mode == "overlap" and delay:
                            torch.cuda._sleep(delay)
                        self.t["gb"].record()
                        gemm()
                        self.t["ge"].record()
            if self.has_comm:
                origin.wait_stream(comm)
            if self.has_gemm:
                origin.wait_stream(compute)
            self.t["end"].record()

    def times(self):
        start = self.t["start"]
        result = {"joint": start.us_to(self.t["end"])}
        for prefix, enabled in (("c", self.has_comm), ("g", self.has_gemm)):
            if enabled:
                begin, end = self.t[prefix + "b"], self.t[prefix + "e"]
                result[prefix] = begin.us_to(end)
                result[prefix + "_offset"] = start.us_to(begin)
                result[prefix + "_finish"] = start.us_to(end)
        return result

    def close(self):
        self.graph.reset()
        for event in self.t.values():
            event.close()


def run_case(case, args, rank, size, device, host_group, streams):
    op, mib, shape = case[:3]
    delay = case[3] if len(case) == 4 else 0
    label = f"{op}-{mib}-{shape}-{delay}"
    m, n, k = CONFIG["shapes"][shape]
    payload = Payload(op, mib, rank, size, device)
    generator = torch.Generator(device=device).manual_seed(101 + rank)
    x = torch.randn((m, k), device=device, dtype=torch.bfloat16, generator=generator)
    w = torch.randn((n, k), device=device, dtype=torch.bfloat16, generator=generator)
    y = torch.empty((m, n), device=device, dtype=torch.bfloat16)
    origin, comm, compute = streams

    rendezvous = torch.zeros(1, device=device, dtype=torch.int32)

    def gemm():
        torch.mm(x, w.T, out=y)

    # Independent FP32 reference rounded once to the BF16 output format.
    reference = (x.float() @ w.float().T).bfloat16()
    torch.cuda.synchronize()
    screen_prewarm = args.matrix == "screen"
    if not screen_prewarm:
        dist.all_reduce(rendezvous, async_op=True).wait()
        torch.cuda.synchronize()
    for _ in range(8):
        if screen_prewarm:
            dist.all_reduce(rendezvous, async_op=True).wait()
        with torch.cuda.stream(comm):
            payload.send.copy_(payload.template)
            payload.submit()
        with torch.cuda.stream(compute):
            gemm()
        if not screen_prewarm:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    dist.barrier(group=host_group)
    trials = {mode: Trial(mode, payload, gemm, origin, (comm, compute), delay, rendezvous) for mode in MODES}
    rng = random.Random(args.repeat)
    initial_order = rng.sample(MODES, len(MODES))
    rows, checks = [], {}
    for i in range(args.warmup + args.samples):
        offset = i % len(MODES)
        order = initial_order[offset:] + initial_order[:offset]
        if (i // len(MODES)) % 2:
            order.reverse()
        for position, mode in enumerate(order):
            trial = trials[mode]
            payload.send.copy_(payload.template)
            if i == 0:
                if payload.recv is not payload.send:
                    payload.recv.fill_(float("nan"))
                y.fill_(float("nan"))
            torch.cuda.current_stream().synchronize()
            dist.barrier(group=host_group)
            profile = args.trace and i >= args.warmup
            if profile:
                torch.cuda.nvtx.range_push(f"P21:{label}:{mode}:{rank}:{i - args.warmup}")
            submit = time.monotonic_ns()
            trial.graph.replay()
            torch.cuda.current_stream().synchronize()
            if profile:
                torch.cuda.nvtx.range_pop()
            if i == 0:
                if trial.has_comm:
                    payload.validate()
                if trial.has_gemm:
                    torch.testing.assert_close(y.float(), reference.float(), rtol=0.008, atol=0.015625)
                checks[mode] = True
            if i >= args.warmup:
                rows.append(
                    dict(mode=mode, sample=i - args.warmup, position=position, submit_ns=submit, **trial.times())
                )
    dist.barrier(group=host_group)
    for trial in trials.values():
        trial.close()
    return {"case": case, "shape_mnk": [m, n, k], "rows": rows, "checks": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", default="screen")
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--case", nargs=3, action="append", metavar=("OP", "MIB", "SHAPE"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    timeout = timedelta(seconds=90)
    dist.init_process_group("nccl", device_id=device, timeout=timeout)
    host_group = dist.new_group(backend="gloo", timeout=timeout)
    size = dist.get_world_size()
    assert size == int(os.environ["LOCAL_WORLD_SIZE"])
    streams = tuple(torch.cuda.Stream() for _ in range(3))
    cases = [[op, float(mib), shape] for op, mib, shape in args.case] if args.case else CONFIG[args.matrix].copy()
    random.Random(args.repeat).shuffle(cases)
    results = [run_case(case, args, rank, size, device, host_group, streams) for case in cases]
    args.output.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.output / f"rank{rank}.json.gz", "wt") as file:
        json.dump(
            dict(
                rank=rank,
                size=size,
                repeat=args.repeat,
                trace=args.trace,
                config=args.matrix,
                warmup=args.warmup,
                cases=results,
            ),
            file,
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
