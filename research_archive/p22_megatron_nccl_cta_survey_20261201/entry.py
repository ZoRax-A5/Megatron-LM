"""Add metadata and NVTX ranges around unmodified Megatron training calls."""

import functools
import json
import os
import runpy
import sys
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.distributed as dist

from megatron.core.distributed import param_and_grad_buffer as buffer
from megatron.core.pipeline_parallel import schedules
from megatron.core.tensor_parallel import mappings
from megatron.core.transformer.transformer_layer import TransformerLayer
from megatron.training import training

RANK = int(os.environ["RANK"])
STATE = {"step": None, "phase": "step_other", "mb": None, "layer": None}
BACKWARD = 0
COUNTS = Counter()
GROUPS = {}
BUCKETS = {}


@contextmanager
def scope(**fields):
    torch.cuda.nvtx.range_push("CTA|" + json.dumps({"rank": RANK, **STATE, **fields}, separators=(",", ":")))
    try:
        yield
    finally:
        torch.cuda.nvtx.range_pop()


@contextmanager
def context(**fields):
    previous = STATE.copy()
    STATE.update(fields)
    try:
        yield
    finally:
        STATE.update(previous)


def group_info(group):
    group = dist.group.WORLD if group is None else group
    if group not in GROUPS:
        GROUPS[group] = dist.get_process_group_ranks(group)
    return GROUPS[group]


def site():
    frame = sys._getframe(2)
    calls = []
    while frame is not None:
        filename = frame.f_code.co_filename
        if "/megatron/" in filename:
            calls.append(f"{Path(filename).name}:{frame.f_code.co_name}:{frame.f_lineno}")
            if len(calls) == 3:
                break
        frame = frame.f_back
    return calls


def call_wrapper(fn, op):
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        if STATE["step"] is None:
            return fn(*args, **kwargs)
        names = {
            "AR": ("tensor",),
            "AG": ("output_tensor", "input_tensor"),
            "RS": ("output", "input"),
            "A2A": ("output", "input"),
        }[op]
        tensors = [args[i] if len(args) > i else kwargs[name] for i, name in enumerate(names)]
        group_at = {"AR": 2, "AG": 2, "RS": 3, "A2A": 4}[op]
        group = kwargs.get("group", args[group_at] if len(args) > group_at else None)
        peers = group_info(group)
        if dist.get_backend(group) != "nccl" or not all(torch.is_tensor(t) for t in tensors):
            return fn(*args, **kwargs)
        sites = site()
        key = (STATE["phase"], STATE["mb"], STATE["layer"], op, tuple(sites), tuple(peers))
        ordinal = COUNTS[key]
        COUNTS[key] += 1
        descriptor = dict(
            kind="comm",
            op=op,
            peers=peers,
            site=sites,
            ordinal=ordinal,
            numel=[t.numel() for t in tensors],
            bytes=[t.numel() * t.element_size() for t in tensors],
            dtype=str(tensors[0].dtype),
        )
        if op == "A2A":
            output_splits = kwargs.get("output_split_sizes", args[2] if len(args) > 2 else None)
            input_splits = kwargs.get("input_split_sizes", args[3] if len(args) > 3 else None)
            if input_splits is not None and len(input_splits):
                descriptor["peer_send_bytes"] = [
                    int(s) * tensors[1].element_size() * tensors[1].shape[1:].numel() for s in input_splits
                ]
            if output_splits is not None and len(output_splits):
                descriptor["peer_recv_bytes"] = [
                    int(s) * tensors[0].element_size() * tensors[0].shape[1:].numel() for s in output_splits
                ]
        with scope(**descriptor):
            return fn(*args, **kwargs)

    return wrapped


def p2p_wrapper(fn):
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        if STATE["step"] is None:
            return fn(*args, **kwargs)
        items = args[0] if args else kwargs["p2p_op_list"]
        if not items:
            return fn(*args, **kwargs)
        sites = site()
        peers = group_info(items[0].group)
        key = ("pipeline", "P2P", tuple(sites), tuple(peers))
        ordinal = COUNTS[key]
        COUNTS[key] += 1
        with (
            context(phase="pipeline"),
            scope(
                kind="comm",
                op="P2P",
                peers=peers,
                site=sites,
                ordinal=ordinal,
                bytes=[item.tensor.numel() * item.tensor.element_size() for item in items],
                dtype=str(items[0].tensor.dtype),
                transfers=[(item.op.__name__, item.peer, list(item.tensor.shape)) for item in items],
            ),
        ):
            return fn(*args, **kwargs)

    return wrapped


def phase_wrapper(fn, phase):
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        global BACKWARD
        if STATE["step"] is None:
            return fn(*args, **kwargs)
        mb = kwargs.get("current_microbatch") if phase == "forward" else BACKWARD
        if phase == "backward":
            BACKWARD += 1
        with context(phase=phase, mb=mb), scope(kind="phase"):
            return fn(*args, **kwargs)

    return wrapped


def layer_wrapper(fn):
    @functools.wraps(fn)
    def wrapped(layer, *args, **kwargs):
        with context(layer=layer.layer_number):
            return fn(layer, *args, **kwargs)

    return wrapped


def bucket_wrapper(fn, name):
    @functools.wraps(fn)
    def wrapped(bucket_group, *args, **kwargs):
        if STATE["step"] is None:
            return fn(bucket_group, *args, **kwargs)
        if bucket_group not in BUCKETS:
            BUCKETS[bucket_group] = len(BUCKETS)
        with scope(kind="bucket", bucket=BUCKETS[bucket_group], name=name):
            return fn(bucket_group, *args, **kwargs)

    return wrapped


def step_wrapper(fn):
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        global BACKWARD
        step = kwargs["iteration"]
        if step == 0:
            return fn(*args, **kwargs)
        BACKWARD = 0
        COUNTS.clear()
        optimizer = args[3]
        original = optimizer.step

        def observed(*opt_args, **opt_kwargs):
            with context(phase="optimizer"), scope(kind="phase"):
                return original(*opt_args, **opt_kwargs)

        optimizer.step = observed
        try:
            with context(step=step), scope(kind="step"):
                return fn(*args, **kwargs)
        finally:
            optimizer.step = original

    return wrapped


training.train_step = step_wrapper(training.train_step)
schedules.forward_step = phase_wrapper(schedules.forward_step, "forward")
schedules.backward_step = phase_wrapper(schedules.backward_step, "backward")
TransformerLayer.forward = layer_wrapper(TransformerLayer.forward)
for name, op in (
    ("all_gather_into_tensor", "AG"),
    ("reduce_scatter_tensor", "RS"),
    ("all_reduce", "AR"),
    ("all_to_all_single", "A2A"),
):
    setattr(dist, name, call_wrapper(getattr(dist, name), op))
dist.batch_isend_irecv = p2p_wrapper(dist.batch_isend_irecv)
for module in (buffer, mappings):
    module.dist_all_gather_func = dist.all_gather_into_tensor
    module.dist_reduce_scatter_func = dist.reduce_scatter_tensor
for name in ("start_grad_sync", "start_param_sync"):
    cls = buffer._ParamAndGradBucketGroup
    setattr(cls, name, bucket_wrapper(getattr(cls, name), name))

delegate = Path(os.environ["CTA_REPO"]) / "pretrain_gpt.py"
if os.environ.get("AB_CONVERTED"):
    sys.path.insert(0, str(Path(os.environ["CTA_BENCH"]) / "qwen4b_ab"))
    import load_weights  # noqa: F401
sys.argv[0] = str(delegate)
runpy.run_path(str(delegate), run_name="__main__")
