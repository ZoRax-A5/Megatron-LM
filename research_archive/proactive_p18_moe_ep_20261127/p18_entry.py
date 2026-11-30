"""P18 fixed-candidate EP8 FC1 replay experiment; default mode is unmodified C0."""
import json
import os
import runpy
import threading
import time
import weakref
from contextlib import nullcontext

import torch
import megatron.training.training as training
from megatron.core.timers import Timer
from megatron.core.tensor_parallel.random import (
    CheckpointFunction,
    ProactiveCheckpoint,
    assert_no_live_proactive_recompute_checkpoints,
    get_proactive_recompute_context,
    proactive_recompute_context,
)
from megatron.core.transformer.moe.experts import TEGroupedMLP
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher


mode = os.getenv("P18_MODE", "C0")
n_replays = int(os.getenv("P18_N", "1"))
trace = os.getenv("P18_TRACE", "0") == "1"
rank = int(os.getenv("RANK", "0"))
out = os.getenv("P18_OUTPUT", "/tmp/p18")
selected_layers = set(range(1, n_replays + 1))
handles = {}
layer_mb_calls = {}
current_step = {"value": None}
step_timing_rows = []
lifecycle_rows = []
call_rows = []
consumer_rows = []
target_combine_rows = []
tls = threading.local()
replay_stream = None

valid_modes = {"C0", "Cnoop", "C1serial", "C2noop", "C2serial-stream", "C2"}
if mode not in valid_modes:
    raise ValueError(f"Unsupported P18 mode: {mode}")
if n_replays < 0 or n_replays > 3:
    raise ValueError(f"P18_N must be in 0..3, got {n_replays}")


def nvtx(label):
    return torch.cuda.nvtx.range(label) if trace else nullcontext()


old_layer_forward = MoELayer.forward
old_combine = MoEAlltoAllTokenDispatcher.token_combine
old_combine_postprocess = MoEAlltoAllTokenDispatcher.combine_postprocess
old_expert_forward = TEGroupedMLP.forward
old_train_step = training.train_step
old_train_log = training.training_log
old_timer_elapsed = Timer.elapsed
old_checkpoint_init = ProactiveCheckpoint.__init__
old_checkpoint_backward = ProactiveCheckpoint._backward_replay
old_checkpoint_function_forward = CheckpointFunction.forward
old_checkpoint_function_backward = CheckpointFunction.backward


def layer_forward(self, *args, **kwargs):
    layer_id = self.layer_number
    mb = layer_mb_calls.get(layer_id, 0)
    layer_mb_calls[layer_id] = mb + 1
    active = mode != "C0" and layer_id in selected_layers and mb == 0
    self.experts.p17_proactive_fc1 = active
    self.experts.p17_layer = layer_id
    self.experts.p17_fc1_prefetch = schedule_handle
    self.token_dispatcher.p18_target_combine = layer_id == 3 and mb == 0
    with proactive_recompute_context(step=current_step["value"], microbatch=mb):
        return old_layer_forward(self, *args, **kwargs)


def expert_forward(self, *args, **kwargs):
    previous = getattr(tls, "layer", None)
    tls.layer = getattr(self, "p17_layer", None)
    try:
        return old_expert_forward(self, *args, **kwargs)
    finally:
        tls.layer = previous


def schedule_handle(handle):
    layer_id = handle.metadata.get("layer_number")
    key = (int(current_step["value"]), layer_id, 0)
    if key in handles:
        raise RuntimeError(f"duplicate P18 checkpoint identity: {key}")
    ready = torch.cuda.Event(enable_timing=False)
    ready.record(torch.cuda.current_stream())
    handle.p18_key = key
    handle.p18_ready = ready
    handle.p18_done = None
    handles[key] = handle


def target_prefetch(handle, site):
    with nvtx(f"P18_REPLAY_rank{rank}_step{handle.p18_key[0]}_layer{handle.p18_key[1]}_mb0_{mode}"):
        return handle.prefetch(trigger_site=site)


def token_combine(self, *args, **kwargs):
    target = getattr(self, "p18_target_combine", False)
    step = current_step["value"]
    scope = f"P18_TARGET_COMBINE_rank{rank}_step{step}_layer3_mb0_{mode}" if target else None
    with nvtx(scope) if scope else nullcontext():
        output = old_combine(self, *args, **kwargs)

    if not target:
        return output

    local_handles = [handles[(int(step), layer_id, 0)] for layer_id in sorted(selected_layers)
                     if (int(step), layer_id, 0) in handles]
    if mode == "C1serial":
        for handle in local_handles:
            target_prefetch(handle, "P18_C1serial_after_combine")
            handle.p18_done = torch.cuda.Event(enable_timing=False)
            handle.p18_done.record(torch.cuda.current_stream())
    elif mode in {"C2", "C2noop", "C2serial-stream"}:
        global replay_stream
        if replay_stream is None:
            replay_stream = torch.cuda.Stream()
        compute_stream = torch.cuda.current_stream()
        combine_done = None
        if mode == "C2serial-stream":
            combine_done = torch.cuda.Event(enable_timing=False)
            combine_done.record(compute_stream)
        for handle in local_handles:
            if combine_done is not None:
                replay_stream.wait_event(combine_done)
            replay_stream.wait_event(handle.p18_ready)
            with torch.cuda.stream(replay_stream):
                for tensor in handle._inputs:
                    tensor.record_stream(replay_stream)
                if mode != "C2noop":
                    target_prefetch(handle, f"P18_{mode}_after_combine")
                handle.p18_done = torch.cuda.Event(enable_timing=False)
                handle.p18_done.record(replay_stream)
    elif mode in {"C0", "Cnoop"}:
        pass

    target_combine_rows.append({
        "rank": rank,
        "step": step,
        "mode": mode,
        "n_replays": len(local_handles),
        "ep_group_ranks": torch.distributed.get_process_group_ranks(self.ep_group),
        "input_splits": list(self.input_splits),
        "output_splits": list(self.output_splits),
        "input_shape": list(args[0].shape) if args and torch.is_tensor(args[0]) else None,
        "input_dtype": str(args[0].dtype) if args and torch.is_tensor(args[0]) else None,
        "input_bytes": args[0].numel() * args[0].element_size() if args and torch.is_tensor(args[0]) else None,
        "output_pointer": output.data_ptr() if torch.is_tensor(output) else None,
        "output_shape": list(output.shape) if torch.is_tensor(output) else None,
    })
    return output


def combine_postprocess(self, states, *args, **kwargs):
    target = getattr(self, "p18_target_combine", False)
    if target:
        consumer_rows.append({
            "rank": rank,
            "step": current_step["value"],
            "same_pointer": getattr(self, "p18_output_pointer", None) == states.data_ptr(),
            "input_pointer": states.data_ptr(),
        })
    scope = f"P18_COMBINE_CONSUMER_rank{rank}_step{current_step['value']}_layer3_mb0_{mode}" if target else None
    with nvtx(scope) if scope else nullcontext():
        return old_combine_postprocess(self, states, *args, **kwargs)


def observe_combine(self, *args, **kwargs):
    output = token_combine(self, *args, **kwargs)
    if getattr(self, "p18_target_combine", False):
        self.p18_output_pointer = output.data_ptr()
    return output


def checkpoint_backward(self, *args, **kwargs):
    key = getattr(self, "p18_key", None)
    if key is None:
        return old_checkpoint_backward(self, *args, **kwargs)
    current = torch.cuda.current_stream()
    if self.p18_done is not None:
        current.wait_event(self.p18_done)
    if mode in {"C2", "C2serial-stream", "C2noop"}:
        replay_stream.wait_stream(current)
        for grad in args[0]:
            if torch.is_tensor(grad):
                grad.record_stream(replay_stream)
    cache_graph_present = self._cached_outputs is not None and any(
        torch.is_tensor(x) and x.grad_fn is not None for x in self._cached_outputs
    )
    parameter_versions = [p._version for p in self.parameters]
    try:
        with nvtx(f"P18_ACTIVE_BACKWARD_step{key[0]}_layer{key[1]}"):
            return old_checkpoint_backward(self, *args, **kwargs)
    finally:
        if mode in {"C2", "C2serial-stream", "C2noop"}:
            current.wait_stream(replay_stream)
        lifecycle_rows.append({
            "rank": rank,
            "key": key,
            "calls": self.p18_calls,
            "descriptors": self.p18_inputs,
            "parameter_versions_at_consume": parameter_versions,
            "cached_grad_fn_at_consume": cache_graph_present,
            "state": self.state,
            "cache_bytes_after_consume": self.cache_bytes,
            "released": self._cached_outputs is None and self._cached_inputs is None and self._inputs is None,
        })
        if handles.pop(key, None) is not self:
            raise RuntimeError(f"P18 checkpoint identity mismatch for {key}")


def checkpoint_init(self, *args, **kwargs):
    old_checkpoint_init(self, *args, **kwargs)
    self.p18_calls = []
    self.p18_inputs = []
    self.p18_run_function = self.run_function
    ref = weakref.ref(self)

    def counted_run_function(*inputs):
        current = ref()
        context = get_proactive_recompute_context()
        phase = "forward" if not torch.is_grad_enabled() else (
            "prefetch" if current.state == "prefetch_submitted" else "backward"
        )
        desc = {
            "phase": phase,
            "step": context.get("step"),
            "microbatch": context.get("microbatch"),
            "inputs": [
                {"pointer": x.data_ptr(), "shape": list(x.shape), "version": x._version}
                for x in inputs if torch.is_tensor(x)
            ],
            "parameter_versions": [p._version for p in current.parameters],
            "rng_saved": current._rng_states is not None,
        }
        current.p18_calls.append(phase)
        current.p18_inputs.append(desc)
        label = f"P18_FC1_{phase}_rank{rank}_step{context.get('step')}_layer{current.metadata.get('layer_number')}_mb{context.get('microbatch')}"
        with nvtx(label):
            return current.p18_run_function(*inputs)

    self.run_function = counted_run_function


def native_checkpoint_forward(ctx, function, distribute, *args):
    if getattr(tls, "layer", None) in selected_layers and get_proactive_recompute_context().get("microbatch") == 0:
        with nvtx(f"P18_NATIVE_FC1_FORWARD_layer{getattr(tls, 'layer', None)}"):
            return old_checkpoint_function_forward(ctx, function, distribute, *args)
    return old_checkpoint_function_forward(ctx, function, distribute, *args)


def native_checkpoint_backward(ctx, *args):
    return old_checkpoint_function_backward(ctx, *args)


def train_step(*args, **kwargs):
    if handles:
        raise RuntimeError(f"stale P18 handles before step: {sorted(handles)}")
    current_step["value"] = int(kwargs.get("iteration", -1))
    layer_mb_calls.clear()
    result = old_train_step(*args, **kwargs)
    if handles:
        raise RuntimeError(f"unconsumed P18 handles after step: {sorted(handles)}")
    assert_no_live_proactive_recompute_checkpoints()
    return result


active_log_iteration = {"value": None}


def training_log(*args, **kwargs):
    active_log_iteration["value"] = args[3] if len(args) > 3 else kwargs.get("iteration")
    return old_train_log(*args, **kwargs)


def timer_elapsed(self, reset=True, barrier=False):
    value = old_timer_elapsed(self, reset=reset, barrier=barrier)
    if self.name == "interval-time" and barrier and active_log_iteration["value"] is not None:
        step_timing_rows.append({
            "rank": rank,
            "iteration": int(active_log_iteration["value"]),
            "interval_seconds": value,
            "barrier": bool(barrier),
            "timer_elapsed_scope": "Megatron interval-time, including its existing end barrier and CUDA synchronize",
        })
    return value


MoELayer.forward = layer_forward
TEGroupedMLP.forward = expert_forward
MoEAlltoAllTokenDispatcher.token_combine = observe_combine
MoEAlltoAllTokenDispatcher.combine_postprocess = combine_postprocess
ProactiveCheckpoint.__init__ = checkpoint_init
ProactiveCheckpoint._backward_replay = checkpoint_backward
CheckpointFunction.forward = staticmethod(native_checkpoint_forward)
CheckpointFunction.backward = staticmethod(native_checkpoint_backward)
training.train_step = train_step
training.training_log = training_log
Timer.elapsed = timer_elapsed

entry = (
    "research_archive/proactive_p18_moe_ep_20261127/correctness_entry.py"
    if os.getenv("P18_SNAPSHOT", "0") == "1"
    else "research_archive/proactive_p17_moe_ep_20261124/instrumented_entry.py"
)
try:
    runpy.run_path(entry, run_name="__main__")
finally:
    for suffix, rows in (
        ("timings", step_timing_rows),
        ("lifecycle", lifecycle_rows),
        ("combine", target_combine_rows),
        ("consumers", consumer_rows),
    ):
        path = f"{out}.{suffix}.rank{rank}.jsonl"
        with open(path, "w") as handle:
            for row in rows:
                handle.write(json.dumps(row, default=str) + "\n")
