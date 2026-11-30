"""P18 fixed-candidate EP8 FC1 replay experiment; default mode is unmodified C0."""
import json
import os
import runpy
import threading
import time
import weakref
import gc
import cProfile
import pstats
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
import megatron.core.transformer.moe.token_dispatcher as dispatcher_module


mode = os.getenv("P20_MODE", os.getenv("P18_MODE", "C0"))
n_replays = int(os.getenv("P18_N", "1"))
trace = os.getenv("P18_TRACE", "0") == "1"
rank = int(os.getenv("RANK", "0"))
out = os.getenv("P18_OUTPUT", "/tmp/p18")
selected_layers = set(range(1, n_replays + 1))
if os.getenv("P20_REPLAY_LAYER"):
    selected_layers = {int(os.environ["P20_REPLAY_LAYER"])}
handles = {}
layer_mb_calls = {}
current_step = {"value": None}
step_timing_rows = []
lifecycle_rows = []
call_rows = []
consumer_rows = []
target_combine_rows = []
topology_rows = []
gc_rows = []
gc_active = []
p19_step_events = []
p19_window_rows = []
p19_window_pending = {}
p20_dispatch_rows = []
p20_prefetch_cost_rows = []
p20_context = {"phase": None, "message_index": 0}
p19_trace_timing = os.getenv("P19_TRACE_TIMING", "0") == "1"
tls = threading.local()
replay_stream = None

valid_modes = {"C0", "Cdispatch", "Cserial-dispatch", "Cdispatch-noop"}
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
old_dispatch_preprocess = MoEAlltoAllTokenDispatcher.dispatch_preprocess
old_token_dispatch = MoEAlltoAllTokenDispatcher.token_dispatch
old_dispatch_postprocess = MoEAlltoAllTokenDispatcher.dispatch_postprocess
old_dispatch_all_to_all = dispatcher_module.all_to_all
old_dispatch_gather = dispatcher_module.gather_from_sequence_parallel_region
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
    self.token_dispatcher.p20_target_dispatch = layer_id == 3 and mb == 0
    tls.layer = layer_id
    tls.microbatch = mb
    with proactive_recompute_context(step=current_step["value"], microbatch=mb):
        return old_layer_forward(self, *args, **kwargs)


def expert_forward(self, *args, **kwargs):
    previous = getattr(tls, "layer", None)
    tls.layer = getattr(self, "p17_layer", None)
    try:
        target = tls.layer == 3 and getattr(tls, "microbatch", None) == 0
        if target and args and torch.is_tensor(args[0]):
            tokens_per_expert = args[1] if len(args) > 1 else kwargs.get("tokens_per_expert")
            p20_dispatch_rows.append({
                "kind": "expert_fc1_consumer_host_call",
                "rank": rank, "step": current_step["value"],
                "layer": tls.layer, "microbatch": tls.microbatch,
                "input": tensor_desc(args[0]),
                "tokens_per_expert": tokens_per_expert.detach().cpu().tolist()
                    if torch.is_tensor(tokens_per_expert) else list(tokens_per_expert)
                    if tokens_per_expert is not None else None,
            })
        scope = (f"P20_EXPERT_FC1_ENTRY_rank{rank}_step{current_step['value']}_layer{tls.layer}_mb{getattr(tls, 'microbatch', -1)}"
                 if target else None)
        with nvtx(scope) if scope else nullcontext():
            return old_expert_forward(self, *args, **kwargs)
    finally:
        tls.layer = previous


def tensor_desc(tensor):
    if not torch.is_tensor(tensor):
        return None
    return {
        "shape": list(tensor.shape), "dtype": str(tensor.dtype),
        "numel": tensor.numel(), "bytes": tensor.numel() * tensor.element_size(),
        "data_ptr": tensor.data_ptr(), "storage_ptr": tensor.untyped_storage().data_ptr(),
        "storage_offset": tensor.storage_offset(), "stride": list(tensor.stride()),
        "version": tensor._version,
    }


def _pg_info(group):
    try:
        backend = group._get_backend(torch.device("cuda"))
        return {"size": torch.distributed.get_world_size(group),
                "rank": torch.distributed.get_rank(group),
                "members": torch.distributed.get_process_group_ranks(group),
                "process_group_object_id_local": id(group),
                "group_name": getattr(group, "group_name", None),
                "backend": str(torch.distributed.get_backend(group)),
                "backend_object_type": type(backend).__qualname__}
    except Exception as exc:
        return {"error": repr(exc)}


def dispatch_all_to_all(group, input_, output_split_sizes_=None, input_split_sizes=None,
                        use_nccl_stream=False):
    global replay_stream
    target = p20_context["phase"] == "dispatch" and p20_context.get("target", False)
    index = p20_context["message_index"]
    p20_context["message_index"] += 1
    label_kind = "token_payload" if index == 0 else "routing_probabilities" if index == 1 else f"a2a_{index}"
    scope = (f"P20_DISPATCH_A2A_{label_kind}_rank{rank}_step{current_step['value']}_layer3_mb0_call{index}"
             if target else None)
    row = None
    if target:
        row = {
            "kind": "ep_all_to_all", "rank": rank, "step": current_step["value"],
            "layer": 3, "microbatch": 0, "message_index": index, "message": label_kind,
            "group": _pg_info(group), "input": tensor_desc(input_),
            "output_split_sizes_receive": list(output_split_sizes_)
                if output_split_sizes_ is not None else None,
            "input_split_sizes_send": list(input_split_sizes)
                if input_split_sizes is not None else None,
            "use_nccl_stream": use_nccl_stream,
            "host_call_start_ns": time.perf_counter_ns(),
        }
    with nvtx(scope) if scope else nullcontext():
        output = old_dispatch_all_to_all(group, input_, output_split_sizes_, input_split_sizes,
                                         use_nccl_stream=use_nccl_stream)
    if row is not None:
        row["host_call_end_ns"] = time.perf_counter_ns()
        row["output"] = tensor_desc(output)
        p20_dispatch_rows.append(row)
    # P20's narrow same-thread experiment inserts one genuine earlier-layer
    # Replay after the target payload A2A has been submitted, before the
    # dispatcher submits the independent routing-probability A2A.
    if target and index == 0 and mode in {"Cdispatch", "Cdispatch-noop"}:
        step = int(current_step["value"])
        selected = [handles[(step, layer_id, 0)] for layer_id in sorted(selected_layers)
                    if (step, layer_id, 0) in handles]
        if len(selected) != len(selected_layers):
            raise RuntimeError(f"P20 missing layer Replay handle at dispatch: step={step}, "
                               f"wanted={sorted(selected_layers)}, found={[h.p18_key for h in selected]}")
        if replay_stream is None:
            replay_stream = torch.cuda.Stream()
        compute_stream = torch.cuda.current_stream()
        for handle in selected:
            replay_stream.wait_event(handle.p18_ready)
            with torch.cuda.stream(replay_stream):
                for tensor in handle._inputs:
                    tensor.record_stream(replay_stream)
                if mode != "Cdispatch-noop":
                    target_prefetch(handle, f"P20_{mode}_after_payload_a2a")
                handle.p18_done = torch.cuda.Event(enable_timing=False)
                handle.p18_done.record(replay_stream)
    return output


def dispatch_gather(input_, *args, **kwargs):
    target = (getattr(tls, "layer", None) == 3 and
              getattr(tls, "microbatch", None) == 0 and
              p20_context["phase"] in {None, "dispatch_preprocess"})
    group = kwargs.get("group")
    scope = f"P20_DISPATCH_METADATA_GATHER_rank{rank}_step{current_step['value']}_layer3_mb0" if target else None
    row = {"kind": "dispatch_metadata_gather", "rank": rank,
           "step": current_step["value"], "layer": 3, "microbatch": 0,
           "group": _pg_info(group), "input": tensor_desc(input_),
           "host_call_start_ns": time.perf_counter_ns()} if target else None
    with nvtx(scope) if scope else nullcontext():
        output = old_dispatch_gather(input_, *args, **kwargs)
    if row is not None:
        row["host_call_end_ns"] = time.perf_counter_ns()
        row["output"] = tensor_desc(output)
        p20_dispatch_rows.append(row)
    return output


def dispatch_preprocess(self, *args, **kwargs):
    target = getattr(self, "p20_target_dispatch", False)
    scope = f"P20_DISPATCH_PREPROCESS_rank{rank}_step{current_step['value']}_layer3_mb0" if target else None
    p20_context["phase"] = "dispatch_preprocess" if target else None
    p20_context["target"] = target
    try:
        with nvtx(scope) if scope else nullcontext():
            result = old_dispatch_preprocess(self, *args, **kwargs)
        if target:
            p20_dispatch_rows.append({
                "kind": "dispatch_preprocess_output", "rank": rank,
                "step": current_step["value"], "layer": 3, "microbatch": 0,
                "ep_group": _pg_info(self.ep_group), "tp_group": _pg_info(self.tp_group),
                "tp_ep_group": _pg_info(self.tp_ep_group),
                "input_hidden": tensor_desc(args[0]), "input_routing_map": tensor_desc(args[1]),
                "input_probs": tensor_desc(args[2]), "permuted_payload": tensor_desc(result[0]),
                "permuted_probs": tensor_desc(result[1]),
                # Split arrays are recorded at the actual all_to_all call site;
                # dispatcher metadata tensors can be moved/reused before this
                # wrapper returns and are not reread here.
            })
        return result
    finally:
        p20_context["phase"] = None


def token_dispatch(self, *args, **kwargs):
    global replay_stream
    target = getattr(self, "p20_target_dispatch", False)
    p20_context["phase"] = "dispatch"
    p20_context["target"] = target
    p20_context["message_index"] = 0
    scope = f"P20_DISPATCH_CALL_rank{rank}_step{current_step['value']}_layer3_mb0" if target else None
    try:
        with nvtx(scope) if scope else nullcontext():
            result = old_token_dispatch(self, *args, **kwargs)
        if target:
            p20_dispatch_rows.append({
                "kind": "token_dispatch_outputs", "rank": rank, "step": current_step["value"],
                "layer": 3, "microbatch": 0,
                "dispatched_payload": tensor_desc(result[0]),
                "dispatched_probs": tensor_desc(result[1]),
            })
        if target and mode == "Cserial-dispatch":
            # Record completion on the compute stream after token and probs A2A
            # dependencies have been imported by the native dispatcher.
            if replay_stream is None:
                replay_stream = torch.cuda.Stream()
            event = torch.cuda.Event(enable_timing=False)
            event.record(torch.cuda.current_stream())
            replay_stream.wait_event(event)
            for handle in [handles[(int(current_step["value"]), layer_id, 0)]
                           for layer_id in sorted(selected_layers)
                           if (int(current_step["value"]), layer_id, 0) in handles]:
                with torch.cuda.stream(replay_stream):
                    for tensor in handle._inputs:
                        tensor.record_stream(replay_stream)
                    target_prefetch(handle, f"P20_{mode}_after_dispatch")
                    handle.p18_done = torch.cuda.Event(enable_timing=False)
                    handle.p18_done.record(replay_stream)
        return result
    finally:
        p20_context["phase"] = None


def dispatch_postprocess(self, *args, **kwargs):
    target = getattr(self, "p20_target_dispatch", False)
    scope = f"P20_DISPATCH_POSTPROCESS_rank{rank}_step{current_step['value']}_layer3_mb0" if target else None
    p20_context["phase"] = "dispatch_postprocess" if target else None
    try:
        with nvtx(scope) if scope else nullcontext():
            result = old_dispatch_postprocess(self, *args, **kwargs)
        if target:
            p20_dispatch_rows.append({
                "kind": "dispatch_postprocess_to_expert_input", "rank": rank,
                "step": current_step["value"], "layer": 3, "microbatch": 0,
                "expert_fc1_input": tensor_desc(result[0]),
                "tokens_per_expert": result[1].detach().cpu().tolist()
                    if torch.is_tensor(result[1]) else list(result[1]),
                "expert_probs": tensor_desc(result[2]),
            })
        return result
    finally:
        p20_context["phase"] = None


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
    replay_start = replay_end = None
    if p19_trace_timing:
        replay_start = torch.cuda.Event(enable_timing=True)
        replay_end = torch.cuda.Event(enable_timing=True)
        replay_start.record(torch.cuda.current_stream())
    profile_prefetch = os.getenv("P20_PROFILE_PREFETCH", "0") == "1"
    profile = cProfile.Profile(timer=time.thread_time_ns, timeunit=1e-9) if profile_prefetch else None
    wall_start = time.perf_counter_ns()
    cpu_start = time.thread_time_ns()
    scope = f"P20_PREFETCH_rank{rank}_step{handle.p18_key[0]}_layer{handle.p18_key[1]}_mb0_{mode}_{site}"
    with nvtx(scope):
        if profile is not None:
            profile.enable()
        try:
            result = handle.prefetch(trigger_site=site)
        finally:
            if profile is not None:
                profile.disable()
    wall_end = time.perf_counter_ns()
    cpu_end = time.thread_time_ns()
    cost_row = {
        "rank": rank, "step": handle.p18_key[0], "layer": handle.p18_key[1],
        "trigger_site": site, "wall_ms": (wall_end-wall_start)/1e6,
        "thread_cpu_ms": (cpu_end-cpu_start)/1e6,
        "estimated_off_cpu_ms": max(0.0, (wall_end-wall_start-cpu_end+cpu_start)/1e6),
        "profile_enabled": profile is not None,
    }
    if profile is not None:
        python_self_ns = c_self_ns = 0.0
        top = []
        for (filename, line, name), values in pstats.Stats(profile).stats.items():
            _, calls, self_seconds, cumulative_seconds, _ = values
            if filename.startswith("~"):
                c_self_ns += self_seconds * 1e9
            else:
                python_self_ns += self_seconds * 1e9
            top.append({"file": filename, "line": line, "function": name,
                        "calls": calls, "self_cpu_ms": self_seconds * 1e3,
                        "cumulative_cpu_ms": cumulative_seconds * 1e3})
        top.sort(key=lambda x: x["self_cpu_ms"], reverse=True)
        cost_row.update({
            "python_frame_self_cpu_ms": python_self_ns/1e6,
            "c_frame_self_cpu_ms": c_self_ns/1e6,
            "profile_top_self": top[:30],
        })
    else:
        cost_row.update({"python_frame_self_cpu_ms": None,
                         "c_frame_self_cpu_ms": None, "profile_top_self": []})
    p20_prefetch_cost_rows.append(cost_row)
    if p19_trace_timing:
        replay_end.record(torch.cuda.current_stream())
        p19_window_pending.setdefault((handle.p18_key[0], rank), {}).setdefault("replays", []).append(
            {"layer": handle.p18_key[1], "start": replay_start, "end": replay_end, "site": site}
        )
    return result


def token_combine(self, *args, **kwargs):
    target = getattr(self, "p18_target_combine", False)
    step = current_step["value"]
    combine_start_evt = None
    combine_host_start_ns = time.perf_counter_ns()
    if target and p19_trace_timing:
        combine_start_evt = torch.cuda.Event(enable_timing=True)
        combine_start_evt.record(torch.cuda.current_stream())
    scope = f"P18_TARGET_COMBINE_rank{rank}_step{step}_layer3_mb0_{mode}" if target else None
    with nvtx(scope) if scope else nullcontext():
        output = old_combine(self, *args, **kwargs)

    if not target:
        return output

    if p19_trace_timing:
        combine_return_evt = torch.cuda.Event(enable_timing=True)
        combine_return_evt.record(torch.cuda.current_stream())
        p19_window_pending[(int(step), rank)] = {
            "rank": rank, "step": int(step), "mode": mode,
            "combine_start": combine_start_evt, "combine_return": combine_return_evt,
            "combine_host_call_ms": (time.perf_counter_ns() - combine_host_start_ns) / 1e6,
            "consumer_start": None, "consumer_end": None, "replays": [],
        }

    local_handles = [handles[(int(step), layer_id, 0)] for layer_id in sorted(selected_layers)
                     if (int(step), layer_id, 0) in handles]
    replay_count = len(local_handles)
    if mode == "C1serial":
        for handle in local_handles:
            target_prefetch(handle, "P18_C1serial_after_combine")
            handle.p18_done = torch.cuda.Event(enable_timing=False)
            handle.p18_done.record(torch.cuda.current_stream())
    elif mode in {"C2", "C2noop", "C2serial-stream", "C2serial-async"}:
        global replay_stream
        if replay_stream is None:
            replay_stream = torch.cuda.Stream()
        compute_stream = torch.cuda.current_stream()
        combine_done = None
        if mode in {"C2serial-stream", "C2serial-async"}:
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
        "n_replays": replay_count,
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
    consumer_start = None
    if target and p19_trace_timing:
        consumer_start = torch.cuda.Event(enable_timing=True)
        consumer_start.record(torch.cuda.current_stream())
    with nvtx(scope) if scope else nullcontext():
        output = old_combine_postprocess(self, states, *args, **kwargs)
    if target and p19_trace_timing:
        consumer_end = torch.cuda.Event(enable_timing=True)
        consumer_end.record(torch.cuda.current_stream())
        row = p19_window_pending.get((int(current_step["value"]), rank))
        if row is not None:
            row["consumer_start"] = consumer_start
            row["consumer_end"] = consumer_end
    return output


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
    if mode in {"C2", "C2serial-stream", "C2serial-async", "C2noop",
                "Cdispatch", "Cserial-dispatch", "Cdispatch-noop"}:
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
        if mode in {"C2", "C2serial-stream", "C2serial-async", "C2noop",
                    "Cdispatch", "Cserial-dispatch", "Cdispatch-noop"}:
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
    host_start_ns = time.perf_counter_ns()
    step_gpu_start = step_gpu_end = None
    if p19_trace_timing:
        step_gpu_start = torch.cuda.Event(enable_timing=True)
        step_gpu_start.record(torch.cuda.current_stream())
    with nvtx(f"P18_STEP_rank{rank}_step{current_step['value']}_{mode}"):
        result = old_train_step(*args, **kwargs)
    host_step_ms = (time.perf_counter_ns() - host_start_ns) / 1e6
    if p19_trace_timing:
        step_gpu_end = torch.cuda.Event(enable_timing=True)
        step_gpu_end.record(torch.cuda.current_stream())
        p19_step_events.append({
            "rank": rank, "step": current_step["value"], "mode": mode,
            "start": step_gpu_start, "end": step_gpu_end, "host_step_ms": host_step_ms,
        })
    if os.getenv("P19_RECORD_TOPOLOGY", "0") == "1":
        from megatron.core import parallel_state
        from megatron.core.num_microbatches_calculator import get_num_microbatches

        def ranks(group):
            return torch.distributed.get_process_group_ranks(group) if group is not None else [rank]

        dp = parallel_state.get_data_parallel_group()
        edp = parallel_state.get_expert_data_parallel_group()
        ep = parallel_state.get_expert_model_parallel_group()
        topology_rows.append({
            "rank": rank, "iteration": current_step["value"],
            "dp_ranks": ranks(dp), "expert_dp_ranks": ranks(edp), "ep_ranks": ranks(ep),
            "num_microbatches": get_num_microbatches(),
            "moe_layer_forward_calls": dict(layer_mb_calls),
            "host_train_step_ms": host_step_ms,
        })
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
MoEAlltoAllTokenDispatcher.dispatch_preprocess = dispatch_preprocess
MoEAlltoAllTokenDispatcher.token_dispatch = token_dispatch
MoEAlltoAllTokenDispatcher.dispatch_postprocess = dispatch_postprocess
dispatcher_module.all_to_all = dispatch_all_to_all
dispatcher_module.gather_from_sequence_parallel_region = dispatch_gather
MoEAlltoAllTokenDispatcher.token_combine = observe_combine
MoEAlltoAllTokenDispatcher.combine_postprocess = combine_postprocess
ProactiveCheckpoint.__init__ = checkpoint_init
ProactiveCheckpoint._backward_replay = checkpoint_backward
CheckpointFunction.forward = staticmethod(native_checkpoint_forward)
CheckpointFunction.backward = staticmethod(native_checkpoint_backward)
training.train_step = train_step
training.training_log = training_log
Timer.elapsed = timer_elapsed

if os.getenv("P19_RECORD_GC", "0") == "1":
    def gc_callback(phase, info):
        now = time.perf_counter_ns()
        if phase == "start":
            gc_active.append((info.get("generation"), now))
        else:
            generation = info.get("generation")
            index = next((i for i in range(len(gc_active) - 1, -1, -1)
                          if gc_active[i][0] == generation), None)
            started = gc_active.pop(index)[1] if index is not None else None
            gc_rows.append({
                "rank": rank, "iteration": current_step["value"],
                "generation": info.get("generation"), "collected": info.get("collected"),
                "uncollectable": info.get("uncollectable"),
                "instrumentation": "generation-keyed monotonic start/stop",
                "duration_ms": (now - started) / 1e6 if started is not None else None,
                "time_ns": now,
            })
    gc.callbacks.append(gc_callback)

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
    if topology_rows:
        with open(f"{out}.topology.rank{rank}.jsonl", "w") as handle:
            for row in topology_rows:
                handle.write(json.dumps(row, default=str) + "\n")
    if gc_rows:
        with open(f"{out}.gc.rank{rank}.jsonl", "w") as handle:
            for row in gc_rows:
                handle.write(json.dumps(row, default=str) + "\n")
    if p20_dispatch_rows:
        with open(f"{out}.dispatch.rank{rank}.jsonl", "w") as handle:
            for row in p20_dispatch_rows:
                handle.write(json.dumps(row, default=str) + "\n")
    if p20_prefetch_cost_rows:
        with open(f"{out}.prefetch_cost.rank{rank}.jsonl", "w") as handle:
            for row in p20_prefetch_cost_rows:
                handle.write(json.dumps(row, default=str) + "\n")
    if p19_window_pending:
        for row in p19_window_pending.values():
            for key in ("combine_return", "consumer_end"):
                if row.get(key) is not None:
                    row[key].synchronize()
        for row in p19_window_pending.values():
            def elapsed(start, end):
                return start.elapsed_time(end) if start is not None and end is not None else None
            p19_window_rows.append({
                "rank": row["rank"], "step": row["step"], "mode": row["mode"],
                "combine_host_call_ms": row["combine_host_call_ms"],
                "combine_compute_stream_span_ms": elapsed(row["combine_start"], row["combine_return"]),
                "consumer_compute_stream_ms": elapsed(row["consumer_start"], row["consumer_end"]),
                "replays": [
                    {"layer": x["layer"], "trigger_site": x["site"],
                     "gpu_stream_span_ms": elapsed(x["start"], x["end"])}
                    for x in row["replays"]
                ],
            })
        with open(f"{out}.windows.rank{rank}.jsonl", "w") as handle:
            for row in p19_window_rows:
                handle.write(json.dumps(row) + "\n")
    if p19_step_events:
        for row in p19_step_events:
            row["end"].synchronize()
        with open(f"{out}.step_events.rank{rank}.jsonl", "w") as handle:
            for row in p19_step_events:
                handle.write(json.dumps({
                    "rank": row["rank"], "step": row["step"], "mode": row["mode"],
                    "host_train_step_ms": row["host_step_ms"],
                    "main_stream_gpu_event_span_ms": row["start"].elapsed_time(row["end"]),
                }) + "\n")
