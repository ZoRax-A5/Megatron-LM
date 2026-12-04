"""Observe native Megatron windows and prefetch one eligible FC1 graph per submission."""

import hashlib
import json
import logging
import os
import time
import weakref
from collections import Counter
from contextlib import nullcontext
from functools import partial, wraps
from pathlib import Path

import torch
import torch.distributed as dist

import megatron.core.pipeline_parallel.p2p_communication as p2p
import megatron.core.transformer.moe.token_dispatcher as dispatcher
import megatron.training.training as training
import pretrain_gpt as gpt
from megatron.core import parallel_state as mpu
from megatron.core.distributed.param_and_grad_buffer import _ParamAndGradBucketGroup
from megatron.core.enums import ModelType
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.num_microbatches_calculator import get_num_microbatches
from megatron.core.tensor_parallel.random import ProactiveCheckpoint, proactive_recompute_context
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.moe.router import TopKRouter

rank = int(os.environ["RANK"])
case = os.environ["P27_CASE"]
mode = os.environ["P27_MODE"]
out = Path(os.environ["P27_OUT"])
warmup = int(os.environ["P27_WARMUP"])
steps = int(os.environ["P27_STEPS"])
verify = mode == "verify"
trace = mode == "trace"
recompute = case != "bl"
# Three of each four layers on both physical stages.
LAYERS = frozenset(i for i in range(1, 33) if i % 4 != 0)
state = {}
replay_stream = None
logging.getLogger("megatron.core.tensor_parallel.random").setLevel(logging.WARNING)


def scope(kind, **metadata):
    if trace and state:
        label = "P27|" + json.dumps(dict(kind=kind, rank=rank, step=state["step"], **metadata))
        return torch.cuda.nvtx.range("{}", label)
    return nullcontext()


def fingerprint(values):
    sha = hashlib.sha256()
    groups = {}
    elements = 0
    for key, value in values:
        sha.update(json.dumps(key).encode())
        if not torch.is_tensor(value):
            sha.update(json.dumps(value, default=lambda x: x.item()).encode())
            continue
        tensor = value.detach()
        sha.update(json.dumps([list(tensor.shape), str(tensor.dtype)]).encode())
        elements += tensor.numel()
        if tensor.numel():
            groups.setdefault((tensor.device, tensor.dtype), []).append(tensor.reshape(-1))
    finite = True
    for tensors in groups.values():
        flat = torch.cat(tensors).cpu()
        if flat.is_floating_point():
            finite &= bool(torch.isfinite(flat.float()).all())
        sha.update(memoryview(flat.view(torch.uint8).numpy()))
    return dict(sha256=sha.hexdigest(), elements=elements, finite=finite)


def observe(category, values):
    if not verify:
        return
    items = state["observed"].setdefault(category, [])

    def capture(value):
        if torch.is_tensor(value):
            items.append(value.detach().clone())
        elif isinstance(value, (list, tuple)):
            for item in value:
                capture(item)
        elif isinstance(value, dict):
            for key in sorted(value):
                capture(value[key])
        else:
            items.append(value)

    capture(values)


def register(handle):
    global replay_stream
    if replay_stream is None:
        replay_stream = torch.cuda.Stream()
    key = (handle.metadata["layer_number"], handle.metadata["microbatch"])
    if key in state["handles"]:
        raise RuntimeError(f"Duplicate FC1 checkpoint {key}")
    handle.p27_key = key
    handle.p27_ready = torch.cuda.Event()
    handle.p27_ready.record()
    handle.p27_done = None
    handle.p27_site = None
    handle.p27_calls = Counter()
    handle.p27_tokens = handle._inputs[0].shape[0]
    input_width = handle._inputs[0].shape[-1]
    widths = {p.numel() // input_width for p in handle.parameters}
    assert len(widths) == 1 and all(p.ndim == 2 for p in handle.parameters)
    handle.p27_flops = 2 * handle.p27_tokens * input_width * widths.pop()
    original = handle.run_function
    ref = weakref.ref(handle)

    def run_function(*inputs):
        current = ref()
        kind = "early" if current.state == "prefetch_submitted" else "ondemand"
        current.p27_calls[kind] += 1
        if state.get("inside_replay"):
            raise RuntimeError("Nested FC1 Replay submission")
        state["inside_replay"] = True
        try:
            with scope("gemm", layer=key[0], mb=key[1], timing=kind,
                       site=current.p27_site, tokens=current.p27_tokens, flops=current.p27_flops):
                return original(*inputs)
        finally:
            state["inside_replay"] = False

    handle.run_function = run_function
    state["handles"][key] = handle


def offer(site, window, excluded):
    if case != site or state.get("inside_replay"):
        return
    for handle in state["handles"].values():
        if handle.state != "forward_complete" or any(p in excluded for p in handle.parameters):
            continue
        handle.p27_site = window
        with torch.cuda.stream(replay_stream):
            replay_stream.wait_event(handle.p27_ready)
            if not handle.prefetch(trigger_site=site, track_saved_tensor_storage=False):
                raise RuntimeError(f"FC1 prefetch rejected for {handle.p27_key}")
            handle.p27_done = torch.cuda.Event()
            handle.p27_done.record()
        break


old_backward = ProactiveCheckpoint._backward_replay


@wraps(old_backward)
def replay_backward(self, grad_outputs):
    if not hasattr(self, "p27_key"):
        return old_backward(self, grad_outputs)
    early = self.p27_done is not None
    compute_stream = torch.cuda.current_stream()
    if early:
        assert self.state == "prefetch_complete" and self._cached_outputs is not None
        compute_stream.wait_event(self.p27_done)
        replay_stream.wait_stream(compute_stream)
        for grad in grad_outputs:
            if grad is not None:
                grad.record_stream(replay_stream)
    result = old_backward(self, grad_outputs)
    if early:
        compute_stream.wait_stream(replay_stream)
    assert self.state == "consumed"
    assert self._cached_outputs is None and self._cached_inputs is None and self._inputs is None
    assert self._rng_states is None and self.cache_bytes == 0
    assert self.checkpoint_id not in self._cached_ids and self.checkpoint_id not in self._registry
    expected = "early" if early else "ondemand"
    assert self.p27_calls == {expected: 1}
    events = Counter(event["event"] for event in self.events)
    assert events["released"] == 1 and events["cache_hit"] == events["cache_consumed"] == int(early)
    assert events["fallback"] == int(not early)

    assert state["handles"].pop(self.p27_key) is self
    state["jobs"].append([*self.p27_key, self.p27_tokens, self.p27_flops, expected, self.p27_site])
    return result


ProactiveCheckpoint._backward_replay = replay_backward
old_moe = MoELayer.forward


@wraps(old_moe)
def moe_forward(self, *args, **kwargs):
    if not state:
        return old_moe(self, *args, **kwargs)
    layer = self.layer_number
    mb = state["forward"][layer]
    state["forward"][layer] += 1
    if recompute:
        self.experts.p17_proactive_fc1 = layer in LAYERS and torch.is_grad_enabled()
        self.experts.p17_layer = layer
        self.experts.p17_fc1_prefetch = register
    previous = state.get("moe")
    state["moe"] = (layer, mb)
    try:
        context = proactive_recompute_context(step=state["step"], microbatch=mb) if recompute else nullcontext()
        with context:
            return old_moe(self, *args, **kwargs)
    finally:
        state["moe"] = previous


MoELayer.forward = moe_forward
old_router = TopKRouter.forward


@wraps(old_router)
def router_forward(self, *args, **kwargs):
    result = old_router(self, *args, **kwargs)
    if state:
        observe("router", (state["moe"], result))
    return result


TopKRouter.forward = router_forward


def dispatcher_hook(name):
    cls = dispatcher.MoEAlltoAllTokenDispatcher
    original = getattr(cls, name)

    @wraps(original)
    def wrapped(self, *args, **kwargs):
        if not state:
            return original(self, *args, **kwargs)
        previous = state.get("phase")
        state["phase"] = name
        try:
            result = original(self, *args, **kwargs)
            observe(name, (state["moe"], result))
            return result
        finally:
            state["phase"] = previous

    setattr(cls, name, wrapped)


for method in ("dispatch_preprocess", "token_dispatch", "dispatch_postprocess", "combine_preprocess",
               "token_combine", "combine_postprocess"):
    dispatcher_hook(method)


def native_window(site, function, args, kwargs, excluded=(), metadata=None, ready=None):
    if not state or state.get("inside_replay"):
        return function(*args, **kwargs)
    state["windows"][site] += 1
    window = f"{site}:{state['windows'][site]}"
    with scope("comm", site=site, window=window, **(metadata or {})):
        result = function(*args, **kwargs)
    if ready is None or ready():
        offer(site, window, excluded)
    return result


old_a2a = dispatcher.all_to_all


@wraps(old_a2a)
def a2a(group, tensor, output_splits=None, input_splits=None, **kwargs):
    if not state or group.size() == 1:
        return old_a2a(group, tensor, output_splits, input_splits, **kwargs)
    phase = state.get("phase")
    site = {"token_dispatch": "dispatch" if tensor.ndim == 2 else "dispatch_probability",
            "token_combine": "combine"}[phase]
    observe("ep_splits", (site, list(output_splits), list(input_splits)))
    return native_window(site, old_a2a, (group, tensor, output_splits, input_splits), kwargs,
                         metadata=dict(layer=state["moe"][0], mb=state["moe"][1],
                                       bytes=tensor.numel() * tensor.element_size()))


dispatcher.all_to_all = a2a
old_loss = GPTModel.compute_language_model_loss


@wraps(old_loss)
def ce(self, *args, **kwargs):
    if not state:
        return old_loss(self, *args, **kwargs)
    state["cross_entropy"] = True
    try:
        return old_loss(self, *args, **kwargs)
    finally:
        state["cross_entropy"] = False


GPTModel.compute_language_model_loss = ce
old_ar = dist.all_reduce


@wraps(old_ar)
def all_reduce(tensor, *args, **kwargs):
    if state.get("cross_entropy") and kwargs.get("group") is mpu.get_tensor_model_parallel_group():
        return native_window("ar", old_ar, (tensor, *args), kwargs,
                             metadata=dict(bytes=tensor.numel() * tensor.element_size()))
    return old_ar(tensor, *args, **kwargs)


dist.all_reduce = all_reduce


def bucket_hook(name, site):
    original = getattr(_ParamAndGradBucketGroup, name)

    @wraps(original)
    def wrapped(group, *args, **kwargs):
        if not state or group.intra_distributed_optimizer_instance_size < 2:
            return original(group, *args, **kwargs)
        if site == "ag":
            if kwargs.get("force_sync", False) or args or group.param_gather_handle is not None:
                return original(group, *args, **kwargs)
            ready = lambda: group.param_gather_handle is not None
            attr = "param_data"
        else:
            if kwargs.get("force_all_reduce", False) or any(args) or group.grad_reduce_handle is not None:
                return original(group, *args, **kwargs)
            ready = lambda: group.grad_reduce_handle is not None
            attr = "grad_data"
        bytes_total = sum(getattr(bucket, attr).numel() * getattr(bucket, attr).element_size()
                          for bucket in group.buckets)
        return native_window(site, original, (group, *args), kwargs, group.param_to_bucket,
                             dict(bytes=bytes_total, bucket=state["bucket_ids"].get(id(group))), ready)

    setattr(_ParamAndGradBucketGroup, name, wrapped)


bucket_hook("start_param_sync", "ag")
bucket_hook("start_grad_sync", "rs")


def p2p_hook(name):
    original = getattr(p2p, name)

    @wraps(original)
    def wrapped(**kwargs):
        ops = [key for key, value in kwargs.items() if key.startswith("tensor_") and value is not None]
        if not ops:
            return original(**kwargs)
        return native_window("p2p", original, (), kwargs, metadata=dict(ops=ops))

    setattr(p2p, name, wrapped)


p2p_hook("_p2p_ops")
p2p_hook("_batched_p2p_ops")
old_gpt_forward = GPTModel.forward


@wraps(old_gpt_forward)
def gpt_forward(self, *args, **kwargs):
    if state:
        observe("inputs", (args, kwargs.get("labels"), kwargs.get("loss_mask")))
    return old_gpt_forward(self, *args, **kwargs)


GPTModel.forward = gpt_forward
old_loss_func = gpt.loss_func


@wraps(old_loss_func)
def loss_func(*args, **kwargs):
    result = old_loss_func(*args, **kwargs)
    if state:
        observe("local_loss", result[2])
    return result


gpt.loss_func = loss_func


def bucket_shards(models, field):
    for model_id, model in enumerate(models):
        for family in ("bucket_groups", "expert_parallel_bucket_groups"):
            for group_id, group in enumerate(getattr(model, family)):
                pg = group.intra_distributed_optimizer_instance_group
                for bucket_id, bucket in enumerate(group.buckets):
                    tensor = getattr(bucket, field)
                    yield ((model_id, family, group_id, bucket_id),
                           tensor.view(-1).chunk(pg.size())[pg.rank()])


def master_shards(optimizer):
    for i, opt in enumerate(getattr(optimizer, "chained_optimizers", [optimizer])):
        for g, group in enumerate(opt.shard_fp32_from_float16_groups):
            for j, value in enumerate(group):
                yield (i, g, j), value


old_step = training.train_step


@wraps(old_step)
def train_step(*args, **kwargs):
    iteration = kwargs["iteration"]
    models, optimizer = args[2:4]
    stage = mpu.get_pipeline_model_parallel_rank()
    num_microbatches = get_num_microbatches()
    state.update(step=iteration, windows=Counter(), forward=Counter(), handles={}, jobs=[],
                 observed={}, bucket_ids={id(group): f"{i}/{family}/{g}"
                 for i, model in enumerate(models) for family in ("bucket_groups", "expert_parallel_bucket_groups")
                 for g, group in enumerate(getattr(model, family))})
    row = dict(step=iteration, stage=stage, microbatches=num_microbatches)
    original_opt = optimizer.step
    if verify and iteration == 0:
        row["initial"] = fingerprint(bucket_shards(models, "param_data"))

    def checked_opt(*opt_args, **opt_kwargs):
        row["gradients"] = fingerprint(bucket_shards(models, "grad_data"))
        result = original_opt(*opt_args, **opt_kwargs)
        row["updated"] = fingerprint(bucket_shards(models, "param_data"))
        row["master"] = fingerprint(master_shards(optimizer))
        return result

    if verify:
        optimizer.step = checked_opt
    if trace and iteration == warmup:
        torch.cuda.synchronize()
        torch.cuda.check_error(torch.cuda.cudart().cudaProfilerStart())
    try:
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter_ns()
        with scope("step"):
            result = old_step(*args, **kwargs)
            torch.cuda.synchronize()
        end = time.perf_counter_ns()
        row.update(elapsed_ns=end-start, allocated=torch.cuda.max_memory_allocated(),
                   reserved=torch.cuda.max_memory_reserved(), windows=dict(state["windows"]),
                   jobs=sorted(state["jobs"]), skipped=result[1], should_exit=result[3],
                   loss={k: v.item() for k, v in result[0].items()})
        if verify:
            pg = mpu.get_pipeline_model_parallel_group()
            pipeline_loss = torch.tensor(row["loss"].get("lm loss", float("nan")),
                                         device="cuda", dtype=torch.float64)
            dist.broadcast(pipeline_loss, src=mpu.get_pipeline_model_parallel_last_rank(), group=pg)
            row["pipeline_loss"] = pipeline_loss.item()
            row["observed"] = {k: fingerprint(enumerate(v)) for k, v in state["observed"].items()}
        stage_layers = range(1 + stage * 16, 17 + stage * 16)
        expected = {(l, mb) for l in stage_layers if recompute and l in LAYERS for mb in range(num_microbatches)}
        assert len(row["jobs"]) == len(expected)
        assert {(job[0], job[1]) for job in row["jobs"]} == expected
        assert not state["handles"] and not ProactiveCheckpoint._cached_ids
        assert not row["skipped"] and not row["should_exit"]
        with (out / f"rank{rank}.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        return result
    finally:
        optimizer.step = original_opt
        state.clear()


training.train_step = train_step
gpt.train_valid_test_datasets_provider.is_distributed = True
pretrain, store = gpt.inprocess_restart.maybe_wrap_for_inprocess_restart(gpt.pretrain)
args = gpt.parse_and_validate_args(
    extra_args_provider=gpt.add_modelopt_args if gpt.has_nvidia_modelopt else None,
    args_defaults={"tokenizer_type": "GPT2BPETokenizer"},
)
if not recompute and args.recompute_granularity is not None:
    raise RuntimeError("BL requires native training with activation recomputation disabled")
# Keep native NCCL algorithm selection. Enable PyTorch/TE deterministic paths directly.
args.deterministic_mode = True
torch.use_deterministic_algorithms(True)
config = gpt.pretrain_cfg_container_from_args(args, gpt.gpt_config_from_args(args))
pretrain(config, gpt.train_valid_test_datasets_provider, partial(gpt.model_provider, gpt.gpt_builder),
         ModelType.encoder_or_decoder, gpt.forward_step, store=store,
         get_embedding_ranks=gpt.get_embedding_ranks)
(out / f"complete.rank{rank}").touch()
