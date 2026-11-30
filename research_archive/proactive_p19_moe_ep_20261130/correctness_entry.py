"""P18 full-tensor correctness capture for step 0 only; training continues afterward."""
import os
import random
import runpy
from pathlib import Path

import numpy as np
import torch
import megatron.training.training as training
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.tensor_parallel.random import _get_all_rng_states
from megatron.core.transformer.moe.experts import TEGroupedMLP
from megatron.core.transformer.moe.router import TopKRouter

root = Path(os.environ["P18_TENSOR_OUT"])
rank = int(os.environ["RANK"])
target = root / "step0"
target.mkdir(parents=True, exist_ok=True)
old_step = training.train_step


def cpu(value):
    return value.detach().cpu().clone() if torch.is_tensor(value) else value


def step(*args, **kwargs):
    if int(kwargs.get("iteration", -1)) != 0:
        return old_step(*args, **kwargs)

    models, optimizer = args[2], args[3]
    params = {
        f"{i}:{name}": parameter
        for i, model in enumerate(models)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    initial = {
        "parameters": {name: cpu(parameter) for name, parameter in params.items()},
        "optimizer": optimizer.state_dict(),
        "rng": _get_all_rng_states(),
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
    }
    torch.save(initial, target / f"initial.rank{rank}.pt")

    observed = {"inputs": [], "outputs": [], "routes": [], "expert_input_gradients": {}}
    handles = []
    counts = {}

    def model_pre(module, positional, keyword):
        observed["inputs"].append({
            "tokens": cpu(positional[0]),
            "position_ids": cpu(positional[1]),
            "attention_mask": cpu(positional[2]),
            "labels": cpu(keyword.get("labels")),
            "loss_mask": cpu(keyword.get("loss_mask")),
        })

    def model_post(module, positional, keyword, output):
        observed["outputs"].append(cpu(output))

    def router_post(module, positional, output):
        observed["routes"].append({"layer": module.layer_number, "mapping": cpu(output[1])})

    def expert_pre(name):
        def hook(module, positional):
            microbatch = counts.get(name, 0)
            counts[name] = microbatch + 1
            if positional[0].requires_grad:
                positional[0].register_hook(
                    lambda grad: observed["expert_input_gradients"].__setitem__(
                        f"{name}:mb{microbatch}", cpu(grad)
                    )
                )
        return hook

    for model in models:
        for name, module in model.named_modules():
            if isinstance(module, TEGroupedMLP):
                handles.append(module.register_forward_pre_hook(expert_pre(name)))
            if isinstance(module, GPTModel):
                handles.extend([
                    module.register_forward_pre_hook(model_pre, with_kwargs=True),
                    module.register_forward_hook(model_post, with_kwargs=True),
                ])
            if isinstance(module, TopKRouter):
                handles.append(module.register_forward_hook(router_post))

    old_optimizer_step = optimizer.step

    def optimizer_step(*opt_args, **opt_kwargs):
        observed["gradients"] = {
            name: cpu(parameter.main_grad)
            for name, parameter in params.items()
            if getattr(parameter, "main_grad", None) is not None
        }
        observed["missing_gradients"] = sorted(set(params) - set(observed["gradients"]))
        result = old_optimizer_step(*opt_args, **opt_kwargs)
        observed["parameters"] = {name: cpu(parameter) for name, parameter in params.items()}
        return result

    optimizer.step = optimizer_step
    try:
        result = old_step(*args, **kwargs)
        observed["loss"] = {str(key): cpu(value) for key, value in result[0].items()}
        torch.save(observed, target / f"observed.rank{rank}.pt")
        return result
    finally:
        optimizer.step = old_optimizer_step
        for handle in handles:
            handle.remove()


training.train_step = step
runpy.run_path("pretrain_gpt.py", run_name="__main__")
