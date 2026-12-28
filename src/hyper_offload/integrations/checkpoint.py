"""Expose keyword activation inputs to non-reentrant checkpoint saved tensor hooks."""
from contextlib import contextmanager
from functools import partial

import torch
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointImpl, CheckpointWrapper
from torch.utils.checkpoint import create_selective_checkpoint_contexts


def _invoke(module, key, activation, *args, **kwargs):
    kwargs[key] = activation
    return module(*args, **kwargs)


def _checkpoint(checkpoint_fn, key, module, *args, **kwargs):
    if key not in kwargs or not isinstance(kwargs[key], torch.Tensor):
        return checkpoint_fn(module, *args, **kwargs)
    # PyTorch saves nested kwargs by reference, bypassing saved_tensors_hooks.
    activation = kwargs.pop(key)
    return checkpoint_fn(partial(_invoke, module, key), activation, *args, **kwargs)


@contextmanager
def expose_checkpoint_inputs(model, key="hidden_states", *, cache_ops=()):
    """Adapt existing checkpoint wrappers, preserving the wrapped module's call signature."""
    changed = {}
    try:
        if model is None:
            yield 0
            return
        models = model if isinstance(model, (tuple, list)) else (model,)
        layers = (layer for module in models for layer in module.modules())
        for layer in layers:
            if isinstance(layer, CheckpointWrapper) and layer.checkpoint_impl == CheckpointImpl.NO_REENTRANT:
                changed[layer] = layer.checkpoint_fn
                fn = layer.checkpoint_fn
                if cache_ops:
                    contexts = partial(create_selective_checkpoint_contexts, list(cache_ops))
                    fn = partial(fn, context_fn=contexts)
                layer.checkpoint_fn = partial(_checkpoint, fn, key)
        yield len(changed)
    finally:
        for layer, original in changed.items():
            layer.checkpoint_fn = original
