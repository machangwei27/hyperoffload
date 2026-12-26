# Copyright 2026 Huawei Technologies Co., Ltd
# SPDX-License-Identifier: Apache-2.0
"""Keyword checkpoint inputs must reach the external saved tensor hooks."""

from functools import partial
from types import SimpleNamespace

import pytest
import torch
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

from hyper_offload import OffloadConfig, SavedTensorSession, TransferProfile
from hyper_offload.integrations.checkpoint import expose_checkpoint_inputs
from hyper_offload.integrations.mindspeed import wrap_schedule


class Layer(torch.nn.Module):
    def forward(self, bias, *, hidden_states, scale):
        return torch.topk((hidden_states + bias).sin(), 2).values * scale


@pytest.mark.parametrize("ops", [(), (torch.ops.aten.topk.default,)])
def test_keyword_save_and_restore(ops):
    layer = Layer()
    wrapped = checkpoint_wrapper(layer)
    original = wrapped.checkpoint_fn
    x = torch.tensor([0.1, 0.2, 0.3, 0.4], requires_grad=True)
    bias = torch.tensor(0.05, requires_grad=True)
    expected = layer(bias, hidden_states=x * 2, scale=3)
    grads = torch.autograd.grad(expected.sum(), (x, bias))
    saved = []

    def pack(tensor):
        saved.append(tensor.shape)
        return tensor.detach().clone()

    with expose_checkpoint_inputs(wrapped, cache_ops=ops) as count:
        assert count == 1
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            result = wrapped(bias, hidden_states=x * 2, scale=3)
        assert x.shape in saved
        torch.testing.assert_close(result, expected)
        torch.testing.assert_close(torch.autograd.grad(result.sum(), (x, bias)), grads)
    assert wrapped.checkpoint_fn is original


def test_restore_on_exception_and_plain_positional_call():
    wrapped = checkpoint_wrapper(torch.nn.Sigmoid())
    original = wrapped.checkpoint_fn
    x = torch.randn(3, requires_grad=True)
    with pytest.raises(RuntimeError, match="interrupted"), expose_checkpoint_inputs(wrapped):
        torch.testing.assert_close(wrapped(x), x.sigmoid())
        raise RuntimeError("interrupted")
    assert wrapped.checkpoint_fn is original


def test_fsdp_measured_subclass_active_on_first_schedule():
    class Measured(SavedTensorSession):
        pass

    model = SimpleNamespace(parameters=lambda: iter([SimpleNamespace(device_mesh=None, placements=None)]))
    config = OffloadConfig(transfer_profile=TransferProfile(((1024, 1, 1),)))
    wrapped = wrap_schedule(lambda model: model, config, partial(Measured, min_bytes=1))
    try:
        assert wrapped(model) is model
        assert isinstance(wrapped.session, Measured)
    finally:
        wrapped.close()
