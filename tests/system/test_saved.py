# Copyright 2026 Huawei Technologies Co., Ltd
# SPDX-License-Identifier: Apache-2.0
"""Check physical transfers on the current accelerator, not just a plan."""

from copy import deepcopy

import pytest
import torch
from hyper_offload import OffloadConfig, SavedTensorSession, calibrate_bandwidth
from hyper_offload.integrations.checkpoint import expose_checkpoint_inputs
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper


def test_keyword_checkpoint_real_dma_and_gradients():
    class Block(torch.nn.Module):
        def forward(self, *, hidden_states):
            return hidden_states.sin()

    device = torch.accelerator.current_accelerator()
    layer = checkpoint_wrapper(Block())
    x = torch.randn(256, 128, device=device, requires_grad=True)
    expected = layer(hidden_states=x * 2)
    expected_grad, = torch.autograd.grad(expected.sum(), x)
    config = OffloadConfig(max_resident_activation_mb=1, max_offload_activation_mb=4)
    session = SavedTensorSession(config, min_bytes=65536)
    try:
        with expose_checkpoint_inputs(layer):
            for _ in range(2):
                with session:
                    result = layer(hidden_states=x * 2)
                    grad, = torch.autograd.grad(result.sum(), x)
                torch.testing.assert_close(result, expected, rtol=0, atol=0)
                torch.testing.assert_close(grad, expected_grad, rtol=0, atol=0)
                assert session.stats["d2h_bytes"] == session.stats["h2d_bytes"] == x.nbytes
                assert session.stats["d2h_nodes"] == session.stats["h2d_nodes"] == 1
                assert session.stats["unloaded_without_reload"] == session.stats["repeat_reloads"] == 0
    finally:
        session.close()


@pytest.mark.parametrize("prefetch_mb", [0, 2])
def test_saved_tensor_roundtrip_and_reuse(prefetch_mb):
    device = torch.accelerator.current_accelerator()
    profile = calibrate_bandwidth((1, 65536, 1024**2))
    config = OffloadConfig(max_resident_activation_mb=prefetch_mb, max_offload_activation_mb=4,
                           transfer_profile=profile)
    session = SavedTensorSession(config, min_bytes=65536)
    model = torch.nn.Sequential(torch.nn.Linear(128, 256), torch.nn.GELU(), torch.nn.Linear(256, 128)).to(device)
    reference = deepcopy(model)
    try:
        for _ in range(3):
            inputs = torch.randn(256, 128, device=device)
            model.zero_grad(set_to_none=True)
            reference.zero_grad(set_to_none=True)
            expected = reference(inputs).square().mean()
            expected.backward()
            with session:
                actual = model(inputs).square().mean()
                actual.backward()
            torch.testing.assert_close(actual, expected)
            for parameter, baseline in zip(model.parameters(), reference.parameters()):
                torch.testing.assert_close(parameter.grad, baseline.grad)
            assert 0 < session.stats["d2h_bytes"] <= session.pool.total_allocated <= 4 * 1024**2
            assert session.stats["h2d_bytes"] > 0
            assert session.stats["prefetch_peak_bytes"] <= prefetch_mb * 1024**2
            assert session.stats["prefetch_hits"] >= 0
            assert session.stats["prefetch_peak_bytes"] <= prefetch_mb * 1024**2
    finally:
        session.close()
    assert session.pool.total_allocated == 0
