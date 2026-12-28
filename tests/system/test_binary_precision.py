# Copyright 2026 Huawei Technologies Co., Ltd
# SPDX-License-Identifier: Apache-2.0
"""Bitwise precision checks for the decoupled eager offload path."""

from copy import deepcopy

import pytest
import torch

from hyper_offload import (
    AllocationConfig,
    AllocationSession,
    AllocatorSchedule,
    DevicePoolConfig,
    OffloadConfig,
    TraceSession,
    TransferProfile,
)
from hyper_offload.planning.peak import PeakResidencyPlanner


def _assert_equal(actual, expected, label):
    assert torch.equal(actual, expected), f"{label} is not bitwise identical"


@pytest.mark.skipif(
    not (hasattr(torch, "npu") and torch.npu.is_available()),
    reason="requires an NPU accelerator",
)
def test_trace_replay_offload_is_bitwise_identical_to_plain_training():
    """A fixed eager graph must not change any value when activations round-trip."""
    torch.manual_seed(20261228)
    device = torch.device("npu")

    # Each intermediate is larger than the replay backend's 1 MiB lower bound,
    # so the schedule exercises real D2H/H2D copies instead of the no-op path.
    reference = torch.nn.Sequential(
        torch.nn.Linear(2048, 2048),
        torch.nn.GELU(),
        torch.nn.Linear(2048, 2048),
        torch.nn.GELU(),
        torch.nn.Linear(2048, 2048),
    ).to(device)
    candidate = deepcopy(reference)
    inputs = torch.randn(256, 2048, device=device)

    reference.zero_grad(set_to_none=True)
    ref_input = inputs.detach().clone().requires_grad_()
    ref_output = reference(ref_input)
    ref_loss = ref_output.square().mean()
    ref_loss.backward()
    ref_grads = [parameter.grad.detach().clone() for parameter in reference.parameters()]
    ref_input_grad = ref_input.grad.detach().clone()

    config = OffloadConfig(
        max_resident_activation_mb=1,
        max_offload_activation_mb=1024,
        transfer_profile=TransferProfile(((32 << 20, 1.0, 1.0),)),
        device_pool=DevicePoolConfig(enabled=True, max_cached_mb=128),
    )
    session = TraceSession(config)
    allocation = None
    try:
        trace_input = inputs.detach().clone().requires_grad_()
        with session:
            trace_output = candidate(trace_input)
            trace_output.square().mean().backward()
        schedule = PeakResidencyPlanner().build(session.trace_artifact.trace)
        assert any(
            action.kind.name == "COPY_D2H"
            for actions in schedule.post.values()
            for action in actions
        ), "test must execute at least one activation round-trip"
        session.install_schedule(schedule)
        allocation = AllocationSession(
            session.trace_artifact,
            AllocationConfig(
                enabled=True,
                device=device,
                max_preallocate_mb=1,
                min_bytes=1 << 20,
            ),
        )
        allocation.__enter__()

        candidate.zero_grad(set_to_none=True)
        replay_input = inputs.detach().clone().requires_grad_()
        with session:
            replay_output = candidate(replay_input)
            replay_loss = replay_output.square().mean()
            replay_loss.backward()

        _assert_equal(replay_output, ref_output, "output")
        _assert_equal(replay_loss, ref_loss, "loss")
        _assert_equal(replay_input.grad, ref_input_grad, "input gradient")
        for index, (actual, expected) in enumerate(zip(candidate.parameters(), ref_grads)):
            _assert_equal(actual.grad, expected, f"parameter gradient {index}")

        optimizer = torch.optim.SGD(candidate.parameters(), lr=0.001)
        reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.001)
        optimizer.step()
        reference_optimizer.step()
        for index, (actual, expected) in enumerate(zip(candidate.parameters(), reference.parameters())):
            _assert_equal(actual, expected, f"updated parameter {index}")
    finally:
        if allocation is not None:
            allocation.close()
        session.close()


@pytest.mark.skipif(
    not (hasattr(torch, "npu") and torch.npu.is_available()),
    reason="requires an NPU accelerator",
)
def test_allocator_pool_is_bitwise_identical_to_plain_training():
    """Allocator reclaim/pooling must not change eager tensor values."""
    torch.manual_seed(20261229)
    device = torch.device("npu")
    reference = torch.nn.Sequential(
        torch.nn.Linear(1024, 1024),
        torch.nn.GELU(),
        torch.nn.Linear(1024, 1024),
    ).to(device)
    candidate = deepcopy(reference)
    inputs = torch.randn(64, 1024, device=device)

    ref_input = inputs.detach().clone().requires_grad_()
    ref_output = reference(ref_input)
    ref_loss = ref_output.square().mean()
    ref_loss.backward()
    ref_grads = [parameter.grad.detach().clone() for parameter in reference.parameters()]
    ref_input_grad = ref_input.grad.detach().clone()

    wrapped = AllocatorSchedule(
        candidate,
        AllocationConfig(
            enabled=True,
            device=device,
            max_preallocate_mb=64,
            min_bytes=1 << 16,
        ),
    )
    try:
        # First call captures only the eager allocation trace.
        warm_input = inputs.detach().clone().requires_grad_()
        warm_output = wrapped(warm_input)
        warm_output.square().mean().backward()
        candidate.zero_grad(set_to_none=True)

        replay_input = inputs.detach().clone().requires_grad_()
        replay_output = wrapped(replay_input)
        replay_loss = replay_output.square().mean()
        replay_loss.backward()

        _assert_equal(replay_output, ref_output, "output")
        _assert_equal(replay_loss, ref_loss, "loss")
        _assert_equal(replay_input.grad, ref_input_grad, "input gradient")
        for index, parameter in enumerate(candidate.parameters()):
            _assert_equal(parameter.grad, ref_grads[index], f"parameter gradient {index}")
    finally:
        wrapped.close()
