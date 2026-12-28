"""Tests for the trace/planning decoupling API."""

from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

from hyper_offload import (
    OffloadConfig,
    OffloadSession,
    ResidencyActionType,
    ResidencySchedule,
    TraceArtifact,
    TraceSession,
    validate_schedule,
)
from hyper_offload.execution.tensor import ShadowTensor
from hyper_offload.execution.warmup.tracker import ActivationTracker
from hyper_offload.ir.replay import OpGuide
from hyper_offload.ir.trace import ActivationTrace, TraceOp
from hyper_offload.planning.peak import PeakResidencyPlanner


@pytest.fixture()
def cpu_runtime():
    """Keep the trace API test independent of an accelerator runtime."""
    with patch("hyper_offload.execution.warmup.executor.DeviceTimer") as timer_cls, patch(
        "hyper_offload.execution.warmup.executor.profile_transfer_bandwidth",
        return_value=(16.0, 16.0),
    ), patch("torch.Stream"), patch("torch.accelerator.current_stream") as current_stream:
        timer_cls.return_value.start.return_value = None
        timer_cls.return_value.stop.return_value = 0.0
        current_stream.return_value.wait_stream.return_value = None
        current_stream.return_value.synchronize.return_value = None
        yield


def test_trace_artifact_requires_aligned_guide():
    trace = ActivationTrace(ops=[TraceOp("op")])
    with pytest.raises(ValueError, match="same number"):
        TraceArtifact(trace, ())


def test_external_schedule_is_validated_before_install():
    trace = ActivationTrace(
        ops=[TraceOp("op")],
        storage_sizes={3: 16},
    )
    artifact = TraceArtifact(trace, (OpGuide("op"),))
    schedule = ResidencySchedule()
    schedule.add_post(0, ResidencyActionType.COPY_D2H, 9)
    with pytest.raises(ValueError, match="unknown storage ID"):
        validate_schedule(artifact, schedule)


def test_trace_session_and_replay_from_trace(cpu_runtime):
    config = OffloadConfig(max_resident_activation_mb=4)
    with TraceSession(config) as capture:
        value = torch.randn(4, requires_grad=True)
        output = (value.sin() * 2).sum()
        output.backward()

    assert capture.mode == "captured"
    artifact = capture.trace_artifact
    assert artifact.op_count == len(artifact.trace.ops) == len(artifact.guide)
    schedule = ResidencySchedule()
    replay = OffloadSession.from_trace(artifact, schedule, config)
    with replay:
        value = torch.randn(4, requires_grad=True)
        output = (value.sin() * 2).sum()
        output.backward()
    replay.close()
    capture.close()


def test_decoupled_replay_does_not_freeze_dynamic_eager_structure(cpu_runtime):
    """The decoupled runtime executes a changed eager branch without guide replay."""
    config = OffloadConfig(max_resident_activation_mb=4)
    with TraceSession(config) as capture:
        value = torch.randn(4, requires_grad=True)
        output = torch.cat(torch.split(value, (2, 2))).sum()
        output.backward()

    replay = OffloadSession.from_trace(capture.trace_artifact, ResidencySchedule(), config)
    with replay:
        value = torch.randn(4, requires_grad=True)
        output = torch.cat(torch.split(value, (1, 3))).sum()
        output.backward()
    replay.close()
    capture.close()


def test_decoupled_replay_keeps_unproven_dynamic_storage_native(cpu_runtime):
    """A changed allocation order cannot be misbound to a captured SID."""
    original_lookup = ActivationTracker.get_activation_sid

    def include_cpu_activations(tracker, tensor):
        if tensor.device.type == "cpu" and not isinstance(tensor, ShadowTensor):
            sid = tracker._storage_tracker.get(tensor.untyped_storage())
            return sid if sid in tracker._activation_sids else None
        return original_lookup(tracker, tensor)

    capture_config = OffloadConfig(max_resident_activation_mb=64)
    with patch.object(ActivationTracker, "get_activation_sid", include_cpu_activations):
        with TraceSession(capture_config) as capture:
            value = torch.randn(4, requires_grad=True)
            output = torch.cat(torch.split(value, (2, 2))).sin().sum()
            output.backward()

        artifact = capture.trace_artifact
        schedule = PeakResidencyPlanner().build(
            replace(artifact.trace, memory_limit_bytes=0)
        )
        replay = OffloadSession.from_trace(
            artifact,
            schedule,
            OffloadConfig(max_resident_activation_mb=0),
        )
        replay.residency_manager._host_pool._pinning_exhausted = True
        # Force the current eager pass to allocate fresh logical IDs instead
        # of accidentally matching the capture's ordinal IDs.
        replay.executor._tracker._next_storage_id = 100
        with replay:
            value = torch.randn(4, requires_grad=True)
            output = torch.cat(torch.split(value, (1, 3))).sin().sum()
            output.backward()

        assert any(
            runtime_sid != policy_sid
            for policy_sid, runtime_sid in replay.executor._runtime_for_policy.items()
        )
        replay.close()
        capture.close()


def test_install_schedule_replaces_default_plan(cpu_runtime):
    config = OffloadConfig(max_resident_activation_mb=4)
    session = OffloadSession(config)
    with session:
        value = torch.randn(4, requires_grad=True)
        (value.sin() * 2).sum().backward()
    artifact = session.trace_artifact
    schedule = ResidencySchedule()
    session.install_schedule(schedule)
    with session:
        value = torch.randn(4, requires_grad=True)
        (value.sin() * 2).sum().backward()
    session.close()


def test_from_trace_replays_a_nonempty_agent_schedule(cpu_runtime):
    """A fresh runtime can execute D2H/H2D actions from an external plan."""
    original_lookup = ActivationTracker.get_activation_sid

    def include_cpu_activations(tracker, tensor):
        if tensor.device.type == "cpu" and not isinstance(tensor, ShadowTensor):
            sid = tracker._storage_tracker.get(tensor.untyped_storage())
            return sid if sid in tracker._activation_sids else None
        return original_lookup(tracker, tensor)

    config = OffloadConfig(max_resident_activation_mb=64)
    torch.manual_seed(17)
    data = torch.randn(32)
    reference = data.clone().requires_grad_()
    expected = (reference.sin() * reference.cos()).sum()
    expected.backward()
    with patch.object(ActivationTracker, "get_activation_sid", include_cpu_activations):
        capture = TraceSession(config)
        capture.residency_manager._host_pool._pinning_exhausted = True
        with capture:
            value = data.clone().requires_grad_()
            output = (value.sin() * value.cos()).sum()
            output.backward()
        artifact = capture.trace_artifact
        schedule = PeakResidencyPlanner().build(
            replace(artifact.trace, memory_limit_bytes=0)
        )
        moved = [
            action
            for phase in (schedule.pre, schedule.post)
            for actions in phase.values()
            for action in actions
            if action.kind in (ResidencyActionType.COPY_D2H, ResidencyActionType.COPY_H2D)
        ]
        assert moved

        replay = OffloadSession.from_trace(artifact, schedule, config)
        replay.residency_manager._host_pool._pinning_exhausted = True
        with replay:
            value = data.clone().requires_grad_()
            output = (value.sin() * value.cos()).sum()
            output.backward()
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        torch.testing.assert_close(value.grad, reference.grad, rtol=0, atol=0)
        replay.close()
        capture.close()
