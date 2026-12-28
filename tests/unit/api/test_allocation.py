"""Tests for the optional trace-driven allocator warmup."""

import pytest
import torch
from unittest.mock import patch

from hyper_offload import (
    AllocationConfig,
    AllocationSession,
    AllocatorSchedule,
    OffloadConfig,
    OffloadSession,
    TraceArtifact,
    TransferProfile,
)
from hyper_offload.api.allocation import _active_allocation
from hyper_offload.ir.replay import OpGuide
from hyper_offload.ir.trace import AccessKind, ActivationTrace, StorageAccess, TraceOp
from hyper_offload.planning import build_allocation_plan


def _trace():
    return ActivationTrace(
        ops=[
            TraceOp("make_a", accesses=[StorageAccess(0, 1, AccessKind.WRITE)]),
            TraceOp(
                "make_b",
                accesses=[
                    StorageAccess(1, 2, AccessKind.WRITE),
                    StorageAccess(1, 1, AccessKind.READ),
                ],
            ),
            TraceOp(
                "consume",
                accesses=[
                    StorageAccess(2, 1, AccessKind.READ),
                    StorageAccess(2, 2, AccessKind.READ),
                ],
            ),
        ],
        storage_sizes={1: 8, 2: 16},
    )


def test_build_allocation_plan_uses_maximum_concurrent_lifetimes():
    plan = build_allocation_plan(_trace(), alignment_bytes=1)
    assert [(bucket.size_bytes, bucket.count) for bucket in plan.buckets] == [(8, 1), (16, 1)]
    assert plan.total_bytes == 24
    assert plan.trace_peak_bytes == 24


def test_build_allocation_plan_respects_cap_and_alignment():
    plan = build_allocation_plan(_trace(), max_bytes=16, alignment_bytes=8)
    assert plan.total_bytes <= 16
    assert all(bucket.size_bytes % 8 == 0 for bucket in plan.buckets)
    assert plan.full_bytes == 24


def test_allocation_session_is_opt_in_and_does_not_change_tensor_values():
    artifact = TraceArtifact(_trace(), tuple(OpGuide(op.name) for op in _trace().ops))
    disabled = AllocationSession(artifact, AllocationConfig(device="cpu"))
    with disabled:
        pass
    assert disabled.stats["allocated_bytes"] == 0

    enabled = AllocationSession(
        artifact,
        AllocationConfig(enabled=True, device="cpu", min_bytes=1, alignment_bytes=1),
    )
    value = torch.arange(4)
    with enabled:
        assert _active_allocation.get() is enabled
        torch.testing.assert_close(value, torch.arange(4))
    assert _active_allocation.get() is None
    assert enabled.stats["allocated_bytes"] == enabled.plan.total_bytes
    assert enabled.stats["blocks"] == enabled.plan.block_count
    assert enabled.stats["allocation_calls"] == 1
    assert enabled.stats["virtual_cache_reclaims"] == 0
    enabled.close()


def test_allocation_config_rejects_invalid_limits():
    with pytest.raises(ValueError):
        AllocationConfig(min_bytes=-1)
    with pytest.raises(ValueError):
        AllocationConfig(alignment_bytes=0)
    with pytest.raises(TypeError):
        AllocationConfig(reclaim_virtual_cache=1)


def test_mem_pool_requires_backend_support():
    session = AllocationSession(
        _trace(),
        AllocationConfig(enabled=True, use_mem_pool=True, device="cpu", min_bytes=1),
    )
    with pytest.raises(RuntimeError, match="does not provide MemPool"):
        session.__enter__()


def test_default_accelerator_device_includes_current_index():
    session = AllocationSession(
        None,
        AllocationConfig(enabled=True, use_mem_pool=True),
        plan=build_allocation_plan(_trace()),
    )
    with patch("torch.accelerator.is_available", return_value=True), patch(
        "torch.accelerator.current_accelerator", return_value="npu"
    ), patch.object(torch.npu, "current_device", return_value=3):
        assert session._resolve_device() == torch.device("npu:3")


def test_active_allocation_preserves_cache_at_replay_boundary():
    session = OffloadSession(
        OffloadConfig(
            trim_before_replay=True,
            transfer_profile=TransferProfile(((1, 1.0, 1.0),)),
        )
    )
    session.mode = "replay"
    allocation = AllocationSession(
        _trace(), AllocationConfig(enabled=True, device="cpu", min_bytes=1)
    )
    try:
        with allocation:
            with patch("hyper_offload.api.session._empty_accelerator_cache") as trim, \
                    patch.object(session.residency_manager, "wait_for_transfers"), \
                    patch.object(session.executor, "finish"):
                with session:
                    pass
            trim.assert_not_called()
    finally:
        session.close()


def test_allocation_activate_scopes_active_marker():
    artifact = TraceArtifact(_trace(), tuple(OpGuide(op.name) for op in _trace().ops))
    allocation = AllocationSession(
        artifact, AllocationConfig(enabled=True, device="cpu", min_bytes=1)
    )
    with allocation.activate():
        assert _active_allocation.get() is allocation
    assert _active_allocation.get() is None
    allocation.close()


def test_allocator_schedule_traces_once_then_runs_original(monkeypatch):
    artifact = TraceArtifact(_trace(), tuple(OpGuide(op.name) for op in _trace().ops))

    class FakeTraceSession:
        def __init__(self, config):
            self.trace_artifact = artifact

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

        def close(self):
            pass

    monkeypatch.setattr("hyper_offload.api.session.TraceSession", FakeTraceSession)
    calls = []

    def schedule(value):
        calls.append(value)
        return value + 1

    wrapped = AllocatorSchedule(
        schedule,
        AllocationConfig(enabled=True, device="cpu", min_bytes=1),
    )
    assert wrapped(1) == 2
    assert wrapped(2) == 3
    assert calls == [1, 2]
    wrapped.close()
