# Copyright 2026 Huawei Technologies Co., Ltd
# SPDX-License-Identifier: Apache-2.0
"""Bandwidth calibration, planner choices, and session ownership."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from hyper_offload import (
    OffloadConfig,
    OffloadSession,
    SavedTensorSession,
    TransferProfile,
    calibrate_bandwidth,
)
from hyper_offload.api.saved import prefetch_depth
from hyper_offload.integrations import hyperparallel, mindspeed
from hyper_offload.ir.trace import AccessKind, ActivationTrace, StorageAccess, TraceOp
from hyper_offload.planning.peak import PeakResidencyPlanner
from hyper_offload.planning.peak_strategy.selection import select_best_candidate
from hyper_offload.planning.peak_strategy.types import (
    PeakCandidate,
    PeakSelectionContext,
    ScoreWeights,
    SelectionState,
)

MIB = 1024**2
PROFILE = TransferProfile(((1, 0.03, 0.04), (MIB, 0.1, 0.2), (32 * MIB, 2.0, 2.5)))


def test_calibration_uses_medians_skips_failed_allocations_and_reuses_profile():
    def probe(*, size_bytes, diagnostics):
        if size_bytes == 1:
            diagnostics.update(status="allocation_fallback")
        else:
            diagnostics.update(status="measured", d2h_samples_ms=[1, 99, 1], h2d_samples_ms=[2, 1, 2])

    with patch("hyper_offload.runtime.bandwidth.profile_transfer_bandwidth", side_effect=probe):
        profile = calibrate_bandwidth([1, MIB])
        assert profile.samples == ((MIB, 1, 2),)
        assert profile.rates_gib_s == pytest.approx((1000 / 1024, 500 / 1024))
        with pytest.raises(RuntimeError, match="no valid"):
            calibrate_bandwidth([1])
    session = OffloadSession(OffloadConfig(transfer_profile=profile))
    with patch("hyper_offload.execution.warmup.executor.profile_transfer_bandwidth") as legacy:
        trace, _ = session.executor.finish()
        legacy.assert_not_called()
    assert trace.transfer_cost_samples == profile.samples
    assert session.planner._enable_communication_masking
    session.close()


def test_measured_prefetch_is_directional_and_memory_bounded():
    assert PROFILE.duration_ms(32 * MIB, "d2h") == 2
    assert PROFILE.duration_ms(32 * MIB, "h2d") == 2.5
    assert prefetch_depth(PROFILE, 32 * MIB, 1, 128 * MIB) == 3
    assert prefetch_depth(PROFILE, 32 * MIB, 1, 64 * MIB) == 2
    assert prefetch_depth(PROFILE, 32 * MIB, 1, 0) == 0
    assert prefetch_depth(PROFILE, 32 * MIB, 0, 128 * MIB) == 0
    assert prefetch_depth(TransferProfile(((32 * MIB, 2, 0.5),)), 32 * MIB, 1, 128 * MIB) == 1


def test_bandwidth_changes_eviction_preference_but_does_not_forbid_eviction():
    def candidate(sid, size, left, right):
        start = StorageAccess(left, sid, AccessKind.WRITE)
        end = StorageAccess(right, sid, AccessKind.READ)
        return PeakCandidate(sid, size, start, start, end, left, right)

    large = candidate(1, 2 * MIB, 2, 4)
    small = candidate(2, MIB, 0, 6)
    context = PeakSelectionContext([large, small], [3 * MIB] * 7, 3, ScoreWeights(1, 0, 0, 0))
    trace = ActivationTrace(ops=[TraceOp("compute", duration_ms=1) for _ in range(7)])
    state = SelectionState(set(), [])
    for latency, expected in ((0.1, large), (2.0, small)):
        profile = TransferProfile(((MIB, latency, latency), (2 * MIB, 2 * latency, 2 * latency)), source="pinned_host")
        profile.apply(trace)
        state.transfer_penalties = PeakResidencyPlanner._transfer_penalties(trace, context.candidates, list(range(8)))
        assert select_best_candidate(context, state) is expected
    state.selected_candidate_keys.add(small.selection_key)
    assert select_best_candidate(context, state) is large


def test_saved_session_preserves_unmanaged_gradients_and_rejects_mutation():
    config = OffloadConfig(transfer_profile=PROFILE)
    session = SavedTensorSession(config)
    x = torch.tensor(2.0, requires_grad=True)
    with session:
        with pytest.raises(RuntimeError, match="nested"):
            OffloadSession(config).__enter__()
        x.square().backward()
    assert x.grad.item() == 4
    with pytest.raises(RuntimeError, match="modified in-place"), session:
        loss = x.square()
        x.detach().add_(1)
        loss.backward()
    session.close()
    session.close()
    with pytest.raises(RuntimeError, match="closed"), session:
        pass


def test_both_adapters_accept_saved_session_without_unprotected_priming_step():
    config = OffloadConfig(transfer_profile=PROFILE)
    trainer = SimpleNamespace(auto_offload_context=nullcontext(), graph_compiler=None)
    with hyperparallel.attach(trainer, config, session_factory=SavedTensorSession) as plugin:
        assert isinstance(plugin.session, SavedTensorSession)
        assert trainer.auto_offload_context is plugin.session
    assert isinstance(trainer.auto_offload_context, nullcontext)
    schedule = lambda model: model
    target = SimpleNamespace(get_forward_backward_func=lambda: schedule)
    model = SimpleNamespace(parameters=lambda: iter([SimpleNamespace(device_mesh=None, placements=None)]))
    with mindspeed.install(config, target=target, session_factory=SavedTensorSession):
        wrapped = target.get_forward_backward_func()
        assert wrapped(model) is model
        assert isinstance(wrapped.session, SavedTensorSession)


@pytest.mark.parametrize("sizes", [[0], [False], [2, 1], [1, 1], [1, 2, 3, 4, 5]])
def test_invalid_probe_sizes_fail_before_allocation(sizes):
    with patch("hyper_offload.runtime.bandwidth.profile_transfer_bandwidth") as probe:
        with pytest.raises(ValueError):
            calibrate_bandwidth(sizes)
        probe.assert_not_called()
