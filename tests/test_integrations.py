# Copyright 2026 Huawei Technologies Co., Ltd
# SPDX-License-Identifier: Apache-2.0
"""Framework boundary tests without installing either training framework."""

from contextlib import nullcontext
import inspect
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from hyper_offload import AllocationConfig, OffloadConfig, OffloadSession, TraceArtifact
from hyper_offload.integrations import hyperparallel, mindspeed
from hyper_offload.ir.replay import OpGuide
from hyper_offload.ir.trace import AccessKind, ActivationTrace, StorageAccess, TraceOp
from hyper_offload.runtime.pinned_memory import PinnedMemoryPool
from hyper_offload.runtime.residency import ResidencyManager


def make_session():
    session = Mock()
    session.__enter__ = Mock()
    session.__exit__ = Mock(return_value=False)
    return session


def allocation_artifact():
    trace = ActivationTrace(
        ops=[TraceOp("make", accesses=[StorageAccess(0, 1, AccessKind.WRITE)])],
        storage_sizes={1: 8},
    )
    return TraceArtifact(trace, (OpGuide("make"),))


def test_mindspeed_install_reuses_schedule_and_restores_original():
    session = make_session()
    schedule = Mock(return_value=42)
    schedule.__signature__ = inspect.signature(lambda *, forward_only=False: None)
    target = SimpleNamespace(get_forward_backward_func=lambda: schedule)
    original = target.get_forward_backward_func
    with patch.object(mindspeed, "OffloadedSchedule", wraps=mindspeed.OffloadedSchedule), \
         patch.object(mindspeed, "wrap_schedule", side_effect=lambda fn, config: mindspeed.OffloadedSchedule(
             fn, config, lambda _: session)):
        with mindspeed.install(OffloadConfig(), target=target):
            first = target.get_forward_backward_func()
            assert first is target.get_forward_backward_func()
            assert first(forward_only=True) == 42
            session.__enter__.assert_not_called()
            assert first() == 42
            assert first() == 42
        assert target.get_forward_backward_func is original
        session.close.assert_called_once()


def test_mindspeed_prevents_double_install_and_keeps_later_patches():
    target = SimpleNamespace(get_forward_backward_func=lambda: lambda: None)
    plugin = mindspeed.install(OffloadConfig(), target=target)
    with pytest.raises(RuntimeError, match="already installed"):
        mindspeed.install(OffloadConfig(), target=target)
    newer = lambda: None
    target.get_forward_backward_func = newer
    plugin.close()
    plugin.close()
    assert target.get_forward_backward_func is newer


def test_fsdp2_priming_retries_if_initial_schedule_fails():
    model = SimpleNamespace(parameters=lambda: iter([SimpleNamespace(device_mesh=None, placements=None)]))
    calls = 0

    def schedule(model, *, forward_only=False):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("initialization failed")
        return calls

    session = make_session()
    wrapper = mindspeed.wrap_schedule(schedule, OffloadConfig(), lambda _: session)
    with pytest.raises(RuntimeError, match="initialization failed"):
        wrapper(model)
    assert wrapper(model) == 2
    session.__enter__.assert_not_called()
    assert wrapper(model) == 3
    session.__enter__.assert_called_once()
    wrapper.close()


def test_mindspeed_can_expose_checkpoint_inputs_around_each_schedule():
    model = SimpleNamespace(parameters=lambda: iter(()))
    schedule = Mock(return_value=7)
    schedule.__signature__ = inspect.signature(lambda model, *, forward_only=False: None)
    session = make_session()
    checkpoint_context = Mock()
    checkpoint_context.__enter__ = Mock(return_value=0)
    checkpoint_context.__exit__ = Mock(return_value=False)
    config = OffloadConfig(expose_checkpoint_inputs=True)
    with patch.object(mindspeed, "expose_checkpoint_inputs", return_value=checkpoint_context) as expose:
        wrapper = mindspeed.wrap_schedule(schedule, config, lambda _: session)
        assert wrapper(model) == 7
    expose.assert_called_once_with(model)
    checkpoint_context.__enter__.assert_called_once()
    checkpoint_context.__exit__.assert_called_once()
    session.__enter__.assert_called_once()
    wrapper.close()


def test_mindspeed_starts_optional_allocator_warmup_after_first_trace():
    model = SimpleNamespace(parameters=lambda: iter(()))
    schedule = Mock(return_value=7)
    schedule.__signature__ = inspect.signature(lambda model, *, forward_only=False: None)
    session = make_session()
    session.mode = "replay"
    session.trace_artifact = allocation_artifact()
    allocation_config = AllocationConfig(enabled=True, device="cpu", min_bytes=1)

    wrapper = mindspeed.wrap_schedule(
        schedule,
        OffloadConfig(),
        lambda _: session,
        allocation_config,
    )
    assert wrapper(model) == 7
    assert wrapper.allocation_session is not None
    assert wrapper.allocation_session.stats["allocated_bytes"] == 8
    wrapper.close()
    assert wrapper.allocation_session is None
    session.close.assert_called_once()


def test_hyperparallel_attach_uses_existing_context_and_restores_it():
    original = nullcontext()
    trainer = SimpleNamespace(auto_offload_context=original, graph_compiler=None)
    session = make_session()
    with patch.object(hyperparallel, "OffloadSession", return_value=session):
        with hyperparallel.attach(trainer, OffloadConfig()):
            assert trainer.auto_offload_context is session
            with trainer.auto_offload_context:
                pass
    assert trainer.auto_offload_context is original
    session.close.assert_called_once()


def test_hyperparallel_facade_attaches_to_base_and_detects_duplicate():
    original = nullcontext()
    base = SimpleNamespace(auto_offload_context=original, graph_compiler=None)
    trainer = SimpleNamespace(base=base)
    with hyperparallel.attach(trainer, OffloadConfig()) as plugin:
        assert base.auto_offload_context is plugin.session
        assert not hasattr(trainer, "auto_offload_context")
        with pytest.raises(ValueError, match="built-in offload"):
            hyperparallel.attach(base, OffloadConfig())
    assert base.auto_offload_context is original


@pytest.mark.parametrize("trainer", [
    SimpleNamespace(),
    SimpleNamespace(auto_offload_context=object()),
    SimpleNamespace(auto_offload_context=nullcontext(), graph_compiler=object()),
    SimpleNamespace(base=SimpleNamespace(auto_offload_context=nullcontext(), graph_compiler=object())),
])
def test_hyperparallel_rejects_incompatible_or_duplicate_attachment(trainer):
    with pytest.raises(ValueError):
        hyperparallel.attach(trainer, OffloadConfig())


@pytest.mark.parametrize("config", [
    SimpleNamespace(compile=SimpleNamespace(enabled=True)),
    SimpleNamespace(accelerator=SimpleNamespace(pp_size=2)),
    SimpleNamespace(activation_checkpoint=SimpleNamespace(
        mode="selective", selective=SimpleNamespace(swap_regions=["attention"]),
    )),
])
def test_hyperparallel_respects_trainer_incompatibilities(config):
    original = nullcontext()
    base = SimpleNamespace(auto_offload_context=original, config=config)
    with pytest.raises(ValueError):
        hyperparallel.attach(SimpleNamespace(base=base), OffloadConfig())
    assert base.auto_offload_context is original


def test_hyperparallel_preserves_training_failure_when_cleanup_also_fails():
    trainer = SimpleNamespace(auto_offload_context=nullcontext())
    session = make_session()
    session.close.side_effect = RuntimeError("cleanup failed")
    with patch.object(hyperparallel, "OffloadSession", return_value=session):
        with pytest.raises(ValueError, match="training failed"):
            with hyperparallel.attach(trainer, OffloadConfig()):
                raise ValueError("training failed")
    assert isinstance(trainer.auto_offload_context, nullcontext)


def test_unused_session_close_requires_no_accelerator_and_is_idempotent():
    session = OffloadSession(OffloadConfig())
    with patch.object(ResidencyManager, "_get_copy_stream", side_effect=AssertionError("device initialized")):
        session.close()
        session.close()
    with pytest.raises(RuntimeError, match="closed"):
        with session:
            pass


def test_live_session_close_is_rejected():
    session = OffloadSession(OffloadConfig())
    with patch.object(session.executor, "reset"), patch.object(session, "_abort"):
        with pytest.raises(ValueError, match="training failed"):
            with session:
                with pytest.raises(RuntimeError, match="active"):
                    session.close()
                raise ValueError("training failed")


def test_pool_clear_preserves_pending_resources_if_fence_fails():
    pool = PinnedMemoryPool(1024)
    event = Mock()
    event.synchronize.side_effect = RuntimeError("incomplete copy")
    tensor = torch.zeros(4, dtype=torch.uint8)
    pool._pending[4] = [(tensor, event)]
    with pytest.raises(RuntimeError, match="incomplete copy"):
        pool.clear()
    assert pool._pending[4][0][0] is tensor


def test_compiled_backend_rejects_eager_only_codec():
    from hyper_offload import OffloadBackend

    codec = Mock(accepts=Mock(), encode=Mock(), decode=Mock())
    with pytest.raises(ValueError, match="raw transfers"):
        OffloadBackend(OffloadConfig(codec=codec))
