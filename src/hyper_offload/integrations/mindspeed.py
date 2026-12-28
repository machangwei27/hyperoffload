# Copyright 2026 Huawei Technologies Co., Ltd
# SPDX-License-Identifier: Apache-2.0
"""Attach offload to the Megatron schedule used by MindSpeed."""

from __future__ import annotations

import importlib
import inspect
import logging
from contextlib import nullcontext
from collections.abc import Callable
from functools import partial, update_wrapper
from types import ModuleType

from hyper_offload import OffloadConfig, OffloadSession, SavedTensorSession
from hyper_offload.integrations.checkpoint import expose_checkpoint_inputs

logger = logging.getLogger(__name__)


def _uses_fsdp2_model(model) -> bool:
    modules = model if isinstance(model, (list, tuple)) else (model,)
    for module in modules:
        parameters = getattr(module, "parameters", None)
        if callable(parameters) and any(
            hasattr(parameter, "device_mesh") and hasattr(parameter, "placements")
            for parameter in parameters()
        ):
            return True
    return False


class OffloadedSchedule:
    """Reuse a session across complete training schedules and bypass evaluation."""

    def __init__(self, schedule: Callable, config: OffloadConfig, session_factory: Callable) -> None:
        self.schedule = schedule
        self.config = config
        self.signature = inspect.signature(schedule)
        self.session_factory = session_factory
        self.session = None
        factory = session_factory.func if isinstance(session_factory, partial) else session_factory
        self._fsdp2_primed = isinstance(factory, type) and issubclass(factory, SavedTensorSession)
        self._closed = False
        update_wrapper(self, schedule, updated=())

    def __call__(self, *args, **kwargs):
        if self._closed:
            raise RuntimeError("offloaded schedule is closed")
        bound = self.signature.bind(*args, **kwargs)
        bound.apply_defaults()
        arguments = dict(bound.arguments)
        for name, parameter in self.signature.parameters.items():
            if parameter.kind == inspect.Parameter.VAR_KEYWORD:
                arguments.update(bound.arguments.get(name, {}))
        checkpoint_context = nullcontext()
        if getattr(self.config, "expose_checkpoint_inputs", False):
            checkpoint_context = expose_checkpoint_inputs(arguments.get("model"))
        with checkpoint_context:
            if arguments.get("forward_only", False):
                return self.schedule(*args, **kwargs)
            # FSDP2 creates unsharded parameter views lazily in its first schedule.
            # Keep that one-time materialization outside the steady-state trace.
            if not self._fsdp2_primed and _uses_fsdp2_model(arguments.get("model")):
                result = self.schedule(*args, **kwargs)
                self._fsdp2_primed = True
                return result
            if self.session is None:
                self.session = self.session_factory(self.config)
            with self.session:
                return self.schedule(*args, **kwargs)

    def close(self) -> None:
        """Close the owned session after all schedules have finished."""
        if not self._closed:
            if self.session is not None:
                self.session.close()
            self._closed = True


def wrap_schedule(schedule: Callable, config: OffloadConfig, session_factory: Callable = OffloadSession):
    """Wrap a caller-owned forward/backward schedule without installing a patch."""
    return OffloadedSchedule(schedule, config, session_factory)


class ScheduleFactory:
    """Cache wrappers for a schedule factory and explicitly own their cleanup."""

    def __init__(self, factory: Callable, config: OffloadConfig, session_factory: Callable | None = None) -> None:
        self.factory = factory
        self.config = config
        self.session_factory = session_factory
        self.schedules = {}
        self._closed = False
        update_wrapper(self, factory, updated=())

    def __call__(self, *args, **kwargs):
        if self._closed:
            raise RuntimeError("offload schedule factory is closed")
        schedule = self.factory(*args, **kwargs)
        key = id(schedule)
        if key not in self.schedules:
            if self.session_factory is None:
                self.schedules[key] = wrap_schedule(schedule, self.config)
            else:
                self.schedules[key] = wrap_schedule(schedule, self.config, self.session_factory)
        return self.schedules[key]

    def close(self) -> None:
        """Drain every owned schedule, preserving the first cleanup error."""
        error = None
        for schedule in self.schedules.values():
            try:
                schedule.close()
            except Exception as failure:  # noqa: BLE001
                if error is None:
                    error = failure
        if error is not None:
            raise error
        self._closed = True


def get_forward_backward_func_wrapper(factory: Callable, config: OffloadConfig) -> ScheduleFactory:
    """Build a factory wrapper using an explicit framework-independent config."""
    return ScheduleFactory(factory, config)


class MindSpeedPlugin:
    """Restore the patched factory and close owned sessions on context exit."""

    def __init__(self, target: ModuleType, config: OffloadConfig, session_factory: Callable | None = None) -> None:
        self.target = target
        self.original = target.get_forward_backward_func
        if isinstance(self.original, ScheduleFactory):
            raise RuntimeError("HyperOffload is already installed on this schedule factory")  # noqa: TRY004
        self.factory = ScheduleFactory(self.original, config, session_factory)
        self._closed = False
        target.get_forward_backward_func = self.factory

    def __enter__(self) -> MindSpeedPlugin:  # noqa: PYI034
        if self._closed:
            raise RuntimeError("MindSpeed plugin is closed")
        return self

    def close(self) -> None:
        """Remove this patch without overwriting a later patch from another owner."""
        if self._closed:
            return
        if self.target.get_forward_backward_func is self.factory:
            self.target.get_forward_backward_func = self.original
        self.factory.close()
        self._closed = True

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        try:
            self.close()
        except Exception:
            if exc_type is None:
                raise
            logger.exception("HyperOffload cleanup failed during training error handling")
        return False


def install(config: OffloadConfig, *, target: ModuleType | None = None,
            session_factory: Callable | None = None) -> MindSpeedPlugin:
    """Install after MindSpeed initialization and before starting Megatron training.

    Disable MindSpeed's built-in HyperOffload switch when using this adapter.
    The default target is imported only when this explicit installation runs.
    A caller may supply a compatible schedule-factory module instead.
    """
    if target is None:
        target = importlib.import_module("megatron.training.training")
    return MindSpeedPlugin(target, config, session_factory)
