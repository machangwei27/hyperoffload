# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Optional allocator cache priming parallel to HyperOffload residency."""

from __future__ import annotations

import threading
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes

from hyper_offload.ir.allocation import AllocationPlan
from hyper_offload.ir.artifact import TraceArtifact
from hyper_offload.ir.trace import ActivationTrace
from hyper_offload.planning.allocation import build_allocation_plan


# An active allocation warmup owns the allocator cache it just primed.  Eager
# replay consults this marker to avoid trimming those blocks at the next
# session boundary.
_active_allocation: ContextVar[AllocationSession | None] = ContextVar(
    "hyper_offload_active_allocation", default=None
)

_CACHE_RECLAIM_RESERVED_NUMERATOR = 935
_CACHE_RECLAIM_RESERVED_DENOMINATOR = 1000
_CACHE_RECLAIM_MIN_INACTIVE_BYTES = 512 * 1024**2
_ALLOCATION_OP_NAMES = {
    "aten.empty.default",
    "aten.empty.memory_format",
    "aten.empty_strided.default",
    "aten.new_empty.default",
    "aten.new_empty_strided.default",
    "aten._to_copy.default",
    "fsdp.all_gather_copy_in.default",
}


class _AllocatorReclaimMode(TorchDispatchMode):
    """Reclaim NPU virtual addresses without changing tensor ownership."""

    def __init__(self):
        super().__init__()
        self._lock = threading.Lock()
        self._threshold_bytes = None
        self.reclaim_count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if str(func) in _ALLOCATION_OP_NAMES:
            self._reclaim()
        with _disable_current_modes():
            return func(*args, **(kwargs or {}))

    def _reclaim(self):
        backend = getattr(torch, "npu", None)
        if backend is None or not callable(getattr(backend, "is_initialized", None)):
            return
        if not backend.is_initialized():
            return
        stats_fn = getattr(backend, "memory_stats_as_nested_dict", None)
        properties_fn = getattr(backend, "get_device_properties", None)
        reclaim_fn = getattr(backend, "empty_virt_addr_cache", None)
        current_device = getattr(backend, "current_device", None)
        if not all(callable(fn) for fn in (stats_fn, properties_fn, reclaim_fn, current_device)):
            return
        with self._lock:
            if self._threshold_bytes is None:
                properties = properties_fn(current_device())
                self._threshold_bytes = (
                    properties.total_memory
                    * _CACHE_RECLAIM_RESERVED_NUMERATOR
                    // _CACHE_RECLAIM_RESERVED_DENOMINATOR
                )
            stats = stats_fn()
            reserved = stats["reserved_bytes"]["all"]["current"]
            allocated = stats["allocated_bytes"]["all"]["current"]
            if (
                reserved < self._threshold_bytes
                or reserved - allocated < _CACHE_RECLAIM_MIN_INACTIVE_BYTES
            ):
                return
            try:
                reclaim_fn()
                self.reclaim_count += 1
            except RuntimeError as error:
                if "Unsupported config for empty_virt_addr_cache" not in str(error):
                    raise


@dataclass
class AllocationConfig:
    """Configuration for optional temporary allocator cache priming."""

    enabled: bool = False
    max_preallocate_mb: int | None = None
    min_bytes: int = 1 << 20
    alignment_bytes: int = 1
    device: torch.device | str | None = None
    use_mem_pool: bool = False
    trim_before_prime: bool = True
    reclaim_virtual_cache: bool = True
    best_effort: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise TypeError("enabled must be a boolean")
        if self.max_preallocate_mb is not None:
            if (
                isinstance(self.max_preallocate_mb, bool)
                or not isinstance(self.max_preallocate_mb, int)
                or self.max_preallocate_mb < 0
            ):
                raise ValueError("max_preallocate_mb must be a nonnegative integer or None")
        for name in ("min_bytes", "alignment_bytes"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= (0 if name == "alignment_bytes" else -1)
            ):
                raise ValueError(f"{name} must be a {'positive' if name == 'alignment_bytes' else 'nonnegative'} integer")
        if not isinstance(self.best_effort, bool):
            raise TypeError("best_effort must be a boolean")
        if not isinstance(self.use_mem_pool, bool):
            raise TypeError("use_mem_pool must be a boolean")
        if not isinstance(self.trim_before_prime, bool):
            raise TypeError("trim_before_prime must be a boolean")
        if not isinstance(self.reclaim_virtual_cache, bool):
            raise TypeError("reclaim_virtual_cache must be a boolean")


class AllocationSession:
    """Prime the device allocator from a trace without touching model state.

    The session allocates temporary byte tensors, releases them, and leaves
    the backend caching allocator's blocks available for subsequent model
    allocations. ``activate`` may add allocator-only virtual-cache reclaim;
    it never changes an offload schedule or tensor ownership.
    """

    def __init__(
        self,
        trace_or_artifact: ActivationTrace | TraceArtifact,
        config: AllocationConfig | None = None,
        *,
        plan: AllocationPlan | None = None,
    ) -> None:
        self.config = config if config is not None else AllocationConfig()
        if not isinstance(self.config, AllocationConfig):
            raise TypeError("config must be an AllocationConfig")
        self.plan = plan if plan is not None else build_allocation_plan(
            trace_or_artifact,
            max_bytes=(
                None
                if self.config.max_preallocate_mb is None
                else self.config.max_preallocate_mb * 1024**2
            ),
            min_bytes=self.config.min_bytes,
            alignment_bytes=self.config.alignment_bytes,
        )
        if not isinstance(self.plan, AllocationPlan):
            raise TypeError("plan must be an AllocationPlan")
        self._closed = False
        self._token = None
        self._pool = None
        self._pool_context = None
        self._primed = False
        self.stats = {
            "enabled": self.config.enabled,
            "mem_pool": False,
            "requested_bytes": self.plan.total_bytes,
            "allocated_bytes": 0,
            "blocks": 0,
            "allocation_calls": 0,
            "virtual_cache_reclaims": 0,
            "failed": False,
        }

    def __enter__(self):
        if self._closed or self._token is not None:
            raise RuntimeError("AllocationSession is closed")
        if not self.config.enabled or not self.plan.buckets:
            return self
        try:
            self._prime_once()
            self._enter_mem_pool()
            self._token = _active_allocation.set(self)
        except RuntimeError as error:
            self.stats["failed"] = True
            self._leave_mem_pool()
            if not self.config.best_effort or "out of memory" not in str(error).lower():
                raise
        return self

    def _enter_mem_pool(self) -> None:
        if not self.config.use_mem_pool:
            return
        if self._pool is None:
            device = self._resolve_device()
            backend = getattr(torch, device.type, None)
            pool_type = getattr(backend, "MemPool", None)
            if not callable(pool_type):
                raise RuntimeError(f"{device.type} backend does not provide MemPool/use_mem_pool")
            self._pool = pool_type()
        device = self._resolve_device()
        backend = getattr(torch, device.type, None)
        use_mem_pool = getattr(backend, "use_mem_pool", None)
        if not callable(use_mem_pool):
            raise RuntimeError(f"{device.type} backend does not provide MemPool/use_mem_pool")
        self._pool_context = use_mem_pool(self._pool, device=device)
        self._pool_context.__enter__()
        self.stats["mem_pool"] = True

    def _resolve_device(self):
        device = self.config.device
        if device is not None:
            return torch.device(device)
        if not torch.accelerator.is_available():
            return torch.device("cpu")
        device = torch.device(torch.accelerator.current_accelerator())
        if device.index is not None:
            return device
        backend = getattr(torch, device.type, None)
        current_device = getattr(backend, "current_device", None)
        if callable(current_device):
            return torch.device(device.type, current_device())
        return device

    def _prime_once(self) -> None:
        if self._primed:
            return
        device = self._resolve_device()
        blocks = []
        if self.config.trim_before_prime and not self.config.use_mem_pool:
            self._trim_allocator_cache()
        # A MemPool must own the priming allocation.  Enter it only for this
        # operation; the caller may later activate the same pool around each
        # steady-state schedule without retaining a context across framework
        # setup calls such as ``empty_cache``.
        if self.config.use_mem_pool:
            self._enter_mem_pool()
        try:
            with _disable_current_modes():
                # Reserve the selected peak as one contiguous free block.  The
                # backend allocator can split it for later requests, while a
                # single call avoids making warmup itself a scheduling bubble
                # when a trace contains many distinct tensor sizes.
                blocks.append(torch.empty(self.plan.total_bytes, dtype=torch.uint8, device=device))
        finally:
            self._leave_mem_pool()
        self.stats["allocated_bytes"] = sum(block.numel() for block in blocks)
        self.stats["blocks"] = self.plan.block_count
        self.stats["allocation_calls"] = 1
        del blocks
        self._primed = True

    @staticmethod
    def _trim_allocator_cache() -> None:
        """Drop inactive default-allocator segments before reserving the pool."""
        for name in ("npu", "cuda"):
            backend = getattr(torch, name, None)
            initialized = getattr(backend, "is_initialized", None)
            empty_cache = getattr(backend, "empty_cache", None)
            if backend is not None and callable(initialized) and initialized() and callable(empty_cache):
                empty_cache()
                return

    @contextmanager
    def activate(self):
        """Run one steady-state call with this allocator pool active.

        The pool stays owned by this session, but the backend context is
        scoped to the model call.  This is important for frameworks that call
        ``empty_cache`` during setup or teardown, which cannot run while a
        backend MemPool capture is active.
        """
        if self._closed:
            raise RuntimeError("AllocationSession is closed")
        if not self.config.enabled or not self.plan.buckets:
            yield self
            return
        try:
            self._prime_once()
        except RuntimeError as error:
            self.stats["failed"] = True
            self._leave_mem_pool()
            if not self.config.best_effort or "out of memory" not in str(error).lower():
                raise
            yield self
            return
        self._enter_mem_pool()
        token = _active_allocation.set(self)
        reclaim_enabled = self.config.reclaim_virtual_cache
        if reclaim_enabled:
            # ActivationDispatchMode already performs this reclaim while an
            # offload session is active.  Stacking another dispatch mode would
            # bypass that executor when delegating the operator.
            from hyper_offload.api.session import OffloadSession

            reclaim_enabled = OffloadSession.get_active() is None
        reclaim_mode = _AllocatorReclaimMode() if reclaim_enabled else None
        try:
            if reclaim_mode is not None:
                reclaim_mode.__enter__()
            yield self
        finally:
            if reclaim_mode is not None:
                reclaim_mode.__exit__(None, None, None)
                self.stats["virtual_cache_reclaims"] += reclaim_mode.reclaim_count
            _active_allocation.reset(token)
            self._leave_mem_pool()

    def close(self) -> None:
        """Close the control object; cached allocator blocks remain available."""
        if self._closed:
            return
        try:
            self._leave_mem_pool()
        finally:
            if self._token is not None:
                _active_allocation.reset(self._token)
                self._token = None
            self._closed = True

    def _leave_mem_pool(self) -> None:
        if self._pool_context is None:
            return
        try:
            self._pool_context.__exit__(None, None, None)
        finally:
            self._pool_context = None

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        self.close()
        return False


class AllocatorSchedule:
    """Trace once, then run ordinary eager calls from an allocator pool.

    This wrapper never installs residency actions or moves a tensor between
    devices. The first call is captured by :class:`TraceSession` only to
    estimate concurrent storage demand; subsequent calls execute the original
    schedule under :meth:`AllocationSession.activate`.
    """

    def __init__(
        self,
        schedule,
        allocation_config: AllocationConfig,
        *,
        trace_config=None,
    ):
        if not callable(schedule):
            raise TypeError("schedule must be callable")
        if not isinstance(allocation_config, AllocationConfig):
            raise TypeError("allocation_config must be an AllocationConfig")
        self.schedule = schedule
        self.config = allocation_config
        self.trace_config = trace_config
        self.trace_session = None
        self.allocation_session = None
        self._closed = False

    def __call__(self, *args, **kwargs):
        if self._closed:
            raise RuntimeError("AllocatorSchedule is closed")
        if not self.config.enabled:
            return self.schedule(*args, **kwargs)
        if self.allocation_session is None:
            from hyper_offload.api.config import OffloadConfig
            from hyper_offload.api.session import TraceSession

            if self.trace_session is None:
                self.trace_session = TraceSession(
                    self.trace_config
                    if self.trace_config is not None
                    else OffloadConfig(max_resident_activation_mb=1, trim_before_replay=False)
                )
            with self.trace_session:
                result = self.schedule(*args, **kwargs)
            self.allocation_session = AllocationSession(
                self.trace_session.trace_artifact,
                self.config,
            )
            return result
        with self.allocation_session.activate():
            return self.schedule(*args, **kwargs)

    def close(self) -> None:
        """Release the trace and allocator control objects."""
        if self._closed:
            return
        error = None
        if self.allocation_session is not None:
            try:
                self.allocation_session.close()
            except Exception as failure:  # noqa: BLE001
                error = failure
            finally:
                self.allocation_session = None
        if self.trace_session is not None:
            try:
                self.trace_session.close()
            except Exception as failure:  # noqa: BLE001
                if error is None:
                    error = failure
        self._closed = True
        if error is not None:
            raise error

    def __enter__(self):
        if self._closed:
            raise RuntimeError("AllocatorSchedule is closed")
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False


def wrap_allocator_schedule(schedule, allocation_config: AllocationConfig, *, trace_config=None):
    """Construct an offload-free trace-and-pool wrapper for ``schedule``."""
    return AllocatorSchedule(schedule, allocation_config, trace_config=trace_config)
