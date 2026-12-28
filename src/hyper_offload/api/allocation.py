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

from contextvars import ContextVar
from dataclasses import dataclass

import torch
from torch.utils._python_dispatch import _disable_current_modes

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


@dataclass
class AllocationConfig:
    """Configuration for optional temporary allocator cache priming."""

    enabled: bool = False
    max_preallocate_mb: int | None = None
    min_bytes: int = 1 << 20
    alignment_bytes: int = 1
    device: torch.device | str | None = None
    use_mem_pool: bool = False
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


class AllocationSession:
    """Prime the device allocator from a trace without touching model state.

    The session allocates temporary byte tensors, releases them, and leaves
    the backend caching allocator's blocks available for subsequent model
    allocations. It never wraps operators or changes an offload schedule.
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
        self.stats = {
            "enabled": self.config.enabled,
            "mem_pool": False,
            "requested_bytes": self.plan.total_bytes,
            "allocated_bytes": 0,
            "blocks": 0,
            "allocation_calls": 0,
            "failed": False,
        }

    def __enter__(self):
        if self._closed or self._token is not None:
            raise RuntimeError("AllocationSession is closed")
        if not self.config.enabled or not self.plan.buckets:
            return self
        try:
            self._enter_mem_pool()
            self._prime()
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
        device = self._resolve_device()
        backend = getattr(torch, device.type, None)
        pool_type = getattr(backend, "MemPool", None)
        use_mem_pool = getattr(backend, "use_mem_pool", None)
        if not callable(pool_type) or not callable(use_mem_pool):
            raise RuntimeError(f"{device.type} backend does not provide MemPool/use_mem_pool")
        self._pool = pool_type()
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

    def _prime(self) -> None:
        device = self._resolve_device()
        blocks = []
        with _disable_current_modes():
            # Reserve the selected peak as one contiguous free block.  The
            # caching allocator can split it for later requests, while a
            # single call avoids making allocator warmup itself a scheduling
            # bubble when a trace contains many distinct tensor sizes.
            blocks.append(torch.empty(self.plan.total_bytes, dtype=torch.uint8, device=device))
        self.stats["allocated_bytes"] = sum(block.numel() for block in blocks)
        self.stats["blocks"] = self.plan.block_count
        self.stats["allocation_calls"] = 1
        del blocks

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
