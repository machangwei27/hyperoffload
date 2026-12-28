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
"""Reusable device byte buffers for asynchronous HyperOffload transfers."""

from __future__ import annotations

import threading
from collections import defaultdict

import torch
from torch.utils._python_dispatch import _disable_current_modes


class ReuseFence:
    """A small composite fence used before a device buffer can be reused."""

    def __init__(self, *fences: object):
        self._fences = tuple(fence for fence in fences if fence is not None)

    def query(self) -> bool:
        return all(fence.query() for fence in self._fences)

    def synchronize(self) -> None:
        for fence in self._fences:
            fence.synchronize()


class DeviceMemoryPool:
    """Cache exact-sized device byte buffers behind stream lifetime fences.

    The pool deliberately does not suballocate a large arena.  Reusing the
    exact storage size keeps ``UntypedStorage.size()`` and aliasing semantics
    identical to a normal ``torch.empty`` allocation, which is important for
    eager dynamic graphs.  Pending entries are never synchronously waited on
    by ``acquire``; allocating a new buffer is preferable to turning a
    prefetch into a compute-stream stall.
    """

    def __init__(self, max_cached_bytes: int):
        if isinstance(max_cached_bytes, bool) or not isinstance(max_cached_bytes, int):
            raise TypeError("max_cached_bytes must be an integer")
        if max_cached_bytes <= 0:
            raise ValueError("max_cached_bytes must be positive")
        self.max_cached_bytes = max_cached_bytes
        self._available: dict[tuple[str, int | None, int], list[torch.Tensor]] = defaultdict(list)
        self._pending: dict[tuple[str, int | None, int], list[tuple[torch.Tensor, ReuseFence]]] = defaultdict(list)
        self._cached_bytes = 0
        self._lock = threading.Lock()
        self.stats = {
            "hits": 0,
            "misses": 0,
            "released": 0,
            "dropped": 0,
            "pending": 0,
            "cached_bytes": 0,
        }

    @staticmethod
    def _key(size: int, device: torch.device) -> tuple[str, int | None, int]:
        return device.type, device.index, size

    @property
    def cached_bytes(self) -> int:
        return self._cached_bytes

    def _drain_locked(self, key=None) -> None:
        keys = (key,) if key is not None else tuple(self._pending)
        for pending_key in keys:
            entries = self._pending.get(pending_key)
            if not entries:
                continue
            waiting = []
            for tensor, fence in entries:
                if fence.query():
                    self._available[pending_key].append(tensor)
                else:
                    waiting.append((tensor, fence))
            if waiting:
                self._pending[pending_key] = waiting
            else:
                self._pending.pop(pending_key, None)
        self.stats["pending"] = sum(len(entries) for entries in self._pending.values())

    def _evict_available_locked(self, required: int) -> None:
        while self._cached_bytes + required > self.max_cached_bytes:
            victim_key = next((key for key, entries in self._available.items() if entries), None)
            if victim_key is None:
                return
            tensor = self._available[victim_key].pop()
            self._cached_bytes -= tensor.numel()
            if not self._available[victim_key]:
                self._available.pop(victim_key, None)

    def acquire(self, size: int, device: torch.device) -> torch.Tensor:
        """Return an exact-sized buffer, reusing only a completed entry."""
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise ValueError("size must be a positive integer")
        device = torch.device(device)
        key = self._key(size, device)
        with self._lock:
            self._drain_locked(key)
            entries = self._available.get(key)
            if entries:
                tensor = entries.pop()
                self._cached_bytes -= size
                if not entries:
                    self._available.pop(key, None)
                self.stats["hits"] += 1
                self.stats["cached_bytes"] = self._cached_bytes
                return tensor
            self.stats["misses"] += 1

        # Keep allocator operations out of the active TorchDispatchMode.
        with _disable_current_modes():
            return torch.empty(size, dtype=torch.uint8, device=device)

    def release(self, tensor: torch.Tensor, fence: object | None = None) -> bool:
        """Return *tensor* to the pool, or drop it when the cache is full."""
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.uint8:
            raise TypeError("device pool accepts contiguous uint8 tensors")
        if not tensor.is_contiguous() or tensor.numel() <= 0:
            raise ValueError("device pool accepts non-empty contiguous tensors")
        size = tensor.numel()
        if size > self.max_cached_bytes:
            self.stats["dropped"] += 1
            return False
        key = self._key(size, tensor.device)
        if fence is not None and not isinstance(fence, ReuseFence):
            fence = ReuseFence(fence)
        with self._lock:
            self._drain_locked(key)
            self._evict_available_locked(size)
            if self._cached_bytes + size > self.max_cached_bytes:
                self.stats["dropped"] += 1
                return False
            if fence is not None and not fence.query():
                self._pending[key].append((tensor, fence))
            else:
                self._available[key].append(tensor)
            self._cached_bytes += size
            self.stats["released"] += 1
            self.stats["cached_bytes"] = self._cached_bytes
            self.stats["pending"] = sum(len(entries) for entries in self._pending.values())
            return True

    def clear(self) -> None:
        """Drop cached buffers after the owning offload session is closed."""
        with self._lock:
            for entries in self._pending.values():
                for _, fence in entries:
                    fence.synchronize()
            self._available.clear()
            self._pending.clear()
            self._cached_bytes = 0
            self.stats["cached_bytes"] = 0
            self.stats["pending"] = 0

