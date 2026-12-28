# Copyright 2026 Huawei Technologies Co., Ltd
# SPDX-License-Identifier: Apache-2.0
"""Bounded, opt-in eager offload of large tensors saved by native autograd."""

from __future__ import annotations

import logging
import math
import weakref
from contextlib import nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from statistics import median
from threading import RLock, get_ident

import torch

from hyper_offload.api.config import OffloadConfig
from hyper_offload.runtime.bandwidth import TransferProfile, calibrate_bandwidth
from hyper_offload.runtime.device_memory import DeviceMemoryPool, ReuseFence
from hyper_offload.runtime.pinned_memory import HostBudgetExceeded, PinnedMemoryPool

_active_saved = ContextVar("hyper_offload_saved_session", default=None)
logger = logging.getLogger(__name__)


@dataclass
class _Snapshot:
    index: int
    host: torch.Tensor
    device: torch.device
    source: weakref.ReferenceType
    version: int
    generation: int
    reloaded: bool = False


def prefetch_depth(profile: TransferProfile, size: int, gap_ms: float, budget: int) -> int:
    """Look ahead by a measured H2D latency, capped by available device bytes."""
    if gap_ms <= 0 or not math.isfinite(gap_ms):
        return 0
    return min(budget // size, math.ceil(profile.duration_ms(size, "h2d") / gap_ms))


class SavedTensorSession:
    """Offload contiguous non-leaf saves, including inside opaque operators.

    Unlike the dispatch planner, this path works from the first forward pass.
    Host capacity limits snapshots; the device budget caps speculative reloads.
    Use one session per device and enclose a complete forward/backward step.
    """

    def __init__(self, config: OffloadConfig, *, min_bytes: int = 1024**2, trace_transfers: bool = False):
        if isinstance(min_bytes, bool) or not isinstance(min_bytes, int) or min_bytes < 1:
            raise ValueError("min_bytes must be a positive integer")
        if config.codec is not None or config.planner is not None:
            raise ValueError("saved tensor offload requires raw transfers and its built-in streaming policy")
        self.profile = config.transfer_profile
        self.min_bytes = min_bytes
        self.trace_transfers = trace_transfers
        self.pool = PinnedMemoryPool(config.max_offload_activation_mb * 1024**2)
        self.device_pool = None
        if config.device_pool is not None and config.device_pool.enabled:
            self.device_pool = DeviceMemoryPool(config.device_pool.max_cached_mb * 1024**2)
        self._budget = config.max_resident_activation_mb * 1024**2
        self._generation = 0
        self._stream = None
        self._closed = False
        self._token = None
        self._order = {}
        self._order_candidates = {}
        self._read_workers = set()
        self._worker_reads = {}
        self._concurrent = False
        self._lock = RLock()
        self._gap_ms = None
        self.mode = "warmup"
        self.prefetch_enabled = True
        self.stats = {}
        self._device_allocations = []
        self._consumer_streams = []

    def __enter__(self):
        from hyper_offload.api.session import OffloadSession

        if self._closed or self._token is not None or _active_saved.get() or OffloadSession.get_active():
            raise RuntimeError("closed or nested saved tensor session")
        if self.profile is None:
            self.profile = calibrate_bandwidth()
        self._generation += 1
        self._packets = []
        self._ready = {}
        self._prefetched_bytes = 0
        self._reads = []
        self._read_workers = set()
        self._worker_reads = {}
        self._events = []
        self.stats = {"d2h_nodes": 0, "h2d_nodes": 0, "d2h_bytes": 0, "h2d_bytes": 0,
                      "unloaded_without_reload": 0, "repeat_reloads": 0,
                      "prefetch_hits": 0, "prefetch_peak_bytes": 0}
        self._hooks = torch.autograd.graph.saved_tensors_hooks(self._pack, self._unpack)
        self._hooks.__enter__()
        self._token = _active_saved.set(self)
        return self

    def _transfer_range(self, direction, packet):
        if not self.trace_transfers:
            return nullcontext()
        return torch.profiler.record_function(
            f"HyperOffload::{direction} step={packet.generation} packet={packet.index}"
        )

    def _pack(self, tensor):
        size = tensor.numel() * tensor.element_size()
        if (size < self.min_bytes or tensor.device.type not in ("cuda", "npu")
                or tensor.is_leaf or not tensor.is_contiguous() or tensor._base is not None
                or tensor.storage_offset() or tensor.untyped_storage().nbytes() != size
                or self.stats["d2h_bytes"] + size > self.pool.max_host_bytes):
            return tensor.detach(), tensor._version
        if self._stream is None:
            self._stream = torch.Stream(device=tensor.device)
        if self._stream.device != tensor.device:
            raise ValueError("saved tensor offload supports one device per session")
        try:
            block = self.pool.acquire(size)
        except HostBudgetExceeded:
            # Capacity includes bucket padding and cached buffers from prior steps.
            return tensor.detach(), tensor._version
        host = block.view(tensor.dtype).view(tensor.shape)
        packet = _Snapshot(len(self._packets), host, tensor.device, weakref.ref(tensor),
                           tensor._version, self._generation)
        with self._lock:
            self._packets.append(packet)
        # Producer -> DMA -> consumer. All D2H and H2D use one ordered stream.
        self._stream.wait_stream(torch.accelerator.current_stream(tensor.device))
        tensor.record_stream(self._stream)
        with self._stream, self._transfer_range("D2H", packet):
            host.copy_(tensor.detach(), non_blocking=True)
        self.stats["d2h_nodes"] += 1
        self.stats["unloaded_without_reload"] += 1
        self.stats["d2h_bytes"] += size
        return packet

    def _reload(self, packet):
        with self._stream, self._transfer_range("H2D", packet):
            if self.device_pool is None:
                restored = packet.host.to(device=packet.device, non_blocking=True)
            else:
                raw = self.device_pool.acquire(packet.host.nbytes, packet.device)
                try:
                    restored = raw.view(packet.host.dtype).view(packet.host.shape)
                    restored.copy_(packet.host, non_blocking=True)
                    self._device_allocations.append(raw)
                except BaseException:
                    self.device_pool.release(raw)
                    raise
            event = torch.Event(device=packet.device)
            event.record(self._stream)
        # Count the submitted copy, never the later consumption of a prefetched packet.
        self.stats["h2d_nodes"] += 1
        if packet.reloaded:
            self.stats["repeat_reloads"] += 1
        else:
            packet.reloaded = True
            self.stats["unloaded_without_reload"] -= 1
        self.stats["h2d_bytes"] += packet.host.nbytes
        return restored, event

    def _unpack(self, saved):
        if not isinstance(saved, _Snapshot):
            tensor, version = saved
            if tensor._version != version:
                raise RuntimeError("a saved tensor was modified in-place")
            return tensor
        if self._token is None or saved.generation != self._generation:
            raise RuntimeError("backward must run inside the original saved tensor session")
        with self._lock:
            source = saved.source()
            if source is not None and source._version != saved.version:
                raise RuntimeError("a saved tensor was modified in-place")
            worker = get_ident()
            consumer = torch.accelerator.current_stream(saved.device)
            ready = self._ready.pop(saved.index, None)
            if ready is not None:
                self._prefetched_bytes -= saved.host.nbytes
                self.stats["prefetch_hits"] += 1
            tensor, done = ready if ready is not None else self._reload(saved)
            consumer.wait_event(done)
            tensor.record_stream(consumer)
            if self.device_pool is not None and all(stream is not consumer for stream in self._consumer_streams):
                self._consumer_streams.append(consumer)
            if self.mode == "warmup":
                event = torch.Event(device=saved.device, enable_timing=True)
                event.record(consumer)
                self._events.append(event)
                self._reads.append(saved.index)
                self._read_workers.add(worker)
                self._worker_reads.setdefault(worker, []).append(saved.index)
            self._prefetch(saved)
            return tensor

    def _prefetch(self, saved):
        size = saved.host.nbytes
        if self.mode == "warmup" or not self.prefetch_enabled:
            return
        depth = (min(1, self._budget // size) if self._gap_ms is None else
                 prefetch_depth(self.profile, size, self._gap_ms, self._budget))
        index = saved.index
        for _ in range(min(depth, len(self._packets))):
            index = self._order_candidates.get(index, self._order.get(index, index - 1))
            if index < 0 or index >= len(self._packets) or index == saved.index:
                break
            if index in self._ready:
                continue
            packet = self._packets[index]
            if self._prefetched_bytes + packet.host.nbytes > self._budget:
                break
            self._ready[index] = self._reload(packet)
            self._prefetched_bytes += packet.host.nbytes
            self.stats["prefetch_peak_bytes"] = max(self.stats["prefetch_peak_bytes"], self._prefetched_bytes)

    @staticmethod
    def _compile_concurrent_order(worker_reads):
        """Return only successors shared by all observed worker paths."""
        candidates = {}
        for path in worker_reads.values():
            for current, successor in zip(path, path[1:]):
                candidates.setdefault(current, set()).add(successor)
        return {
            current: next(iter(successors))
            for current, successors in candidates.items()
            if len(successors) == 1
        }

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            self._hooks.__exit__(exc_type, exc_value, traceback)
            if self._stream is not None:
                self._stream.synchronize()
            if self._device_allocations:
                fences = []
                for stream in self._consumer_streams:
                    try:
                        event = torch.Event(device=self._device_allocations[0].device)
                        event.record(stream)
                        fences.append(event)
                    except (AttributeError, RuntimeError):
                        stream.synchronize()
                fence = ReuseFence(*fences) if fences else None
                for raw in self._device_allocations:
                    self.device_pool.release(raw, fence)
            for packet in self._packets:
                self.pool.release(packet.host)
            if exc_type is None and self.mode == "warmup" and self._reads:
                self._events[-1].synchronize()
                gaps = [a.elapsed_time(b) for a, b in zip(self._events, self._events[1:])]
                self._gap_ms = median(gaps) if gaps else None
                self._concurrent = len(self._read_workers) > 1
                if self._concurrent:
                    # A global read list is not a valid schedule when workers
                    # race.  Keep only successors agreed on by every worker;
                    # divergent branches use exact demand restore instead of a
                    # speculative copy from another branch.
                    self._order_candidates = self._compile_concurrent_order(self._worker_reads)
                    self._order = {}
                else:
                    self._order = dict(zip(self._reads, self._reads[1:] + [-1]))
                    self._order_candidates = {}
                self.mode = "replay"
        except Exception:
            self._closed = True
            if exc_type is None:
                raise
            logger.exception("Discarding saved tensor session after cleanup failure")
        finally:
            self._ready.clear()
            self._packets.clear()
            self._events.clear()
            self._device_allocations.clear()
            self._consumer_streams.clear()
            self._hooks = None
            _active_saved.reset(self._token)
            self._token = None
        return False

    def close(self):
        if self._token is not None:
            raise RuntimeError("cannot close an active saved tensor session")
        self.pool.clear()
        if self.device_pool is not None:
            self.device_pool.clear()
        self._closed = True
