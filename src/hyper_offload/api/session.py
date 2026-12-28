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
"""Activation offload session built on TorchDispatchMode."""

from __future__ import annotations

import contextvars
import logging
import os
import sys
import threading
import time
from contextlib import nullcontext
from dataclasses import replace

import torch
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes

from hyper_offload.api.config import OffloadConfig
from hyper_offload.execution.base import BaseExecutor
from hyper_offload.execution.graph_lanes import GraphLanes
from hyper_offload.execution.replay import (
    AdaptiveReplayExecutor,
    GraphReplayExecutor,
    ReplayExecutor,
    SavedTensorReplayExecutor,
)
from hyper_offload.execution.warmup import WarmupExecutor
from hyper_offload.ir.artifact import TraceArtifact
from hyper_offload.ir.schedule import ResidencySchedule
from hyper_offload.planning.peak import PeakResidencyPlanner
from hyper_offload.planning.validation import validate_schedule
from hyper_offload.runtime.bandwidth import TransferProfile
from hyper_offload.runtime.device_memory import DeviceMemoryPool
from hyper_offload.runtime.residency import ResidencyManager

logger = logging.getLogger(__name__)

_CACHE_RECLAIM_RESERVED_NUMERATOR = 935
_CACHE_RECLAIM_RESERVED_DENOMINATOR = 1000
_CACHE_RECLAIM_MIN_INACTIVE_BYTES = 512 * 1024**2
_ALLOCATION_OPS = {
    torch.ops.aten.empty.memory_format,
    torch.ops.aten.empty_strided.default,
    torch.ops.aten.new_empty.default,
    torch.ops.aten.new_empty_strided.default,
    torch.ops.aten._to_copy.default,
}


def _is_instrumentation_op(func) -> bool:
    """Return whether *func* is a profiler marker with no model state."""
    name = str(func)
    return name.startswith(("profiler._record_function_", "aten._record_function_"))


def _inside_input_pipeline() -> bool:
    """Keep batch construction and device staging out of the model trace."""
    frame = sys._getframe(1)  # pylint: disable=protected-access
    while frame is not None:
        filename = frame.f_code.co_filename.replace("\\", "/")
        name = frame.f_code.co_name
        if (
            name in {"get_batch", "get_batch_on_this_tp_rank", "_next_data", "__getitem__"}
            or "/torch/utils/data/" in filename
            or "/core/datasets/" in filename
        ):
            return True
        frame = frame.f_back
    return False


def _empty_accelerator_cache(*, retain_physical: bool = False) -> bool | None:
    """Release inactive cache through the initialized accelerator backend."""
    for name in ("npu", "cuda"):
        backend = getattr(torch, name, None)
        if backend is not None and backend.is_initialized():
            virtual_trim = getattr(backend, "empty_virt_addr_cache", None)
            if retain_physical and name == "npu" and callable(virtual_trim):
                try:
                    virtual_trim()
                except RuntimeError as error:
                    if "Unsupported config for empty_virt_addr_cache" not in str(error):
                        raise
                else:
                    return True
            backend.empty_cache()
            return False
    return None


def _inside_fsdp_internal() -> bool:
    """Keep parameter gather and reshard operations out of activation tracking."""
    frame = sys._getframe(1)  # pylint: disable=protected-access
    while frame is not None:
        if "/torch/distributed/fsdp/_fully_shard/" in frame.f_code.co_filename:
            return True
        frame = frame.f_back
    return False


# Context variable tracking the active OffloadSession (set on __enter__).
_active_session: contextvars.ContextVar[OffloadSession | None] = contextvars.ContextVar("_active_session", default=None)


class ActivationDispatchMode(TorchDispatchMode):
    """Dispatch mode that delegates to a :class:`BaseExecutor`.

    The executor (warmup or replay) is selected by
    :class:`OffloadSession` and never swapped while this mode
    is active.
    """

    def __init__(self, session: OffloadSession):
        super().__init__()
        self.session = session

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # pylint: disable=unused-argument
        """Dispatch a torch operation."""
        # torch_npu may insert record_function markers around DataLoader and
        # communication calls only on some iterations.  They have no tensor
        # residency effects and must not perturb the replay operator sequence.
        if _is_instrumentation_op(func):
            with _disable_current_modes():
                return func(*args, **(kwargs or {}))
        if _inside_input_pipeline():
            with _disable_current_modes():
                return func(*args, **(kwargs or {}))
        self.session._reclaim_before_allocation(func)
        if _inside_fsdp_internal():
            with _disable_current_modes():
                return func(*args, **(kwargs or {}))
        return self.session.executor.dispatch(func, args, kwargs)


class OffloadSession:
    """Manage warmup and replay for activation residency control.

    Holds lifecycle state and a single active executor (:class:`WarmupExecutor`
    or :class:`ReplayExecutor`). The executor is switched during the
    warmup → replay transition in :meth:`__exit__`.
    """

    def __init__(
        self,
        config: OffloadConfig,
        *,
        _capture_only: bool = False,
        _online_eviction: bool = True,
    ):
        self.mode: str = "warmup"
        self._closed = False
        self._config = config
        self._capture_only = _capture_only
        self._trace_artifact: TraceArtifact | None = None
        self._fast_replay = config.fast_replay
        self._memory_limit_bytes = config.max_resident_activation_mb * 1024**2

        calibrated = (config.transfer_profile is not None
                      and config.transfer_profile.source == "pinned_host")
        self.planner = config.planner if config.planner is not None else PeakResidencyPlanner(
            enable_communication_masking=calibrated,
            transfer_window_scale=1.0 if calibrated else None,
        )
        device_pool = None
        if config.device_pool is not None and config.device_pool.enabled:
            device_pool = DeviceMemoryPool(config.device_pool.max_cached_mb * 1024**2)
        self.residency_manager = ResidencyManager(
            max_host_bytes=config.max_offload_activation_mb * 1024**2,
            codec=config.codec,
            allow_pageable_fallback=True,
            device_pool=device_pool,
        )
        self.executor: WarmupExecutor | ReplayExecutor = WarmupExecutor(
            residency_manager=self.residency_manager,
            memory_limit_bytes=config.max_resident_activation_mb * 1024**2,
            transfer_profile=config.transfer_profile,
            online_eviction=_online_eviction,
            shadow_outputs=not _capture_only,
        )

        self._dispatch_context = None
        self._graph_lanes = None
        self._session_token = None
        self._cleanup_failed = False
        self.last_trim_seconds = 0.0
        self.trim_before_replay = config.trim_before_replay
        self._virtual_cache_supported = None
        self._cache_reclaim_threshold_bytes = None
        self._cache_reclaim_lock = threading.Lock()
        self.record_cache_reclaim = config.record_cache_reclaim
        # check_seconds includes reclaim_seconds; never add the two totals.
        # These counters are independent of last_trim_seconds at step entry.
        self.cache_reclaim_stats = {"checks": 0, "calls": 0, "check_seconds": 0.0, "reclaim_seconds": 0.0}

    def _reclaim_before_allocation(self, func):
        """Unmap inactive NPU cache before allocator pressure forces retries."""
        if func not in _ALLOCATION_OPS and str(func) != "fsdp.all_gather_copy_in.default":
            return
        backend = getattr(torch, "npu", None)
        if backend is None or not backend.is_initialized() or self._virtual_cache_supported is False:
            return
        recording = self.record_cache_reclaim
        started = time.perf_counter() if recording else None
        try:
            with self._cache_reclaim_lock:
                if self._cache_reclaim_threshold_bytes is None:
                    total_bytes = backend.get_device_properties(backend.current_device()).total_memory
                    self._cache_reclaim_threshold_bytes = (
                        total_bytes * _CACHE_RECLAIM_RESERVED_NUMERATOR
                        // _CACHE_RECLAIM_RESERVED_DENOMINATOR
                    )
                stats = backend.memory_stats_as_nested_dict()
                reserved = stats["reserved_bytes"]["all"]["current"]
                allocated = stats["allocated_bytes"]["all"]["current"]
                if (reserved < self._cache_reclaim_threshold_bytes
                        or reserved - allocated < _CACHE_RECLAIM_MIN_INACTIVE_BYTES):
                    return
                reclaim_started = time.perf_counter() if recording else None
                try:
                    self._virtual_cache_supported = _empty_accelerator_cache(retain_physical=True)
                finally:
                    if recording:
                        self.cache_reclaim_stats['calls'] += 1
                        self.cache_reclaim_stats['reclaim_seconds'] += time.perf_counter() - reclaim_started
        finally:
            if recording:
                self.cache_reclaim_stats['checks'] += 1
                self.cache_reclaim_stats['check_seconds'] += time.perf_counter() - started

    # ------------------------------------------------------------------
    # Active session lookup (used by skip_offload decorator)
    # ------------------------------------------------------------------

    @staticmethod
    def get_active() -> OffloadSession | None:
        """Return the currently active OffloadSession, or ``None``."""
        return _active_session.get()

    @property
    def trace_artifact(self) -> TraceArtifact:
        """Return the trace captured during the first pass.

        The artifact is available after warmup exits, before the next replay
        pass starts.  It is also available on a :class:`TraceSession`, whose
        only purpose is to capture this data for an external planner.
        """
        if self._trace_artifact is None:
            raise RuntimeError("trace artifact is not available before warmup completes")
        return self._trace_artifact

    def _make_replay_executor(
        self,
        artifact: TraceArtifact,
        schedule: ResidencySchedule,
        *,
        graph_replay: bool | None = None,
    ) -> BaseExecutor:
        """Construct the replay executor for a validated trace artifact."""
        if graph_replay is None:
            graph_replay = artifact.graph_replay
        if not artifact.capture_shadow_outputs:
            if torch.accelerator.is_available():
                planned_sizes = [
                    artifact.trace.storage_sizes[action.storage_id]
                    for phase in (schedule.pre, schedule.post)
                    for actions in phase.values()
                    for action in actions
                    if action.kind.name == "COPY_D2H"
                    and action.storage_id in artifact.trace.storage_sizes
                ]
                min_bytes = max(1 << 20, min(planned_sizes, default=1 << 20))
                if os.environ.get("HYPER_OFFLOAD_DEBUG_TRACE"):
                    logger.warning(
                        "SavedTensorReplay policy sizes: count=%d min=%d max=%d",
                        len(planned_sizes), min(planned_sizes, default=0), max(planned_sizes, default=0),
                    )
                transfer_profile = self._config.transfer_profile
                if transfer_profile is None:
                    # Warmup already measured the copy rates used by the agent
                    # trace. Reuse them instead of probing the accelerator again
                    # on the first saved-tensor replay step.
                    probe_bytes = 32 * 1024**2
                    d2h_ms = probe_bytes * 1000 / (
                        2**30 * max(artifact.trace.d2h_bandwidth_gbps, 1e-6)
                    )
                    h2d_ms = probe_bytes * 1000 / (
                        2**30 * max(artifact.trace.h2d_bandwidth_gbps, 1e-6)
                    )
                    transfer_profile = TransferProfile(((probe_bytes, d2h_ms, h2d_ms),))
                saved_config = replace(
                    self._config,
                    planner=None,
                    codec=None,
                    transfer_profile=transfer_profile,
                )
                return SavedTensorReplayExecutor(
                    self.residency_manager,
                    saved_config,
                    min_bytes=min_bytes,
                )
            return AdaptiveReplayExecutor(
                self.residency_manager,
                schedule,
                artifact.trace,
                memory_limit_bytes=self._memory_limit_bytes,
                guide=artifact.guide,
            )
        if graph_replay:
            return GraphReplayExecutor(
                self.residency_manager,
                schedule,
                list(artifact.guide),
                memory_limit_bytes=self._memory_limit_bytes,
                fast_replay=self._fast_replay,
            )
        return ReplayExecutor(
            self.residency_manager,
            schedule,
            list(artifact.guide),
            fast_replay=self._fast_replay,
        )

    def install_schedule(self, schedule: ResidencySchedule) -> OffloadSession:
        """Install an agent-produced schedule for the captured trace.

        This method is valid only while the session is inactive.  It can be
        used after a regular warmup pass or after :class:`TraceSession`; the
        latter keeps the trace pass and residency policy completely separate.
        """
        if self._dispatch_context is not None:
            raise RuntimeError("cannot install a schedule while the session is active")
        if self._closed:
            raise RuntimeError("OffloadSession is closed")
        artifact = self.trace_artifact
        validate_schedule(artifact, schedule)
        self.executor.reset()
        self.executor = self._make_replay_executor(artifact, schedule)
        self.mode = "replay"
        self._capture_only = False
        return self

    @classmethod
    def from_trace(
        cls,
        artifact: TraceArtifact,
        schedule: ResidencySchedule,
        config: OffloadConfig | None = None,
        *,
        graph_replay: bool | None = None,
    ) -> OffloadSession:
        """Create a replay-only session from a captured trace artifact.

        A fresh residency manager is used so an agent can optimize a trace in
        another process or after the capture session has been closed.  Logical
        storage IDs are rebound to tensors as the replay pass executes.
        """
        if not isinstance(artifact, TraceArtifact):
            raise TypeError("artifact must be a TraceArtifact")
        validate_schedule(artifact, schedule)
        if config is None:
            memory_limit = artifact.trace.memory_limit_bytes
            memory_limit_mb = 1024 if memory_limit is None else (
                memory_limit + 1024**2 - 1
            ) // 1024**2
            config = OffloadConfig(max_resident_activation_mb=memory_limit_mb)
        session = cls(config)
        session._trace_artifact = artifact
        session.executor.reset()
        session.executor = session._make_replay_executor(
            artifact, schedule, graph_replay=graph_replay
        )
        session.mode = "replay"
        return session

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self):
        """Enter the runtime context."""
        from hyper_offload.api.allocation import _active_allocation
        from hyper_offload.api.saved import _active_saved

        if self._closed:
            raise RuntimeError("OffloadSession is closed")
        if self._capture_only and self.mode == "captured":
            raise RuntimeError("TraceSession can only capture one pass")
        if _active_session.get() is not None or self._dispatch_context is not None or _active_saved.get():
            raise RuntimeError("nested OffloadSession contexts are unsupported")
        if self._cleanup_failed:
            raise RuntimeError("cannot reuse OffloadSession after a cleanup failure")
        self.last_trim_seconds = 0.0
        if self.mode == "replay" and self.trim_before_replay and _active_allocation.get() is None:
            trim_started = time.perf_counter()
            if self._virtual_cache_supported is not False:
                supported = _empty_accelerator_cache(retain_physical=True)
                if supported is not None:
                    self._virtual_cache_supported = supported
            else:
                _empty_accelerator_cache()
            self.last_trim_seconds = time.perf_counter() - trim_started
        self.executor.reset()

        # GraphLanes is an eager-only ordering aid.  It observes autograd
        # entry and assigns stable graph-edge keys before workers interleave;
        # it does not enable FX or ACLGraph capture.
        if (torch.autograd.is_multithreading_enabled()
                and getattr(self.executor, "requires_graph_lanes", True)):
            self._graph_lanes = GraphLanes()
            self.executor.execution_lane = self._graph_lanes.lane
            if isinstance(self.executor, GraphReplayExecutor):
                # Graph replay can span multiple autograd workers.  Opaque
                # descendants are therefore identified from graph nodes rather
                # than relying on the worker-local depth counter.
                self.executor.graph_opaque = self._graph_lanes.opaque
            self._graph_lanes.__enter__()

        dispatch_context = (
            ActivationDispatchMode(self)
            if getattr(self.executor, "requires_dispatch_mode", True)
            else nullcontext()
        )
        saved_entered = False
        session_token = None
        try:
            enter_saved = getattr(self.executor, "enter_saved", None)
            if enter_saved is not None:
                enter_saved()
                saved_entered = True
            # SavedTensorSession deliberately rejects a nested OffloadSession.
            # Enter its autograd hooks before publishing this session as active;
            # the dispatch mode is still entered only after both lifetimes are
            # established.
            session_token = _active_session.set(self)
            self._session_token = session_token
            dispatch_context.__enter__()
        except Exception:
            if saved_entered:
                self.executor.exit_saved(*sys.exc_info())
            self._close_graph_lanes()
            if session_token is not None:
                _active_session.reset(session_token)
            self._session_token = None
            raise
        self._dispatch_context = dispatch_context
        self.executor._session_active = True
        return self

    def _close_graph_lanes(self) -> None:
        """Pop the TorchFunctionMode and remove graph hooks exactly once."""
        graph = self._graph_lanes
        self._graph_lanes = None
        if graph is None:
            return
        try:
            graph.__exit__(None, None, None)
        finally:
            graph.close()

    def _abort(self):
        """Preserve the original failure, attempting every cleanup operation."""
        for cleanup in (self.residency_manager.sync_all_transfers, self.executor.reset):
            try:
                cleanup()
            except Exception:
                self._cleanup_failed = True
                logger.exception("HyperOffload cleanup failed; discard this session")

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit the runtime context."""
        if self._dispatch_context is None:
            raise RuntimeError("OffloadSession is not active")
        self.executor._session_active = False
        try:
            self._dispatch_context.__exit__(exc_type, exc_val, exc_tb)
            exit_saved = getattr(self.executor, "exit_saved", None)
            if exit_saved is not None:
                exit_saved(exc_type, exc_val, exc_tb)
        except Exception:
            self._abort()
            raise
        finally:
            self._dispatch_context = None
            if self._session_token is not None:
                _active_session.reset(self._session_token)
                self._session_token = None

        if exc_type is not None:
            self._abort()
            self._close_graph_lanes()
            return False

        try:
            self.residency_manager.wait_for_transfers()
            if self.mode == "warmup":
                trace, guide = self.executor.finish()
                lane_aware = self._graph_lanes is not None and any(
                    item.execution_lane not in (None, ("forward",)) for item in guide
                ) and self._graph_lanes.multi_worker
                artifact = TraceArtifact(
                    trace,
                    tuple(guide),
                    graph_replay=lane_aware,
                    capture_shadow_outputs=self.executor.shadow_outputs,
                )
                self._trace_artifact = artifact
                if os.environ.get("HYPER_OFFLOAD_DEBUG_TRACE"):
                    logger.warning(
                        "HyperOffload warmup trace: %s",
                        [item.name for item in guide[:16]],
                    )
                if self._capture_only:
                    self.mode = "captured"
                else:
                    schedule = validate_schedule(artifact, self.planner.build(trace))
                    self.executor = self._make_replay_executor(
                        artifact, schedule, graph_replay=artifact.graph_replay
                    )
                    self.mode = "replay"
            else:
                self.executor.finish()
            self._close_graph_lanes()
        except Exception:
            self._abort()
            self._close_graph_lanes()
            raise

        return False

    def close(self) -> None:
        """Release resources after training has finished, with no active context."""
        if self._dispatch_context is not None:
            raise RuntimeError("cannot close an active OffloadSession")
        if self._closed:
            return
        try:
            self.executor.reset()
            close_saved = getattr(self.executor, "close_saved", None)
            if close_saved is not None:
                close_saved()
            if self.residency_manager._copy_stream is not None:
                self.residency_manager.sync_all_transfers()
            self.residency_manager._host_pool.clear()
            self.residency_manager.clear_device_pool()
        except Exception:
            self._cleanup_failed = True
            raise
        self._closed = True


class TraceSession(OffloadSession):
    """Capture an eager execution trace without selecting an offload plan.

    Trace capture records execution facts and does not perform online D2H,
    H2D, or device-release actions.  The configured activation budget is kept
    in the artifact as planner input; it is not an eviction policy.
    """

    def __init__(self, config: OffloadConfig):
        super().__init__(config, _capture_only=True, _online_eviction=False)
        # A decoupled trace records facts for an external policy; it is not a
        # replay cursor.  Do not require graph-lane registration for this pass:
        # native autograd may materialize checkpoint/recompute nodes only after
        # the trace boundary, while SavedTensor replay follows those real
        # pack/unpack events directly.
        self.executor.requires_graph_lanes = False
