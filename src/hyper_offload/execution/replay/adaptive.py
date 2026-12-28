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
"""Dynamic eager replay driven by a trace-derived residency policy.

The static replay executor is intentionally strict: it is useful when a
caller has a stable operator stream.  A decoupled trace cannot make that
assumption.  This executor therefore consumes only the policy part of a trace
(relocatable storage IDs and their eviction priority) and discovers the
current iteration's activation lifetimes again under eager dispatch.

The trace contributes a residency policy, not a fixed operator sequence.
Current eager activations are discovered from storage lifetimes. A storage
that cannot be proven to be the same captured activation remains native, so a
dynamic branch never receives an unsafe alias or a model-specific
``skip_offload`` patch. Managed tensors are shadowed and evicted
opportunistically when the current resident budget requires it; demand restore
handles any extra use not present in the capture.
"""

from __future__ import annotations

from collections import defaultdict
import logging
import os
from typing import Any

import torch
from torch.utils._pytree import tree_flatten, tree_unflatten

from hyper_offload.execution.base import BaseExecutor
from hyper_offload.execution.tensor import ShadowTensor
from hyper_offload.execution.validation import op_identity
from hyper_offload.execution.warmup.executor import iter_tensors
from hyper_offload.execution.warmup.tracker import ActivationTracker
from hyper_offload.ir.schedule import ResidencyActionType, ResidencySchedule

logger = logging.getLogger(__name__)


class AdaptiveReplayExecutor(BaseExecutor):
    """Replay a residency policy without replaying a captured op sequence."""

    dynamic_order = True
    requires_graph_lanes = False

    def __init__(self, residency_manager, schedule: ResidencySchedule, trace,
                 *, memory_limit_bytes: int, guide=()) -> None:
        super().__init__(residency_manager)
        self._schedule = schedule
        self._memory_limit_bytes = memory_limit_bytes
        self._tracker = ActivationTracker()
        self._managed_sids = {
            action.storage_id
            for phase in (schedule.pre, schedule.post)
            for actions in phase.values()
            for action in actions
            if action.kind in (ResidencyActionType.COPY_D2H, ResidencyActionType.COPY_H2D)
        }
        self._priority = defaultdict(lambda: len(self._managed_sids) + 1)
        for op_id, actions in schedule.post.items():
            for action in actions:
                if action.kind == ResidencyActionType.COPY_D2H:
                    self._priority[action.storage_id] = min(
                        self._priority[action.storage_id], op_id
                    )
        # Storage IDs are exact logical identities from the capture. A new
        # storage is deliberately left native unless eager identity proves it
        # is one of those IDs; guessing by size can silently offload a
        # different dynamic activation.
        self._planned_sizes = dict(getattr(trace, "storage_sizes", {}))
        self._guide = tuple(guide)
        self._policy_keys: dict[tuple, list[int]] = defaultdict(list)
        self._policy_producers: dict[int, int] = {}
        self._build_policy_keys(trace)
        self._runtime_for_policy: dict[int, int] = {}
        self._policy_for_runtime: dict[int, int] = {}
        self._runtime_managed_sids: set[int] = set()
        self._runtime_priority: dict[int, int] = {}
        self._produced_at: dict[int, int] = {}
        self._pending_prefetch: set[int] = set()
        self._pending_release_host: set[int] = set()
        self._scheduled_h2d = 0
        self._scheduled_d2h = 0
        self._pre_unmapped = 0
        self._pre_nohost = 0
        self._released_device = 0

    def _build_policy_keys(self, trace) -> None:
        """Index managed slots by producer metadata, independent of storage IDs."""
        for op_index, op in enumerate(getattr(trace, "ops", ())):
            for access in getattr(op, "accesses", ()):
                if getattr(access.kind, "name", None) != "WRITE":
                    continue
                sid = access.storage_id
                if sid not in self._managed_sids or sid in self._policy_producers:
                    continue
                self._policy_producers[sid] = access.op_id
        for sid, producer in self._policy_producers.items():
            if producer >= len(self._guide):
                continue
            item = self._guide[producer]
            metadata = item.output_metadata or ()
            for leaf_index, bound_sid in item.output_bindings.items():
                if bound_sid != sid or leaf_index >= len(metadata):
                    continue
                key = (item.name, leaf_index, metadata[leaf_index])
                self._policy_keys[key].append(sid)

    @staticmethod
    def _tensor_metadata(value: torch.Tensor) -> tuple:
        return tuple(value.shape), tuple(value.stride()), value.storage_offset(), value.dtype, value.device

    def _cleanup_runtime_mappings(self) -> None:
        residency = getattr(self.residency_manager, "_residency", {})
        for policy_sid, runtime_sid in list(self._runtime_for_policy.items()):
            if self._input_leases.get(runtime_sid) or self._alive_shadows.get(runtime_sid):
                continue
            buffer = residency.get(runtime_sid)
            if buffer is not None and (
                buffer.device_buffer is not None or buffer.host_buffer is not None
            ):
                continue
            self._runtime_for_policy.pop(policy_sid, None)
            self._policy_for_runtime.pop(runtime_sid, None)
            self._runtime_managed_sids.discard(runtime_sid)
            self._runtime_priority.pop(runtime_sid, None)

    def _bind_runtime_policy(self, value: torch.Tensor, leaf_index: int) -> int | None:
        """Bind a current output storage to a unique trace policy slot."""
        runtime_sid = self._runtime_sid(value)
        if runtime_sid is None:
            return None
        existing = self._policy_for_runtime.get(runtime_sid)
        if existing is not None:
            return runtime_sid
        if runtime_sid in self._managed_sids:
            expected = self._planned_sizes.get(runtime_sid)
            if expected is None or self._nbytes(value) == expected:
                policy_sid = runtime_sid
            else:
                policy_sid = None
        else:
            policy_sid = None
        if policy_sid is None:
            key = (
                op_identity(self._last_func),
                leaf_index,
                self._tensor_metadata(value),
            )
            candidates = [
                sid for sid in self._policy_keys.get(key, ())
                if sid not in self._runtime_for_policy
            ]
            if not candidates:
                return None
            if len(candidates) > 1:
                current_op = self.op_idx
                distances = sorted(
                    (abs(self._policy_producers.get(sid, current_op) - current_op), sid)
                    for sid in candidates
                )
                if len(distances) > 1 and distances[0][0] == distances[1][0]:
                    return None
                policy_sid = distances[0][1]
        self._runtime_for_policy[policy_sid] = runtime_sid
        self._policy_for_runtime[runtime_sid] = policy_sid
        self._runtime_managed_sids.add(runtime_sid)
        self._runtime_priority[runtime_sid] = self._priority[policy_sid]
        return runtime_sid

    def _runtime_sid(self, value: torch.Tensor) -> int | None:
        if isinstance(value, ShadowTensor):
            return value.storage_id
        return self._tracker.get_activation_sid(value)

    @staticmethod
    def _nbytes(value: torch.Tensor) -> int | None:
        try:
            return value.untyped_storage().nbytes()
        except (AttributeError, RuntimeError):
            return None

    def _policy_sid(self, value: torch.Tensor) -> int | None:
        """Return a current storage ID eligible for the trace policy.

        Dynamic allocations with no proven identity remain native. This is
        the correctness boundary that keeps an eager branch independent of
        the captured operator order.
        """
        sid = self._runtime_sid(value)
        if sid is None:
            return None
        if sid in self._runtime_managed_sids:
            return sid
        if isinstance(value, ShadowTensor) or sid not in self._managed_sids:
            return None
        expected = self._planned_sizes.get(sid)
        if expected is None or self._nbytes(value) == expected:
            self._runtime_for_policy[sid] = sid
            self._policy_for_runtime[sid] = sid
            self._runtime_managed_sids.add(sid)
            self._runtime_priority[sid] = self._priority[sid]
            return sid
        return None

    def _materialize_inputs(self, args, kwargs):
        """Shadow managed native aliases before an op can fault on them."""
        leaves, spec = tree_flatten((args, kwargs or {}))
        changed = False
        for index, value in enumerate(leaves):
            if not isinstance(value, torch.Tensor) or isinstance(value, ShadowTensor):
                continue
            sid = self._policy_sid(value)
            if sid is None:
                continue
            leaves[index] = self.make_shadow(sid, value)
            changed = True
        if not changed:
            return args, kwargs or {}
        return tree_unflatten(leaves, spec)

    def dispatch(self, func, args, kwargs):
        if self.in_opaque_region:
            return func(*args, **(kwargs or {}))
        args, kwargs = self._materialize_inputs(args, kwargs)
        return super().dispatch(func, args, kwargs)

    def on_op_begin(self, func, args, kwargs) -> None:
        super().on_op_begin(func, args, kwargs)
        self._drain_pending_prefetch()
        self._apply_pre_actions()
        # Explicit H2D prefetch is opportunistic.  ShadowTensor.resolve() is
        # still the correctness path when an activation was evicted earlier
        # than the capture predicted.
        for value in iter_tensors((args, kwargs)):
            sid = self._policy_sid(value)
            if sid is None:
                continue
            buffer = self.residency_manager._residency.get(sid)
            if buffer is not None and buffer.host_buffer is not None and buffer.device_buffer is None:
                self.residency_manager.copy_h2d(sid)

    def _apply_pre_actions(self) -> None:
        """Submit current-index prefetches without requiring guide replay."""
        for action in self._schedule.pre_actions(self.op_idx):
            runtime_sid = self._runtime_for_policy.get(action.storage_id)
            if runtime_sid is None:
                if action.kind == ResidencyActionType.COPY_H2D:
                    self._pre_unmapped += 1
                continue
            buffer = self.residency_manager._residency.get(runtime_sid)
            if buffer is None:
                continue
            if action.kind == ResidencyActionType.COPY_H2D:
                if buffer.host_buffer is not None and buffer.device_buffer is None:
                    self.residency_manager.copy_h2d(runtime_sid)
                    self._scheduled_h2d += 1
                elif action.kind == ResidencyActionType.COPY_H2D:
                    self._pre_nohost += 1
                    if buffer.device_buffer is None:
                        self._pending_prefetch.add(action.storage_id)
            elif action.kind == ResidencyActionType.RELEASE_HOST:
                self._pending_release_host.add(action.storage_id)
                if buffer.host_buffer is not None and buffer.device_buffer is not None:
                    self.residency_manager.release_host(runtime_sid)

    def _drain_pending_prefetch(self) -> None:
        """Retry prefetches when their D2H snapshot becomes available."""
        for policy_sid in list(self._pending_prefetch):
            runtime_sid = self._runtime_for_policy.get(policy_sid)
            if runtime_sid is None:
                continue
            buffer = self.residency_manager._residency.get(runtime_sid)
            if buffer is None:
                self._pending_prefetch.discard(policy_sid)
                continue
            if buffer.device_buffer is not None:
                # The scheduled D2H may be at a later eager boundary. Keep the
                # request until the host snapshot actually exists.
                continue
            if buffer.host_buffer is None:
                continue
            self.residency_manager.copy_h2d(runtime_sid)
            self._scheduled_h2d += 1
            self._pending_prefetch.discard(policy_sid)
            if policy_sid in self._pending_release_host:
                self.residency_manager.release_host(runtime_sid)
                self._pending_release_host.discard(policy_sid)

    def _apply_post_actions(self) -> None:
        """Apply bound post actions at the current eager lifecycle boundary."""
        for action in self._schedule.post_actions(self.op_idx):
            runtime_sid = self._runtime_for_policy.get(action.storage_id)
            if runtime_sid is None:
                continue
            buffer = self.residency_manager._residency.get(runtime_sid)
            if buffer is None:
                continue
            if action.kind == ResidencyActionType.COPY_D2H:
                if buffer.device_buffer is not None and buffer.host_buffer is None:
                    self.residency_manager.copy_d2h(runtime_sid)
                    self._scheduled_d2h += 1
            elif action.kind == ResidencyActionType.RELEASE_DEVICE:
                if buffer.device_buffer is not None and not self._input_leases.get(runtime_sid):
                    self.residency_manager.release_device(runtime_sid)
                    self._released_device += 1
            elif action.kind == ResidencyActionType.RELEASE_HOST:
                if buffer.host_buffer is not None:
                    self.residency_manager.release_host(runtime_sid)

    def on_op_end(self, result) -> Any:
        args, kwargs = self._last_args, self._last_kwargs
        input_tensors = iter_tensors((args, kwargs))
        output_tensors = iter_tensors(result)
        self._tracker.register_op_activations(input_tensors, output_tensors)
        self._cleanup_runtime_mappings()

        output_bindings: dict[int, int] = {}
        for index, value in enumerate(tree_flatten(result)[0]):
            if not isinstance(value, torch.Tensor):
                continue
            sid = self._bind_runtime_policy(value, index)
            if sid is not None:
                output_bindings[index] = sid
                self._produced_at.setdefault(sid, self.op_idx)

        result = self.apply_shadows(result, output_bindings)
        self._apply_post_actions()
        self._enforce_budget()
        return result

    def _enforce_budget(self) -> None:
        protected = set(self._input_leases)
        protected.update(
            runtime_sid
            for policy_sid in self._pending_prefetch
            if (runtime_sid := self._runtime_for_policy.get(policy_sid)) is not None
        )
        self.residency_manager.release_unreferenced(protected)
        while self.residency_manager.resident_bytes > self._memory_limit_bytes:
            candidates = []
            for sid in self._runtime_managed_sids:
                if sid in protected or sid not in self._alive_shadows:
                    continue
                if not self._alive_shadows[sid]:
                    continue
                if self.residency_manager.device_resident_size(sid) is None:
                    continue
                candidates.append((self._runtime_priority[sid], self._produced_at.get(sid, -1), -sid, sid))
            if not candidates:
                # The current eager op may need its complete working set.  A
                # later dispatch will retry once leases are released.
                return
            _, _, _, victim = min(candidates)
            self.residency_manager.copy_d2h(victim)
            self.residency_manager.release_device(victim)

    def after_dispatch(self) -> None:
        self._enforce_budget()
        super().after_dispatch()

    def finish(self) -> None:
        self.residency_manager.wait_for_transfers()
        if os.environ.get("HYPER_OFFLOAD_DEBUG_TRACE"):
            logger.warning(
                "AdaptiveReplay transfers: d2h=%d h2d=%d managed=%d pre_unmapped=%d pre_nohost=%d released_device=%d",
                self._scheduled_d2h,
                self._scheduled_h2d,
                len(self._runtime_managed_sids),
                self._pre_unmapped,
                self._pre_nohost,
                self._released_device,
            )

    def reset(self) -> None:
        super().reset()
        self._tracker.clear_activations()
        self._runtime_for_policy.clear()
        self._policy_for_runtime.clear()
        self._runtime_managed_sids.clear()
        self._runtime_priority.clear()
        self._produced_at.clear()
        self._pending_prefetch.clear()
        self._pending_release_host.clear()
        self._scheduled_h2d = 0
        self._scheduled_d2h = 0
        self._pre_unmapped = 0
        self._pre_nohost = 0
        self._released_device = 0
