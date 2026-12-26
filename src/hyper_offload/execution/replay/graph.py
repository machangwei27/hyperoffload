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
"""Lane-aware eager replay for multithreaded autograd."""

from __future__ import annotations

from collections import defaultdict

from torch.utils._python_dispatch import _disable_current_modes
from torch.utils._pytree import tree_flatten

from hyper_offload.execution.base import BaseExecutor
from hyper_offload.execution.replay.executor import ReplayExecutor
from hyper_offload.execution.validation import op_identity
from hyper_offload.ir.schedule import ResidencyActionType as Action


class GraphReplayExecutor(ReplayExecutor):
    """Replay each graph lane independently of worker interleaving."""

    def __init__(self, residency_manager, schedule, guide, *, memory_limit_bytes: int,
                 after_offload=None, fast_replay: bool = False) -> None:
        super().__init__(residency_manager, schedule, guide, after_offload=after_offload,
                         fast_replay=fast_replay, graph_replay=True)
        self._memory_limit_bytes = memory_limit_bytes
        self._by_lane = defaultdict(list)
        self._by_inputs = defaultdict(list)
        self._by_name = defaultdict(list)
        self._positions = {}
        self._claimed: set[int] = set()
        self._completed: set[int] = set()
        self._pending_actions = []
        self._accesses = defaultdict(list)
        for index, item in enumerate(guide):
            self._by_lane[item.execution_lane].append(index)
            self._by_inputs[(item.name, tuple(sorted((item.input_bindings or {}).items())))].append(index)
            self._by_name[item.name].append(index)
            touched = set((item.input_bindings or {}).values()) | set((item.output_bindings or {}).values())
            for sid in touched:
                self._accesses[sid].append(index)

    def _match(self, func, args, kwargs) -> int:
        lane = self.execution_lane()
        name = op_identity(func)
        # Reuse ReplayExecutor's native-identity fallback.  Some eager
        # boundaries intentionally return an unwrapped alias; matching only
        # ShadowTensor leaves would reject a valid trace before validation can
        # explain a genuinely changed input.
        bindings = self._input_bindings(args, kwargs)
        candidates = self._by_lane.get(lane, ())
        position = self._positions.get(lane, 0)
        while position < len(candidates) and candidates[position] in self._claimed:
            position += 1
        self._positions[lane] = position
        if position < len(candidates):
            candidate = candidates[position]
            item = self._guide[candidate]
            if item.name == name and item.input_bindings == bindings:
                return candidate
        matches = [index for index in self._by_inputs.get((name, tuple(sorted(bindings.items()))), ())
                   if index not in self._claimed]
        if len(matches) == 1:
            return matches[0]
        # Some autograd nodes (notably detach/accumulate-grad fixups) can be
        # created lazily after the lane prehook.  If storage dependencies make
        # the operation globally unique, accept it and let the normal
        # signature validation report any real input change.
        matches = [index for index in self._by_name.get(name, ()) if index not in self._claimed]
        if len(matches) == 1:
            return matches[0]
        expected = self._guide[candidates[position]].name if position < len(candidates) else "<lane complete>"
        raise RuntimeError(
            "replay graph operator differs: "
            f"lane={lane}, expected={expected}, actual={name}, input_bindings={bindings}"
        )

    def dispatch(self, func, args, kwargs):
        # BaseExecutor owns the lock/lease lifecycle.  ReplayExecutor's fast
        # linear shortcut must not advance a shared cursor here.
        return BaseExecutor.dispatch(self, func, args, kwargs or {})

    @_disable_current_modes()
    def on_op_begin(self, func, args, kwargs) -> None:
        index = self._match(func, args, kwargs)
        self._claimed.add(index)
        self.op_idx = index
        self._last_func = func
        self._last_args = args
        self._last_kwargs = kwargs
        self._last_flat_inputs = tree_flatten((args, kwargs))
        self._validate_input_ownership(args, kwargs)
        guide = self._guide[index]
        if guide.input_signature is not None and self._input_bindings(args, kwargs) != guide.input_bindings:
            raise RuntimeError(
                f"replay graph input bindings differ at op={index}: "
                f"expected={guide.input_bindings}, actual={self._input_bindings(args, kwargs)}"
            )
        for action in self._schedule.pre_actions(index):
            if action.kind == Action.COPY_H2D:
                self.residency_manager.copy_h2d(action.storage_id)
            elif action.kind == Action.RELEASE_HOST:
                self.residency_manager.release_host(action.storage_id)
            else:
                raise RuntimeError(f"unsupported pre action {action} at op={index}")

    def on_op_end(self, result):
        index = self.op_idx
        original = self._schedule.post.get(index, [])
        safe, deferred = [], []
        for action in original:
            accesses = self._accesses.get(action.storage_id, ())
            prior_done = all(access == index or access in self._completed
                             for access in accesses if access <= index)
            if action.kind == Action.RELEASE_DEVICE and self._input_leases.get(action.storage_id, 0):
                prior_done = False
            if prior_done:
                safe.append(action)
            else:
                deferred.append(action)
        if deferred:
            self._pending_actions.extend(deferred)
        if safe:
            self._schedule.post[index] = safe
        else:
            self._schedule.post.pop(index, None)
        try:
            result = super().on_op_end(result)
        finally:
            if original:
                self._schedule.post[index] = original
            else:
                self._schedule.post.pop(index, None)
        self._completed.add(self.op_idx)
        self._flush_pending()
        return result

    def _action_ready(self, action) -> bool:
        accesses = self._accesses.get(action.storage_id, ())
        if not all(access in self._completed for access in accesses if access <= action.op_id):
            return False
        return not (action.kind == Action.RELEASE_DEVICE
                    and self._input_leases.get(action.storage_id, 0))

    def _run_action(self, action) -> None:
        if action.kind == Action.COPY_D2H:
            self.residency_manager.copy_d2h(action.storage_id)
        elif action.kind == Action.RELEASE_DEVICE:
            self.residency_manager.release_device(action.storage_id)
        elif action.kind == Action.RELEASE_HOST:
            self.residency_manager.release_host(action.storage_id)

    def _flush_pending(self) -> None:
        remaining = []
        for action in self._pending_actions:
            if self._action_ready(action):
                self._run_action(action)
            else:
                remaining.append(action)
        self._pending_actions = remaining

    def after_dispatch(self) -> None:
        self._flush_pending()
        self._enforce_budget()
        super().after_dispatch()

    def _enforce_budget(self) -> None:
        """Keep interleaving-induced peaks bounded without evicting leased inputs."""
        resident = getattr(self.residency_manager, "resident_bytes", 0)
        while resident > self._memory_limit_bytes:
            victim = None
            for sid in self._alive_shadows:
                if self._input_leases.get(sid, 0):
                    continue
                if getattr(self.residency_manager, "device_resident_size", lambda _sid: None)(sid) is not None:
                    victim = sid
                    break
            if victim is None:
                break
            self.residency_manager.copy_d2h(victim)
            self.residency_manager.release_device(victim)
            resident = getattr(self.residency_manager, "resident_bytes", 0)

    def finish(self) -> None:
        self._flush_pending()
        if self._completed != set(range(len(self._guide))):
            missing = sorted(set(range(len(self._guide))) - self._completed)
            raise RuntimeError(f"replay graph step differs; incomplete operations: {missing[:8]}")

    def reset(self) -> None:
        super().reset()
        self._claimed.clear()
        self._completed.clear()
        self._pending_actions.clear()
        self._positions.clear()
