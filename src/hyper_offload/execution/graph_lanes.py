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
"""Stable autograd-node lanes for eager multithreaded execution."""

from __future__ import annotations

from hashlib import blake2b
from threading import RLock, get_ident, local
from typing import Any

import torch
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import _disable_current_modes
from torch.utils._pytree import tree_iter

from hyper_offload.execution.tensor import ShadowTensor


class GraphLanes(TorchFunctionMode):
    """Assign a deterministic lane to each autograd node.

    Native autograd workers are free to interleave branches differently on
    each step.  Lane keys are derived from graph edges, so replay does not
    depend on worker IDs or the observed scheduling order.
    """

    def __init__(self) -> None:
        super().__init__()
        self._lock = RLock()
        self._local = local()
        self._nodes: dict[Any, tuple] = {}
        self._hooks = []
        self._backwards = 0
        self._dynamic: dict[Any, int] = {}
        self._started: set[Any] = set()
        self._opaque_nodes: set[Any] = set()
        self._opaque_roots = []
        self._workers: set[int] = set()

    @property
    def multi_worker(self) -> bool:
        """Whether this eager pass actually used more than one worker."""
        return len(self._workers) > 1

    @staticmethod
    def _current_node():
        return torch._C._current_autograd_node()  # pylint: disable=protected-access

    def lane(self) -> tuple:
        self._workers.add(get_ident())
        node = self._current_node()
        if node is None:
            return ("forward",)
        with self._lock:
            entry = self._nodes.get(node)
            if entry is None:
                parents = getattr(self._local, "nodes", ())
                if not parents:
                    raise RuntimeError(
                        f"autograd graph entry was not observed before execution: {node.name()}"
                    )
                else:
                    parent = self._nodes[parents[-1]]
                    ordinal = self._dynamic.get(parent, 0)
                    self._dynamic[parent] = ordinal + 1
                    self._register(node, parent + ("recomputed", ordinal))
                    entry = self._nodes[node]
            return entry

    def opaque(self) -> bool:
        node = self._current_node()
        return node is not None and node in self._opaque_nodes

    @staticmethod
    def _edge(lane: tuple, edge: int) -> tuple:
        return ("node", blake2b(repr((lane, edge)).encode(), digest_size=16).digest())

    def _enter_node(self, node: Any) -> None:
        stack = getattr(self._local, "nodes", None)
        if stack is None:
            stack = self._local.nodes = []
        stack.append(node)
        with self._lock:
            self._started.add(node)
            lane = self._nodes[node]
            for edge, (child, _) in enumerate(node.next_functions):
                if child is not None and child not in self._started:
                    self._register(child, self._edge(lane, edge))

    def _exit_node(self, node: Any) -> None:
        stack = getattr(self._local, "nodes", ())
        if stack and stack[-1] is node:
            stack.pop()

    def _register(self, node: Any, lane: tuple) -> None:
        stack = [(node, lane)]
        while stack:
            current, key = stack.pop()
            if current in self._nodes:
                continue
            self._nodes[current] = key
            if getattr(current, "opaque_region_end", False):
                self._opaque_roots.append(current)
            self._hooks.append(current.register_prehook(
                lambda _gradients, current=current: self._enter_node(current)
            ))
            self._hooks.append(current.register_hook(
                lambda _inputs, _outputs, current=current: self._exit_node(current)
            ))
            for index in reversed(range(len(current.next_functions))):
                child, _ = current.next_functions[index]
                if child is not None:
                    stack.append((child, self._edge(key, index)))

    def _bind_opaque_regions(self) -> None:
        for root in self._opaque_roots:
            stack = [node for node, _ in root.next_functions if node is not None]
            while stack:
                node = stack.pop()
                if getattr(node, "opaque_region_start", False) or node in self._opaque_nodes:
                    continue
                self._opaque_nodes.add(node)
                stack.extend(child for child, _ in node.next_functions if child is not None)

    @_disable_current_modes()
    def prepare_backward(self, tensors: Any) -> None:
        """Register graph edges before autograd workers start."""
        with self._lock:
            current = self._current_node()
            if current is None:
                prefix = ("backward", self._backwards)
                self._backwards += 1
            else:
                parent = self._nodes.get(current, ("nested", id(current)))
                ordinal = self._dynamic.get(parent, 0)
                self._dynamic[parent] = ordinal + 1
                prefix = parent + ("nested", ordinal)
            for index, value in enumerate(tree_iter(tensors)):
                node = value.grad_fn if isinstance(value, torch.Tensor) else getattr(value, "node", None)
                if node is not None:
                    root_key = ("backward-storage", value.storage_id) if isinstance(value, ShadowTensor) else prefix
                    self._register(node, root_key + (index,))
            self._bind_opaque_regions()

    def __torch_function__(self, func, types, args=(), kwargs=None):
        del types
        if func in (torch.Tensor.backward, torch.autograd.backward, torch.autograd.grad):
            options = kwargs or {}
            tensors = args[0] if args else options.get("tensors", options.get("outputs"))
            self.prepare_backward(tensors)
        return func(*args, **(kwargs or {}))

    def close(self) -> None:
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
        self._nodes.clear()
        self._started.clear()
        self._dynamic.clear()
        self._opaque_nodes.clear()
        self._opaque_roots.clear()
        self._workers.clear()
