# Copyright 2026 Huawei Technologies Co., Ltd
# SPDX-License-Identifier: Apache-2.0
"""Adapt a tagged forward/backward joint graph to the shared FX offload pass."""

from __future__ import annotations

import operator
from collections import defaultdict

import torch
from torch import fx

from .fx_pass import AutoOffloadPass, GraphOffloadPlan
from .liveness import node_storages


def _protected_storages(nodes: list[fx.Node]) -> set[int]:
    """Follow aliasing schemas even when make_fx gives views distinct fake storage."""
    protected = set()
    aliases = defaultdict(set)
    storage = {node: set(node_storages(node)) for node in nodes}
    for node in nodes:
        schema = getattr(node.target, "_schema", None)
        if node.op == "output" or getattr(schema, "is_mutable", False):
            for source in node.all_input_nodes:
                protected.update(storage[source])
        if node.op in ("placeholder", "get_attr") or getattr(node.target, "namespace", "") in (
            "_c10d_functional", "_c10d_functional_autograd",
        ):
            protected.update(storage[node])

        if node.target is operator.getitem:
            sources = node.all_input_nodes[:1]
        elif schema and any(ret.alias_info is not None for ret in schema.returns):
            sources = []
            for index, arg in enumerate(schema.arguments):
                if arg.alias_info is not None:
                    value = node.args[index] if index < len(node.args) else node.kwargs.get(arg.name)
                    fx.map_arg(value, sources.append)
        else:
            continue
        for source in sources:
            for key in storage[source]:
                aliases[key].update(storage[node])
            for key in storage[node]:
                aliases[key].update(storage[source])
    pending = list(protected)
    while pending:
        key = pending.pop()
        for alias in aliases.get(key, ()):
            if alias not in protected:
                protected.add(alias)
                pending.append(alias)
    return protected


def _partition(module: fx.GraphModule) -> tuple[fx.GraphModule, fx.GraphModule, int]:
    nodes = list(module.graph.nodes)
    cut = next((i for i, node in enumerate(nodes) if node.meta.get("autograd_backward")), None)
    if cut is None or not cut or nodes[-1].op != "output":
        raise ValueError("joint FX graph requires a tagged autograd_backward region and an output")
    if any(node.op == "placeholder" for node in nodes[cut:]):
        raise ValueError("joint FX graph has an input inside the backward region")

    # Values crossing this boundary are the equivalents of AOT saved tensors.
    # Keep the loss, metrics, parameters, communication buffers and aliases of
    # externally visible or mutated storage on their original device.
    suffix = set(nodes[cut:])
    crossing = [node for node in nodes[:cut] if any(user in suffix for user in node.users)]
    protected = _protected_storages(nodes)
    kept, saved = [], []
    for node in crossing:
        value = node.meta.get("val")
        if (not isinstance(value, torch.Tensor) or hasattr(value, "device_mesh")
                or protected.intersection(node_storages(node))):
            kept.append(node)
        else:
            saved.append(node)

    forward, backward = fx.Graph(), fx.Graph()
    values = {}
    for node in nodes[:cut]:
        values[node] = forward.node_copy(node, values.__getitem__)
    forward.output(tuple(values[node] for node in kept + saved))
    for node in kept + saved:
        placeholder = backward.placeholder(values[node].name)
        placeholder.meta = dict(node.meta)
        values[node] = placeholder
    for node in nodes[cut:]:
        values[node] = backward.node_copy(node, values.__getitem__)
    return fx.GraphModule(module, forward), fx.GraphModule(module, backward), len(kept)


def _join(forward: fx.GraphModule, backward: fx.GraphModule) -> fx.Graph:
    """Inline both partitions so a Python tuple cannot pin forward activations."""
    graph = fx.Graph()
    values = {}
    for node in forward.graph.nodes:
        if node.op == "output":
            boundary = node.args[0]
        else:
            values[node] = graph.node_copy(node, values.__getitem__)
    placeholders = [node for node in backward.graph.nodes if node.op == "placeholder"]
    for placeholder, source in zip(placeholders, boundary, strict=True):
        values[placeholder] = values[source]
    for node in backward.graph.nodes:
        if node.op != "placeholder":
            values[node] = graph.node_copy(node, values.__getitem__)
    graph.lint()
    return graph


def plan_joint_graph(module: fx.GraphModule, offload: AutoOffloadPass) -> tuple[fx.Graph, GraphOffloadPlan]:
    """Build a replacement without editing the live module or executing the model."""
    forward, backward, kept = _partition(module)
    plan = offload.run(forward, backward, kept)
    return (_join(forward, backward) if plan.selected else module.graph), plan
