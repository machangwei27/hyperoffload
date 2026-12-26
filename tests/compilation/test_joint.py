# Copyright 2026 Huawei Technologies Co., Ltd
# SPDX-License-Identifier: Apache-2.0
"""Joint FX graph attachment without requiring a training framework."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from hyper_offload import OffloadConfig
from hyper_offload.integrations.hyperparallel import attach
from torch.fx.experimental.proxy_tensor import make_fx


class Compiler:
    def __init__(self, **options):
        self.pass_config = SimpleNamespace(**options)
        self.hooks = []
        self.is_compiled = False

    def add_post_compile_hook(self, hook):
        self.hooks.append(hook)

    def compile(self, module):
        self.joint_graph = SimpleNamespace(graph_module=module)
        self.is_compiled = True
        for hook in self.hooks:
            hook()


def make_joint():
    def joint(x):
        saved = x.sin()
        result = saved.cos()
        loss = result.square().mean()
        grad = torch.ones_like(loss) * result * saved
        return [loss, grad, result.view(-1)]

    module = make_fx(joint)(torch.randn(8, 8))
    for node in module.graph.nodes:
        if node.target == torch.ops.aten.ones_like.default:
            node.meta["autograd_backward"] = True
    return module


def test_joint_late_attach_protects_output_alias_and_restores_on_failure():
    module = make_joint()
    original = module.graph
    compiler = Compiler()
    compiler.compile(module)
    x = torch.randn(8, 8)
    expected = module(x)
    with (
        pytest.raises(RuntimeError, match="training failed"),
        attach(compiler, OffloadConfig(max_resident_activation_mb=0)) as plugin,
    ):
        assert plugin.plan.selected == ("sin",)
        assert module.graph is not original
        torch.testing.assert_close(module(x), expected)
        with pytest.raises(ValueError, match="already attached"):
            attach(compiler, OffloadConfig())
        raise RuntimeError("training failed")
    assert module.graph is original
    torch.testing.assert_close(module(x), expected)


def test_detach_before_lazy_compile_does_not_modify_future_graph():
    module = make_joint()
    original = module.graph
    compiler = Compiler()
    trainer = SimpleNamespace(graph_compiler=compiler, auto_offload_context=nullcontext())
    plugin = attach(trainer, OffloadConfig(max_resident_activation_mb=0))
    plugin.close()
    plugin.close()
    compiler.compile(module)
    assert plugin.plan is None and module.graph is original
    with attach(trainer, OffloadConfig()) as fresh:
        assert not fresh.plan.selected
        assert module.graph is original


def test_untagged_graph_fails_without_leaking_attachment():
    module = make_joint()
    original = module.graph
    compiler = Compiler()
    compiler.compile(module)
    for node in module.graph.nodes:
        node.meta.pop("autograd_backward", None)
    with pytest.raises(ValueError, match="autograd_backward"):
        attach(compiler, OffloadConfig())
    assert module.graph is original
    assert not hasattr(compiler, "_hyper_offload_plugin")


@pytest.mark.parametrize("options", [
    {"pp_enabled": True}, {"inductor_mode": "regional"}, {"aclgraph_mode": "full"},
    {"ac_swap_regions": ["attention"]}, {"ac_selective_swap_regions": ["attention"]},
])
def test_rejects_incompatible_joint_passes(options):
    compiler = Compiler(**options)
    with pytest.raises(ValueError):
        attach(compiler, OffloadConfig())
    assert not compiler.hooks
