# Copyright 2026 Huawei Technologies Co., Ltd
# SPDX-License-Identifier: Apache-2.0
"""Exercise the reference trainer's real eager microstep on an accelerator."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from hyper_offload import OffloadConfig, OffloadSession
from hyper_offload.integrations.hyperparallel import attach


def test_text_trainer_microstep():
    pytest.importorskip("hyper_parallel")
    from hyper_parallel.trainer.base import BaseTrainer
    from hyper_parallel.trainer.text_trainer import TextTrainer

    if hasattr(torch, "npu") and torch.npu.is_available():
        device = "npu:0"
        torch.npu.set_device(device)
    elif torch.cuda.is_available():
        device = "cuda:0"
    else:
        pytest.skip("requires a CUDA or Ascend device")

    # Isolate the actual trainer microstep from dataset and distributed setup.
    trainer = TextTrainer.__new__(TextTrainer)
    base = trainer.base = BaseTrainer.__new__(BaseTrainer)
    base.config = SimpleNamespace(
        accelerator=SimpleNamespace(loss_parallel=False, pp_size=1),
        auto_offload=SimpleNamespace(enable=False),
        training=SimpleNamespace(empty_cache_before_backward=False),
    )
    base._build_training_context()
    original = base.auto_offload_context
    base.model_integration = SimpleNamespace(record_batch=lambda *args: None)
    base.train_dataloader = None
    base.current_token_counts = {}
    base.step_token_counts = {}
    base.preforward = lambda batch: batch
    base.loss_fn = None
    base.postforward = lambda outputs, *args, **kwargs: (outputs.square().mean(), {})
    torch.manual_seed(17)
    model = torch.nn.Sequential(torch.nn.Linear(64, 128), torch.nn.GELU(), torch.nn.Linear(128, 64)).to(device)
    reference = deepcopy(model)

    def forward(input_ids, use_cache):
        assert not use_cache
        assert OffloadSession.get_active() is base.auto_offload_context
        return model(input_ids)

    base.model = forward
    config = OffloadConfig(max_resident_activation_mb=0, max_offload_activation_mb=64)
    with attach(trainer, config) as plugin:
        for _ in range(3):
            inputs = torch.randn(64, 64, device=device)
            model.zero_grad(set_to_none=True)
            reference.zero_grad(set_to_none=True)
            expected = reference(inputs).square().mean()
            expected.backward()
            actual, _ = base.forward_backward_step({"input_ids": inputs}, {})
            torch.testing.assert_close(actual, expected)
            for parameter, baseline in zip(model.parameters(), reference.parameters()):
                torch.testing.assert_close(parameter.grad, baseline.grad)
            assert OffloadSession.get_active() is None
        assert plugin.session.mode == "replay"
        assert plugin.session.residency_manager._host_pool.total_allocated > 0
    assert base.auto_offload_context is original


@pytest.mark.parametrize("precompiled", [False, True])
def test_graph_compiler_offload_and_restore(precompiled):
    pytest.importorskip("hyper_parallel")
    from contextlib import nullcontext

    from hyper_offload.compilation.transfers import GRAPH_OFFLOAD, GRAPH_PREFETCH
    from hyper_parallel.compile.compiler import GraphCompiler
    from hyper_parallel.compile.pass_config import PassConfig

    device = torch.device("cpu")
    if hasattr(torch, "npu") and torch.npu.is_available():
        device = torch.device("npu:0")
        torch.npu.set_device(device)
    elif torch.cuda.is_available():
        device = torch.device("cuda:0")
    torch.manual_seed(17)
    model = torch.nn.Sequential(torch.nn.Linear(64, 128), torch.nn.GELU(), torch.nn.Linear(128, 64)).to(device)
    reference = deepcopy(model)

    def train_step(module, inputs):
        y = module(inputs)
        return y.square().mean(), {"mean": y.detach().mean()}

    compiler = GraphCompiler(model, train_step, pass_config=PassConfig(fsdp_enabled=False), device=device)
    original = nullcontext()
    trainer = SimpleNamespace(base=SimpleNamespace(auto_offload_context=original, graph_compiler=compiler))
    if precompiled:
        compiler.compile(inputs=torch.randn(64, 64, device=device))
    config = OffloadConfig(max_resident_activation_mb=0, max_offload_activation_mb=64)

    def check_step():
        x = torch.randn(64, 64, device=device)
        expected, metrics = train_step(reference, x)
        expected.backward()
        actual, result = compiler.forward_backward(inputs=x)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(result, metrics)
        for parameter, baseline in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(parameter.grad, baseline.grad)

    try:
        with attach(trainer if not precompiled else compiler, config) as plugin:
            assert trainer.base.auto_offload_context is original
            for _ in range(3):
                check_step()
            assert plugin.plan.selected and plugin.plan.host_bytes > 0
            module = compiler.joint_graph.graph_module
            targets = [node.target for node in module.graph.nodes]
            if device.type != "cpu":
                assert targets.count(GRAPH_OFFLOAD) == targets.count(GRAPH_PREFETCH) == len(plugin.plan.selected)
            else:
                assert targets.count(torch.ops.aten._to_copy.default) >= 2 * len(plugin.plan.selected)
        assert all(node.target != GRAPH_OFFLOAD for node in module.graph.nodes)
        check_step()
    finally:
        compiler.close()
