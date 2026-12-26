# Copyright 2026 Huawei Technologies Co., Ltd
# SPDX-License-Identifier: Apache-2.0
"""Run an independent eager or compiled training correctness smoke test."""

import argparse
from contextlib import nullcontext
from copy import deepcopy

import torch

from hyper_offload import OffloadConfig, OffloadSession


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("eager", "compile"), default="compile")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=3)
    options = parser.parse_args()
    if options.steps < 1:
        parser.error("--steps must be positive")
    if options.device.startswith("npu"):
        import torch_npu  # noqa: F401

        torch.npu.set_device(options.device)
    if options.mode == "eager" and options.device == "cpu":
        parser.error("eager transfer testing requires an NPU or CUDA device")
    torch.manual_seed(17)
    model = torch.nn.Sequential(torch.nn.Linear(16, 64), torch.nn.GELU(), torch.nn.Linear(64, 16))
    model = model.to(options.device)
    reference = deepcopy(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.01)
    config = OffloadConfig(max_resident_activation_mb=0, max_offload_activation_mb=64)
    session = OffloadSession(config) if options.mode == "eager" else None
    if options.mode == "compile":
        from hyper_offload import OffloadBackend

        backend = OffloadBackend(config, compiler="aot_eager")
        model = torch.compile(model, backend=backend, dynamic=False, fullgraph=True)
    try:
        for step in range(options.steps):
            inputs = torch.randn(32, 16, device=options.device)
            optimizer.zero_grad(set_to_none=True)
            reference_optimizer.zero_grad(set_to_none=True)
            expected = reference(inputs).square().mean()
            expected.backward()
            with session if session is not None else nullcontext():
                actual = model(inputs).square().mean()
                actual.backward()
            torch.testing.assert_close(actual, expected)
            for parameter, baseline in zip(model.parameters(), reference.parameters()):
                torch.testing.assert_close(parameter.grad, baseline.grad)
            optimizer.step()
            reference_optimizer.step()
            for parameter, baseline in zip(model.parameters(), reference.parameters()):
                torch.testing.assert_close(parameter, baseline)
            print(f"step={step} mode={options.mode} correctness=passed")
    finally:
        if session is not None:
            session.close()


if __name__ == "__main__":
    main()
