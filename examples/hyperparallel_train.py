# Copyright 2026 Huawei Technologies Co., Ltd
# SPDX-License-Identifier: Apache-2.0
"""Launch a HyperParallel TextTrainer from its native configuration."""

import argparse
from functools import partial
from pathlib import Path

from hyper_offload import OffloadConfig, SavedTensorSession, calibrate_bandwidth
from hyper_offload.integrations.hyperparallel import attach
from hyper_parallel.trainer.config.parser import load_training_config
from hyper_parallel.trainer.text_trainer import TextTrainer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device-mb", type=int, default=1024)
    parser.add_argument("--host-mb", type=int, default=65536)
    parser.add_argument("--saved-min-kib", type=int, help="use the eager saved tensor path above this size")
    parser.add_argument("--calibrate", action="store_true", help="measure copy costs before planning")
    parser.add_argument("--baseline", action="store_true", help="run the same trainer without the plugin")
    parser.add_argument("config", type=Path)
    parser.add_argument("overrides", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    trainer = TextTrainer(load_training_config(args.config, args.overrides))
    if args.baseline:
        trainer.train()
        return
    config = OffloadConfig(
        max_resident_activation_mb=args.device_mb,
        max_offload_activation_mb=args.host_mb,
        transfer_profile=calibrate_bandwidth() if args.calibrate else None,
    )
    factory = None if args.saved_min_kib is None else partial(SavedTensorSession, min_bytes=args.saved_min_kib * 1024)
    with attach(trainer, config, session_factory=factory) as plugin:
        trainer.train()
        if trainer.base.graph_compiler is not None:
            plan = plugin.plan
            if plan is None:
                raise RuntimeError("training finished without compiling a joint graph")
            print(f"HyperOffload selected={len(plan.selected)} host_bytes={plan.host_bytes}", flush=True)
        else:
            print(f"HyperOffload mode={plugin.session.mode}", flush=True)
            if factory:
                print(f"HyperOffload transfers={plugin.session.stats}", flush=True)


if __name__ == "__main__":
    main()
