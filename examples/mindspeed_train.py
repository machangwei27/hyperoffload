# Copyright 2026 Huawei Technologies Co., Ltd
# SPDX-License-Identifier: Apache-2.0
"""Launch an existing Megatron training script with the independent plugin."""

import argparse
import runpy
import sys
from functools import partial
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device-mb", type=int, default=1024)
    parser.add_argument("--host-mb", type=int, default=65536)
    parser.add_argument("--saved-min-kib", type=int, help="enable automatic calibration and large saved tensor offload")
    parser.add_argument("entry", type=Path)
    parser.add_argument("args", nargs=argparse.REMAINDER)
    options = parser.parse_args()
    entry = options.entry.resolve(strict=True)
    # MindSpeed reads Megatron arguments while installing its own adaptor.
    sys.argv = [str(entry), *options.args]
    sys.path.insert(0, str(entry.parent))
    import mindspeed.megatron_adaptor  # noqa: F401
    from hyper_offload import OffloadConfig, SavedTensorSession
    from hyper_offload.integrations.mindspeed import install

    config = OffloadConfig(
        max_resident_activation_mb=options.device_mb,
        max_offload_activation_mb=options.host_mb,
    )
    factory = (None if options.saved_min_kib is None else
               partial(SavedTensorSession, min_bytes=options.saved_min_kib * 1024))
    with install(config, session_factory=factory) as plugin:
        runpy.run_path(str(entry), run_name="__main__")
        sessions = [wrapper.session for wrapper in plugin.factory.schedules.values() if wrapper.session is not None]
        print(f"HyperOffload sessions={len(sessions)} modes={[s.mode for s in sessions]}", flush=True)
        if factory:
            print(f"HyperOffload transfers={[s.stats for s in sessions]}", flush=True)


if __name__ == "__main__":
    main()
