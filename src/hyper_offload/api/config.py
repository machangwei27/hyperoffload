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
"""Configuration for hyper-offload."""

from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import TYPE_CHECKING

from hyper_offload.runtime.bandwidth import TransferProfile

if TYPE_CHECKING:
    from hyper_offload.compression.transport import TransferCodec
    from hyper_offload.planning.base import ResidencyPlanner


@dataclass
class DevicePoolConfig:
    """Configuration for reusable device-side transfer buffers."""

    enabled: bool = False
    max_cached_mb: int = 0

    def __post_init__(self):
        if not isinstance(self.enabled, bool):
            raise TypeError("enabled must be a boolean")
        if isinstance(self.max_cached_mb, bool) or not isinstance(self.max_cached_mb, int):
            raise TypeError("max_cached_mb must be an integer")
        if self.max_cached_mb < 0:
            raise ValueError("max_cached_mb must be nonnegative")
        if self.enabled and self.max_cached_mb == 0:
            raise ValueError("max_cached_mb must be positive when device pool is enabled")


@dataclass
class OffloadConfig:
    """Configuration for the offload system.

    Args:
        max_resident_activation_mb: Maximum resident activation memory on device, in MiB.
        max_offload_activation_mb:  Maximum pinned host memory for offload buffers, in MiB.
            Defaults to 65536 (64 GiB).
        planner: Optional residency planner implementation.
        codec: Optional storage transfer codec. None keeps raw transfers.
        trim_before_replay: Release inactive accelerator cache before each replay.
        record_cache_reclaim: Record allocation-pressure check/reclaim costs for
            diagnostics. This does not change the reclaim policy.
        fast_replay: Skip expensive metadata hashing for operators which have no
            residency action or ShadowTensor binding. Operator identity and
            output leaf count remain checked.
        transfer_profile: Calibrated copy costs for bandwidth-aware planning.
        expose_checkpoint_inputs: Make non-reentrant checkpoint inputs visible
            to saved-tensor hooks in the framework integration.
        device_pool: Optional reusable device-buffer pool for transfer lifetimes.

    """

    max_resident_activation_mb: int = 1024
    max_offload_activation_mb: int = 65536
    planner: ResidencyPlanner | None = None
    codec: TransferCodec | None = None
    trim_before_replay: bool = True
    record_cache_reclaim: bool = False
    fast_replay: bool = False
    transfer_profile: TransferProfile | None = None
    expose_checkpoint_inputs: bool = False
    device_pool: DevicePoolConfig | None = None

    def __post_init__(self):
        if self.transfer_profile is not None and not isinstance(self.transfer_profile, TransferProfile):
            raise TypeError("transfer_profile must be a TransferProfile")
        if self.codec is not None and not all(
            callable(getattr(self.codec, name, None)) for name in ("accepts", "encode", "decode")
        ):
            raise TypeError("codec must provide accepts, encode and decode")
        if not isinstance(self.trim_before_replay, bool):
            raise TypeError('trim_before_replay must be a boolean')
        if not isinstance(self.record_cache_reclaim, bool):
            raise TypeError('record_cache_reclaim must be a boolean')
        if not isinstance(self.fast_replay, bool):
            raise TypeError('fast_replay must be a boolean')
        if not isinstance(self.expose_checkpoint_inputs, bool):
            raise TypeError('expose_checkpoint_inputs must be a boolean')
        if self.device_pool is not None and not isinstance(self.device_pool, DevicePoolConfig):
            raise TypeError("device_pool must be a DevicePoolConfig or None")
        for name in ("max_resident_activation_mb", "max_offload_activation_mb"):
            value = getattr(self, name)
            if isinstance(value, bool):
                raise TypeError(f"{name} must be integer MiB")
            try:
                setattr(self, name, operator.index(value))
            except TypeError as error:
                raise TypeError(f"{name} must be integer MiB") from error
        if self.max_resident_activation_mb < 0:
            raise ValueError("max_resident_activation_mb must be nonnegative")
        if self.max_offload_activation_mb <= 0:
            raise ValueError("max_offload_activation_mb must be positive")
