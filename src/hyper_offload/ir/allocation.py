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
"""Allocator warmup plan derived from an eager execution trace."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral


@dataclass(frozen=True)
class AllocationBucket:
    """One size bucket and its maximum concurrent block count."""

    size_bytes: int
    count: int

    def __post_init__(self) -> None:
        for name, value in (("size_bytes", self.size_bytes), ("count", self.count)):
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f"allocation {name} must be a positive integer")

    @property
    def total_bytes(self) -> int:
        """Bytes requested by this bucket."""
        return self.size_bytes * self.count


@dataclass(frozen=True)
class AllocationPlan:
    """Temporary allocator blocks to prime before replay."""

    buckets: tuple[AllocationBucket, ...] = ()
    trace_op_count: int = 0
    trace_peak_bytes: int = 0
    full_bytes: int = 0

    def __post_init__(self) -> None:
        buckets = tuple(self.buckets)
        if any(not isinstance(bucket, AllocationBucket) for bucket in buckets):
            raise TypeError("allocation plan buckets must be AllocationBucket instances")
        for name, value in (
            ("trace_op_count", self.trace_op_count),
            ("trace_peak_bytes", self.trace_peak_bytes),
            ("full_bytes", self.full_bytes),
        ):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                raise ValueError(f"allocation plan {name} must be a nonnegative integer")
        object.__setattr__(self, "buckets", buckets)

    @property
    def total_bytes(self) -> int:
        """Bytes included after any configured cap."""
        return sum(bucket.total_bytes for bucket in self.buckets)

    @property
    def block_count(self) -> int:
        """Number of temporary blocks in the plan."""
        return sum(bucket.count for bucket in self.buckets)
