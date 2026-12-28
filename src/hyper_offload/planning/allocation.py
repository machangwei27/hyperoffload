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
"""Build allocator warmup plans from trace lifetimes."""

from __future__ import annotations

from collections import defaultdict
from numbers import Integral

from hyper_offload.ir.allocation import AllocationBucket, AllocationPlan
from hyper_offload.ir.artifact import TraceArtifact
from hyper_offload.ir.trace import ActivationTrace


def build_allocation_plan(
    trace_or_artifact: ActivationTrace | TraceArtifact,
    *,
    max_bytes: int | None = None,
    min_bytes: int = 0,
    alignment_bytes: int = 1,
) -> AllocationPlan:
    """Create allocator buckets from maximum concurrent trace lifetimes.

    A storage is live from its first trace access through its last access. The
    resulting peak count is computed independently for each aligned byte size,
    which lets the runtime seed the allocator without retaining model tensors.
    If ``max_bytes`` is set, larger buckets are selected first until the cap is
    reached.
    """
    trace = trace_or_artifact.trace if isinstance(trace_or_artifact, TraceArtifact) else trace_or_artifact
    if not isinstance(trace, ActivationTrace):
        raise TypeError("trace_or_artifact must be an ActivationTrace or TraceArtifact")
    trace = trace.validate()
    _validate_nonnegative_integer(max_bytes, "max_bytes", allow_none=True)
    _validate_nonnegative_integer(min_bytes, "min_bytes")
    _validate_positive_integer(alignment_bytes, "alignment_bytes")

    # Build storage lifetimes in one pass.  Re-scanning every op for every
    # storage is quadratic on large eager traces (DS61 has tens of thousands
    # of ops and thousands of storage IDs) and would turn preallocation into a
    # multi-minute CPU bubble after trace capture.
    first_access: dict[int, int] = {}
    last_access: dict[int, int] = {}
    for op_id, op in enumerate(trace.ops):
        for access in op.accesses:
            sid = access.storage_id
            if sid in trace.storage_sizes:
                first_access.setdefault(sid, op_id)
                last_access[sid] = op_id

    events: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    for sid, size in trace.storage_sizes.items():
        first = first_access.get(sid)
        if first is None or size < min_bytes:
            continue
        aligned = _align(size, alignment_bytes)
        events[first][aligned] += 1
        events[last_access[sid] + 1][aligned] -= 1

    current: dict[int, int] = defaultdict(int)
    peak_counts: dict[int, int] = defaultdict(int)
    trace_peak_bytes = 0
    for op_id in range(len(trace.ops) + 1):
        for size, delta in events.get(op_id, {}).items():
            current[size] += delta
            if current[size] < 0:
                raise ValueError(f"allocation lifetime underflow for size {size}")
            peak_counts[size] = max(peak_counts[size], current[size])
        trace_peak_bytes = max(
            trace_peak_bytes,
            sum(size * count for size, count in current.items()),
        )

    full_bytes = sum(size * count for size, count in peak_counts.items())
    selected = dict(peak_counts)
    if max_bytes is not None and full_bytes > max_bytes:
        selected = {}
        remaining = max_bytes
        for size in sorted(peak_counts, key=lambda item: (item * peak_counts[item], item), reverse=True):
            count = min(peak_counts[size], remaining // size)
            if count:
                selected[size] = count
                remaining -= size * count

    buckets = tuple(
        AllocationBucket(size_bytes=size, count=count)
        for size, count in sorted(selected.items())
        if count > 0
    )
    return AllocationPlan(
        buckets=buckets,
        trace_op_count=len(trace.ops),
        trace_peak_bytes=trace_peak_bytes,
        full_bytes=full_bytes,
    )


def _align(size: int, alignment: int) -> int:
    return ((size + alignment - 1) // alignment) * alignment


def _validate_nonnegative_integer(value, name: str, *, allow_none: bool = False) -> None:
    if allow_none and value is None:
        return
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def _validate_positive_integer(value, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
