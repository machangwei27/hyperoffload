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
"""Unit tests for the reusable device transfer-buffer pool."""

import torch

from hyper_offload.runtime.device_memory import DeviceMemoryPool, ReuseFence


class _Fence:
    def __init__(self, done=False):
        self.done = done

    def query(self):
        return self.done

    def synchronize(self):
        self.done = True


def test_pool_reuses_completed_exact_size_buffer():
    pool = DeviceMemoryPool(64)
    first = pool.acquire(16, torch.device("cpu"))
    pointer = first.data_ptr()
    assert pool.release(first)

    second = pool.acquire(16, torch.device("cpu"))
    assert second.data_ptr() == pointer
    assert pool.stats["hits"] == 1
    assert pool.cached_bytes == 0


def test_pool_does_not_wait_for_pending_buffer():
    pool = DeviceMemoryPool(64)
    first = pool.acquire(16, torch.device("cpu"))
    fence = _Fence(done=False)
    assert pool.release(first, ReuseFence(fence))

    second = pool.acquire(16, torch.device("cpu"))
    assert pool.stats["misses"] == 2
    assert second.data_ptr() != first.data_ptr()

    fence.done = True
    third = pool.acquire(16, torch.device("cpu"))
    assert pool.stats["hits"] == 1
    assert third.data_ptr() == first.data_ptr()


def test_pool_respects_cache_limit_without_blocking_allocation():
    pool = DeviceMemoryPool(16)
    first = pool.acquire(16, torch.device("cpu"))
    assert pool.release(first)
    second = pool.acquire(8, torch.device("cpu"))
    assert pool.release(second)
    assert pool.cached_bytes <= 16
