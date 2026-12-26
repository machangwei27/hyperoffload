# Copyright 2026 Huawei Technologies Co., Ltd
# SPDX-License-Identifier: Apache-2.0
"""Order-independent saved-tensor prefetch tests."""

from __future__ import annotations

from hyper_offload.api.saved import SavedTensorSession


def test_concurrent_prefetch_keeps_only_unambiguous_successors():
    paths = {
        10: [0, 1, 2],
        11: [0, 1, 3],
    }
    assert SavedTensorSession._compile_concurrent_order(paths) == {0: 1}


def test_single_worker_path_preserves_full_prefetch_chain():
    paths = {10: [4, 5, 6]}
    assert SavedTensorSession._compile_concurrent_order(paths) == {4: 5, 5: 6}
