# Copyright 2026 Huawei Technologies Co., Ltd
# SPDX-License-Identifier: Apache-2.0
"""Keep reducing eligible memory peaks when another peak cannot be offloaded."""

import pytest

from hyper_offload.ir.schedule import ResidencyActionType
from hyper_offload.ir.trace import AccessKind, ActivationTrace, StorageAccess, TraceOp
from hyper_offload.planning import PeakResidencyPlanner


@pytest.mark.parametrize("masking", [False, True])
def test_unavoidable_tail_does_not_hide_earlier_reducible_peak(masking):
    trace = ActivationTrace(
        ops=[
            TraceOp("activation", accesses=[StorageAccess(0, 1, AccessKind.WRITE)]),
            TraceOp("temporary", accesses=[StorageAccess(1, 2, AccessKind.WRITE)]),
            TraceOp("consume", accesses=[StorageAccess(2, 1, AccessKind.READ)]),
            TraceOp("unavoidable", accesses=[StorageAccess(3, 3, AccessKind.WRITE)]),
        ],
        storage_sizes={1: 100, 2: 150, 3: 1024},
        retained_sids={3},
        memory_limit_bytes=200,
    )
    schedule = PeakResidencyPlanner(enable_communication_masking=masking).build(trace)
    assert any(action.kind == ResidencyActionType.COPY_D2H and action.storage_id == 1
               for actions in schedule.post.values() for action in actions)
    assert all(action.storage_id != 3 for actions in schedule.post.values() for action in actions)
