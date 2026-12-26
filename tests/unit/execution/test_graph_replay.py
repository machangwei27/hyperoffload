# Copyright 2026 Huawei Technologies Co., Ltd
# SPDX-License-Identifier: Apache-2.0
"""Generalized tests for eager graph-lane replay."""

from __future__ import annotations

import unittest

import torch

from hyper_offload.execution.replay import GraphReplayExecutor
from hyper_offload.ir.replay import OpGuide
from hyper_offload.ir.schedule import ResidencySchedule
from hyper_offload.ir.schedule import ResidencyActionType as Action
from hyper_offload.runtime.residency import PhysicalBuffer


class _Manager:
    """Minimal manager for control-plane graph replay tests."""

    def __init__(self):
        self._host_pool = object()
        self.calls = []

    def copy_h2d(self, sid):
        self.calls.append(("h2d", sid))

    def copy_d2h(self, sid):
        self.calls.append(("d2h", sid))

    def release_device(self, sid):
        self.calls.append(("release_device", sid))

    def release_host(self, sid):
        self.calls.append(("release_host", sid))

    def clear_runtime(self, retained_sids=None):
        del retained_sids

    def bind(self, sid, tensor):
        return PhysicalBuffer(device=tensor.device)

    def wait_for_transfers(self):
        pass

    def sync_all_transfers(self):
        pass


def _op():
    return lambda: torch.ones(1)


class TestGraphReplayExecutor(unittest.TestCase):
    def _executor(self):
        guide = [
            OpGuide(name="<lambda>", output_leaf_count=1, execution_lane=("a",)),
            OpGuide(name="<lambda>", output_leaf_count=1, execution_lane=("b",)),
            OpGuide(name="<lambda>", output_leaf_count=1, execution_lane=("a",)),
            OpGuide(name="<lambda>", output_leaf_count=1, execution_lane=("b",)),
        ]
        executor = GraphReplayExecutor(_Manager(), ResidencySchedule(), guide, memory_limit_bytes=0)
        lane = [None]
        executor.execution_lane = lambda: lane[0]
        return executor, lane

    def test_interleaved_workers_claim_their_own_lane(self):
        executor, lane = self._executor()
        for current in (("a",), ("b",), ("a",), ("b",)):
            lane[0] = current
            executor.on_op_begin(_op(), (), {})
            executor.on_op_end(torch.ones(1))
        executor.finish()
        self.assertEqual(executor._completed, {0, 1, 2, 3})

    def test_lane_operator_mismatch_is_rejected(self):
        executor, lane = self._executor()
        lane[0] = ("a",)
        def different_name():
            return torch.ones(1)
        with self.assertRaisesRegex(RuntimeError, "replay graph operator differs"):
            executor.on_op_begin(different_name, (), {})

    def test_incomplete_lane_is_rejected(self):
        executor, lane = self._executor()
        lane[0] = ("a",)
        executor.on_op_begin(_op(), (), {})
        executor.on_op_end(torch.ones(1))
        with self.assertRaisesRegex(RuntimeError, "incomplete operations"):
            executor.finish()

    def test_post_action_waits_for_an_earlier_lane_access(self):
        manager = _Manager()
        guide = [
            OpGuide(name="<lambda>", output_leaf_count=1,
                    output_bindings={0: 7}, execution_lane=("a",)),
            OpGuide(name="<lambda>", output_leaf_count=1,
                    output_bindings={0: 7}, execution_lane=("b",)),
        ]
        schedule = ResidencySchedule()
        schedule.add_post(1, Action.COPY_D2H, 7)
        executor = GraphReplayExecutor(manager, schedule, guide, memory_limit_bytes=0)
        lane = [None]
        executor.execution_lane = lambda: lane[0]
        lane[0] = ("b",)
        executor.on_op_begin(_op(), (), {})
        executor.on_op_end(torch.ones(1))
        self.assertEqual(manager.calls, [])
        lane[0] = ("a",)
        executor.on_op_begin(_op(), (), {})
        executor.on_op_end(torch.ones(1))
        self.assertEqual(manager.calls, [("d2h", 7)])


class TestGraphLaneKey(unittest.TestCase):
    def test_edge_key_is_stable_and_worker_independent(self):
        from hyper_offload.execution.graph_lanes import GraphLanes

        self.assertEqual(GraphLanes._edge(("parent",), 2), GraphLanes._edge(("parent",), 2))
        self.assertNotEqual(GraphLanes._edge(("parent",), 1), GraphLanes._edge(("parent",), 2))

    def test_backward_registration_is_graph_based(self):
        from hyper_offload.execution.graph_lanes import GraphLanes

        lanes = GraphLanes()
        with lanes:
            value = torch.ones(4, requires_grad=True)
            loss = (value * value).sum()
            loss.backward()
        self.assertGreater(len(lanes._nodes), 0)  # pylint: disable=protected-access

