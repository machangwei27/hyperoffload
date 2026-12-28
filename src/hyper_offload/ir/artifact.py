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
"""Immutable output of an eager trace capture pass."""

from __future__ import annotations

from dataclasses import dataclass

from hyper_offload.ir.replay import OpGuide
from hyper_offload.ir.trace import ActivationTrace


@dataclass(frozen=True)
class TraceArtifact:
    """Trace data shared by an external planner and the replay runtime.

    ``ActivationTrace`` is the planner-facing execution model.  ``OpGuide``
    contains the independent replay contract (operator identity, aliases,
    output structure and graph lane).  Keeping both in one artifact lets an
    agent optimize residency without gaining access to, or modifying, model
    execution.
    """

    trace: ActivationTrace
    guide: tuple[OpGuide, ...]
    graph_replay: bool = False
    capture_shadow_outputs: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.trace, ActivationTrace):
            raise TypeError("trace must be an ActivationTrace")
        normalized = self.trace.validate()
        if normalized is not self.trace:
            object.__setattr__(self, "trace", normalized)
        guide = tuple(self.guide)
        if any(not isinstance(item, OpGuide) for item in guide):
            raise TypeError("guide must contain OpGuide entries")
        if len(guide) != len(self.trace.ops):
            raise ValueError(
                "trace and replay guide must contain the same number of operations"
            )
        object.__setattr__(self, "guide", guide)
        if not isinstance(self.graph_replay, bool):
            raise TypeError("graph_replay must be a boolean")
        if not isinstance(self.capture_shadow_outputs, bool):
            raise TypeError("capture_shadow_outputs must be a boolean")

    @property
    def op_count(self) -> int:
        """Number of recorded operations."""
        return len(self.guide)

    @property
    def storage_ids(self) -> frozenset[int]:
        """Storage IDs known to the planner and runtime."""
        return frozenset(self.trace.storage_sizes)
