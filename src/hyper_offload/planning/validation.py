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
"""Validation for schedules supplied by planners or external agents."""

from __future__ import annotations

from numbers import Integral

from hyper_offload.ir.artifact import TraceArtifact
from hyper_offload.ir.schedule import ResidencyAction, ResidencyActionType, ResidencySchedule
from hyper_offload.ir.trace import ActivationTrace


def validate_schedule(
    trace_or_artifact: ActivationTrace | TraceArtifact,
    schedule: ResidencySchedule,
) -> ResidencySchedule:
    """Validate an agent schedule before it reaches the residency runtime.

    This is deliberately a structural check.  The runtime still validates
    operator order, tensor metadata and aliases on every replay.  A schedule
    is therefore free to choose a performance-oriented placement, while an
    invalid placement fails loudly instead of silently changing numerical
    results.
    """
    if isinstance(trace_or_artifact, TraceArtifact):
        trace = trace_or_artifact.trace
    elif isinstance(trace_or_artifact, ActivationTrace):
        trace = trace_or_artifact
    else:
        raise TypeError("trace_or_artifact must be an ActivationTrace or TraceArtifact")
    if not isinstance(schedule, ResidencySchedule):
        raise TypeError("schedule must be a ResidencySchedule")

    trace = trace.validate()
    operation_count = len(trace.ops)
    storage_ids = set(trace.storage_sizes)
    for phase_name, phase in (("pre", schedule.pre), ("post", schedule.post)):
        if not isinstance(phase, dict):
            raise TypeError(f"schedule.{phase_name} must be a dict")
        for op_id, actions in phase.items():
            _validate_index(op_id, f"schedule.{phase_name} op_id", operation_count)
            if not isinstance(actions, (list, tuple)):
                raise TypeError(f"schedule.{phase_name}[{op_id}] must be a list")
            for action in actions:
                if not isinstance(action, ResidencyAction):
                    raise TypeError("schedule actions must be ResidencyAction instances")
                if action.op_id != op_id:
                    raise ValueError(
                        f"schedule {phase_name} key {op_id} disagrees with action op_id "
                        f"{action.op_id}"
                    )
                _validate_index(action.op_id, "schedule action op_id", operation_count)
                _validate_index(action.storage_id, "schedule action storage_id", None)
                if action.storage_id not in storage_ids:
                    raise ValueError(
                        f"schedule action references unknown storage ID {action.storage_id}"
                    )
                if not isinstance(action.kind, ResidencyActionType):
                    raise TypeError("schedule action kind must be a ResidencyActionType")
                if phase_name == "pre" and action.kind in (
                    ResidencyActionType.COPY_D2H,
                    ResidencyActionType.RELEASE_DEVICE,
                ):
                    raise ValueError(f"{action.kind.name} is only valid as a post action")
                if phase_name == "post" and action.kind == ResidencyActionType.COPY_H2D:
                    raise ValueError("COPY_H2D is only valid as a pre action")
    return schedule


def _validate_index(value, name: str, upper_bound: int | None) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    if upper_bound is not None and value >= upper_bound:
        raise ValueError(f"{name} {value} is outside the trace")
