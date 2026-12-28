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
"""Autograd-lifetime replay backend for decoupled eager traces."""

from __future__ import annotations

import logging
import os

from hyper_offload.api.saved import SavedTensorSession
from hyper_offload.execution.base import BaseExecutor

logger = logging.getLogger(__name__)


class SavedTensorReplayExecutor(BaseExecutor):
    """Offload actual eager saved tensors without replaying the trace order.

    The dispatch mode remains active for the session boundary, while
    ``SavedTensorSession`` observes the real autograd pack/unpack order.  This
    is the dynamic-safe path for a decoupled artifact: no captured operator
    cursor or synthetic storage ordinal is used to decide when a tensor is
    needed again.
    """

    dynamic_order = True
    requires_graph_lanes = False
    requires_dispatch_mode = False

    def __init__(self, residency_manager, config, *, min_bytes: int) -> None:
        super().__init__(residency_manager, shadow_outputs=False)
        self._saved = SavedTensorSession(config, min_bytes=min_bytes)

    def enter_saved(self) -> None:
        self._saved.__enter__()

    def exit_saved(self, exc_type, exc_value, traceback) -> None:
        self._saved.__exit__(exc_type, exc_value, traceback)

    def dispatch(self, func, args, kwargs):
        """Execute eagerly; saved-tensor hooks own the residency decisions.

        The decoupled replay backend must not impose the captured operator
        cursor on a dynamic eager graph.  Native autograd invokes ``_pack`` and
        ``_unpack`` at the actual save/consume boundaries, so dispatch only
        forwards the operation and avoids per-op trace bookkeeping overhead.
        """
        return func(*args, **(kwargs or {}))

    def on_op_end(self, result):
        return result

    def finish(self) -> None:
        """SavedTensorSession owns transfer synchronization on context exit."""
        if os.environ.get("HYPER_OFFLOAD_DEBUG_TRACE"):
            pool = self._saved.device_pool
            logger.warning(
                "SavedTensorReplay transfers: %s device_pool=%s",
                self._saved.stats,
                None if pool is None else pool.stats,
            )

    @property
    def stats(self) -> dict:
        return self._saved.stats

    def close_saved(self) -> None:
        self._saved.close()

