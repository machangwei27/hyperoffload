# Copyright 2026 Huawei Technologies Co., Ltd
# SPDX-License-Identifier: Apache-2.0
"""Check plugin-only copy counts, including prefetch and unmatched packet IDs."""
import json
from pathlib import Path
import runpy
from unittest.mock import MagicMock, patch

import pytest

from hyper_offload import OffloadConfig, SavedTensorSession, TransferProfile

TOOLS = Path(__file__).resolve().parents[2] / "tools" / "ds61"
paired_transfers = runpy.run_path(str(TOOLS / "check_profile.py"))["paired_transfers"]
transfer_nodes = runpy.run_path(str(TOOLS / "compare.py"))["transfer_nodes"]


def test_count_only_submitted_copies():
    session = SavedTensorSession(OffloadConfig(transfer_profile=TransferProfile(((64, 1, 1),))),
                                 min_bytes=64, trace_transfers=True)
    tensor = MagicMock(is_leaf=False, _base=None, _version=0)
    tensor.device.type = "npu"
    tensor.numel.return_value = 16
    tensor.element_size.return_value = 4
    tensor.storage_offset.return_value = 0
    tensor.untyped_storage.return_value.nbytes.return_value = 64
    session._stream = MagicMock(device=tensor.device)
    session.mode = "replay"
    with patch.object(session.pool, "acquire") as acquire, patch.object(session.pool, "release"), \
            patch("torch.accelerator.current_stream"), patch("torch.Event"), \
            patch("torch.profiler.record_function") as marker, session:
        host = acquire.return_value.view.return_value.view.return_value
        host.nbytes = 64
        early, late = session._pack(tensor), session._pack(tensor)
        session._unpack(late)  # One on-demand copy plus one prefetch.
        assert session.stats["h2d_nodes"] == 2
        session._unpack(early)
        assert session.stats["prefetch_hits"] == 1
        assert session.stats["d2h_nodes"] == session.stats["h2d_nodes"] == 2
        assert not session.stats["repeat_reloads"] and not session.stats["unloaded_without_reload"]
        events = [{"ph": "X", "name": call.args[0]} for call in marker.call_args_list]
        assert paired_transfers(events) == 2
        session._pack(tensor)
        session._unpack(early)
        assert session.stats["d2h_nodes"] == session.stats["h2d_nodes"] == 3
        assert session.stats["repeat_reloads"] == session.stats["unloaded_without_reload"] == 1
        with pytest.raises(ValueError, match="packet"):
            paired_transfers([{"ph": "X", "name": call.args[0]} for call in marker.call_args_list])
    with session:
        assert session.stats["d2h_nodes"] == session.stats["h2d_nodes"] == 0
    session.close()


def test_dual_rank_reporting_excludes_framework_and_probe():
    noise = "acl_memcpy_device_to_host\nacl_memcpy_host_to_device\nPROBE 0\n"
    assert transfer_nodes(noise, "plain", 2) == {"d2h": 0, "h2d": 0}
    assert paired_transfers([{"ph": "X", "name": "acl_memcpy_device_to_host"}]) is None
    records = [dict(rank=rank, step=step, d2h_nodes=62, h2d_nodes=62, prefetch_hits=61,
                    d2h_bytes=23664263168, h2d_bytes=23664263168, repeat_reloads=0, unloaded_without_reload=0)
               for rank in (0, 1) for step in (1, 2)]

    def report():
        return transfer_nodes(noise + "".join(f"HyperOffload.transfer {json.dumps(r)}\n" for r in records),
                              "inputs", 2)

    assert report() == {"d2h": 248, "h2d": 248}
    records[0].update(unloaded_without_reload=1, repeat_reloads=1)
    with pytest.raises(ValueError, match="unpaired"):
        report()
    records.pop()
    with pytest.raises(ValueError, match="missing"):
        report()
