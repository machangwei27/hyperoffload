"""Read raw Ascend CPU events and allocator records without modifying the profile."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path


def paired_transfers(events):
    packets = {"D2H": Counter(), "H2D": Counter()}
    for entry in events:
        if entry.get("ph") != "X":
            continue
        name, _, key = entry.get("name", "").partition(" ")
        if name in ("HyperOffload::D2H", "HyperOffload::H2D"):
            packets[name.split("::")[1]][key] += 1
    if not any(packets.values()):
        return None  # No markers: legacy captures cannot establish packet identity.
    if packets["D2H"] != packets["H2D"] or any(n != 1 for n in packets["D2H"].values()):
        raise ValueError("missing or repeated HyperOffload packet in profile")
    return len(packets["D2H"])


def inspect_rank(folder):
    meta, = folder.glob("profiler_info_*.json")
    rank = int(json.loads(meta.read_text())["rank_id"])
    output = folder / "ASCEND_PROFILER_OUTPUT"
    db = output / f"ascend_pytorch_profiler_{rank}.db"
    if not db.stat().st_size or not (output / "analyse.done").exists():
        raise ValueError(f"incomplete analysis: {folder}")
    events = json.loads((output / "trace_view.json").read_text())

    def interval(name):
        event, = (entry for entry in events if entry.get("name") == name and entry["ph"] == "X")
        start = float(event["ts"])
        return start, start + float(event["dur"])

    loss = interval("_VocabParallelCrossEntropy")
    backward = interval("_VocabParallelCrossEntropyBackward")
    optimizer = interval("Megatron.optimizer_step")
    if not loss[1] <= backward[0] < optimizer[0]:
        raise ValueError("invalid training phase order")
    with (output / "memory_record.csv").open(newline="") as stream:
        allocated = [(float(row["Timestamp(us)"]), float(row["Total Allocated(MB)"]) / 1024)
                     for row in csv.DictReader(stream) if row["Component"] == "PTA"]
    allocated.sort()

    def peak(start, end):
        return max(size for ts, size in allocated if start <= ts <= end)

    return dict(rank=rank, hyperoffload_pairs=paired_transfers(events),
                start_gib=allocated[0][1], peak_gib=max(v for _, v in allocated),
                loss_peak_gib=peak(*loss), backward_peak_gib=peak(backward[0], optimizer[0]),
                optimizer_peak_gib=peak(*optimizer), end_gib=allocated[-1][1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ascend", type=Path)
    parser.add_argument("--world", type=int, default=2)
    opts = parser.parse_args()
    ranks = [inspect_rank(folder) for folder in opts.ascend.glob("*_ascend_pt")]
    ranks.sort(key=lambda row: row["rank"])
    if [row["rank"] for row in ranks] != list(range(opts.world)):
        raise ValueError("missing or duplicate rank profiles")
    print(json.dumps(ranks, indent=2))
