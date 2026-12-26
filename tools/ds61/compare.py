"""Compare matched two-rank DS61 runs using Megatron's synchronized step timer."""
import argparse
import json
import math
from pathlib import Path
import re
import statistics


def transfer_nodes(log, mode, steps):
    """Only count plugin submissions; unrelated framework copies have no plugin record."""
    records = [json.loads(raw) for raw in re.findall(r"HyperOffload\.transfer (\{[^{}]+\})", log)]
    if mode == "plain":
        if records or '"d2h_bytes":' in log:
            raise ValueError("unexpected plugin transfers in baseline")
        return {"d2h": 0, "h2d": 0}
    if not records and "HyperOffload.transfer" not in log:
        # Historical logs have byte counts only, sometimes interleaved across ranks.
        for direction in ("d2h", "h2d"):
            if len(re.findall(rf'"{direction}_bytes": [1-9]\d*', log)) != 2 * steps:
                raise ValueError(f"missing {direction} transfer records")
        return None
    expected = {(rank, step) for rank in (0, 1) for step in range(1, steps + 1)}
    if len(records) != len(expected) or {(r["rank"], r["step"]) for r in records} != expected:
        raise ValueError("missing or duplicate rank/step transfer records")
    for r in records:
        if (r["d2h_nodes"] <= 0 or r["d2h_nodes"] != r["h2d_nodes"]
                or r["d2h_bytes"] <= 0 or r["d2h_bytes"] != r["h2d_bytes"]
                or r["unloaded_without_reload"] or r["repeat_reloads"]):
            raise ValueError(f"unpaired HyperOffload transfers: {r}")
    return {direction: sum(r[f"{direction}_nodes"] for r in records) for direction in ("d2h", "h2d")}


def read_run(path, warmup):
    opts = json.loads((path / "experiment.json").read_text())
    directory, = (path / "profile_runs").glob("*/rc61")
    result = json.loads((directory / "result.json").read_text())
    args = json.loads((directory / "args.json").read_text())
    args.pop("name")
    log = (directory / "train.log").read_text()
    if opts["profile"] or opts["diagnose"] or result["oom"] or result["completed"] != args["steps"]:
        raise ValueError(f"{path}: expected a completed timing run")
    if len(opts["device"].split(",")) != 2 or not all(
            f"FSDP2 PASS size=2 rank={rank}" in log for rank in (0, 1)):
        raise ValueError(f"{path}: missing two-rank correctness checks")
    peaks = re.findall(r"peak_allocated_MiB=([0-9.]+)", log)
    steps = [tuple(map(float, step)) for step in result["steps"]]
    if len(peaks) != 2 or len(steps) != args["steps"] or not all(
            all(map(math.isfinite, row)) and row[0] > 0 for row in steps):
        raise ValueError(f"{path}: invalid memory or step data")
    nodes = transfer_nodes(log, opts["mode"], len(steps))
    ms = [row[0] for row in steps[warmup:]]
    if len(ms) < 3 or warmup < 0:
        raise ValueError("need at least three measured steps per run")
    mean = statistics.mean(ms)
    return dict(run=path.name, device=opts["device"], mode=opts["mode"], ms=ms, mean_ms=mean,
                hyperoffload_nodes_all_steps_both_ranks=nodes,
                median_ms=statistics.median(ms), stdev_ms=statistics.stdev(ms),
                tokens_per_sec=2 * args["mbs"] * args["seq"] * 1000 / mean,
                peak_gib=max(map(float, peaks)) / 1024), (args, (directory / "fsdp.yaml").read_text())


def compare(paths, warmup):
    runs = [read_run(p, warmup) for p in paths]
    if not all(spec == runs[0][1] for _, spec in runs):
        raise ValueError("training or FSDP settings differ")
    baseline, plugin = (run for run, _ in runs)
    if baseline["mode"] != "plain" or plugin["mode"] == "plain" or baseline["device"] != plugin["device"]:
        raise ValueError("provide baseline then plugin on the same device pair")
    ratio = plugin["mean_ms"] / baseline["mean_ms"]
    return dict(baseline=baseline, plugin=plugin, warmup=warmup,
                step_reduction_pct=100 * (1 - ratio), throughput_gain_pct=100 * (1 / ratio - 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs=2, type=Path)
    parser.add_argument("--warmup", type=int, default=2)
    opts = parser.parse_args()
    print(json.dumps(compare(opts.runs, opts.warmup), indent=2))
