"""One-shot, same-pair search for a stronger no-offload DS61 control."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess

from compare import compare, read_run


HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("DS61_ROOT", HERE.parents[2] / "hyperoffload-env/perf_runs/ds61")).resolve()
REFERENCE = ("expandable", 0)
POLICIES = [REFERENCE, ("native", 0), ("split256", 0), ("split1024", 0),
            ("segment64", 0), ("page1g", 0), ("expandable", 5)]


def verify_policy(log, args):
    for rank in (0, 1):
        if f"DS61.allocator rank={rank} {args['alloc_conf']}" not in log:
            raise ValueError(f"missing rank {rank} allocator setting")
    for key, value in (("manual_gc", bool(args["gc_interval"])), ("manual_gc_interval", args["gc_interval"]),
                       ("global_batch_size", 104), ("micro_batch_size", 52), ("data_parallel_size", 2)):
        if not re.search(rf"^ +{key} +\.+ +{value}\s*$", log, re.MULTILINE):
            raise ValueError(f"unexpected or missing {key}={value}")
    if re.search(r"expandable_segments setting failure|1G large-page physical memory failed", log, re.I):
        raise ValueError("allocator fallback detected")


def classify_oom(log):
    phases = set()
    for rank in (0, 1):
        stack = "\n".join(line for line in log.splitlines() if line.startswith(f"[rank{rank}]:"))
        if "NPU out of memory" not in stack:
            continue
        if "in backward_step" in stack or "in run_backward" in stack:
            phases.add("backward_oom")
        elif "in forward_step" in stack:
            phases.add("forward_oom")
        else:
            phases.add("unknown_oom")
    return phases.pop() if len(phases) == 1 else "unknown_oom"


class Sweep:
    def __init__(self, name):
        self.name = name
        self.out = ROOT / name
        self.out.mkdir(exist_ok=False)
        self.snapshot = self.out / "snapshot"
        ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
        shutil.copytree(HERE, self.snapshot / "tools/ds61", ignore=ignore)
        shutil.copytree(HERE.parents[1] / "src/hyper_offload", self.snapshot / "src/hyper_offload", ignore=ignore)
        self.device = "auto"
        self.runs = []
        self.summary = {"runs": self.runs}

    def save(self, state):
        self.summary.update(state=state, device=self.device, updated=datetime.now().isoformat(timespec="seconds"))
        tmp = self.out / "summary.tmp"
        tmp.write_text(json.dumps(self.summary, indent=2, ensure_ascii=False) + "\n")
        tmp.replace(self.out / "summary.json")
        print(self.summary["updated"], state, self.device, flush=True)

    def trial(self, tag, policy, *, mode="plain", steps=7, skip=0):
        allocator, gc_interval = policy
        name = f"{self.name}_{tag}"
        path = ROOT / f"run_{name}"
        row = dict(name=name, allocator=allocator, gc_interval=gc_interval, mode=mode,
                   recompute=61 - skip, steps=steps, status="waiting_or_running")
        self.runs.append(row)
        self.save(f"waiting_or_running: {name}")
        cmd = ["bash", str(self.snapshot / "tools/ds61/run.sh"), self.device, name, "--mbs", "52", "--steps", str(steps),
               "--mode", mode, "--skip", str(skip), "--allocator", allocator, "--gc-interval", str(gc_interval)]
        if mode == "inputs":
            cmd += ["--host-gib", "24", "--min-mib", "340"]
        with (self.out / f"{tag}.log").open("x") as log:
            proc = subprocess.run(cmd, env=dict(os.environ, DS61_ROOT=str(ROOT)), stdout=log, stderr=subprocess.STDOUT)
        folder = path / "profile_runs" / name / f"rc{61 - skip}"
        if not (path / "experiment.json").exists():
            raise RuntimeError(f"launcher failed: {name}")
        opts = json.loads((path / "experiment.json").read_text())
        if self.device == "auto":
            self.device = opts["device"]
        if opts["device"] != self.device or opts["mode"] != mode:
            raise RuntimeError("device pair or mode changed")
        if (opts["allocator"], opts["gc_interval"]) != policy or opts["mbs"] != 52 or opts["skip"] != skip:
            raise RuntimeError("unexpected experiment policy")
        log = (folder / "train.log").read_text()
        args = json.loads((folder / "args.json").read_text())
        row["alloc_conf"] = args["alloc_conf"]
        try:
            verify_policy(log, args)
            if "NPU out of memory" in log:
                row["status"] = classify_oom(log)
            elif proc.returncode:
                row["status"] = "training_failed"
            elif skip:
                row["status"] = "unexpected_pass"
            else:
                metrics, _ = read_run(path, 2)
                row.update(metrics, status="pass")
        except (ValueError, KeyError) as exc:
            row.update(status="invalid", reason=str(exc))
        self.save(f"{name}: {row['status']}")
        return row

    def run(self):
        # Screen without the plugin. The first successful launch fixes the physical pair.
        controls = []
        for i, policy in enumerate(POLICIES):
            row = self.trial(f"screen{i}", policy)
            if row["status"] == "pass":
                controls.append((row["mean_ms"], policy))
            elif i == 0:
                raise RuntimeError("reference did not pass; inspect screen0.log")
        best = min(controls)[1]
        if best[0] != "expandable":
            combined = (best[0], 5)
            row = self.trial("combined", combined)
            if row["status"] == "pass":
                controls.append((row["mean_ms"], combined))
        # Recheck the two fastest controls plus the original, in reverse order.
        finalists = list(dict.fromkeys([p for _, p in sorted(controls)[:2]] + [REFERENCE]))
        confirmed = {}
        for i, policy in enumerate(reversed(finalists)):
            row = self.trial(f"confirm{i}", policy)
            if row["status"] == "pass":
                first = next(ms for ms, p in controls if p == policy)
                confirmed[policy] = (first, row["mean_ms"])
        if REFERENCE not in confirmed:
            raise RuntimeError("reference failed repeat")
        ref = confirmed[REFERENCE]
        # Avoid promoting a lucky screen or a marginal difference in noisy samples.
        consistent = [p for p, measurements in confirmed.items()
                      if all(t < b for t, b in zip(measurements, ref))
                      and statistics.mean(measurements) < 0.98 * statistics.mean(ref)]
        winner = min(consistent or [REFERENCE], key=lambda p: statistics.mean(confirmed[p]))
        self.summary.update(selected=winner, reference_ms=ref, selected_ms=confirmed[winner],
                            baseline_speedup_pct=100 * (statistics.mean(ref) / statistics.mean(confirmed[winner]) - 1))
        boundary = [self.trial(f"skip{k}", winner, skip=k, steps=3)["status"] for k in (1, 2, 61)]
        self.summary["boundary_pass"] = all(s == "forward_oom" for s in boundary)
        if not self.summary["boundary_pass"]:
            self.save("boundary_changed: do not accept as baseline")
            return
        # Independent, balanced AB/BA confirmation with identical allocator, GC and input settings.
        paths = []
        for tag, mode in (("a1", "plain"), ("b1", "inputs"), ("b2", "inputs"), ("a2", "plain")):
            row = self.trial(tag, winner, mode=mode)
            if row["status"] != "pass":
                raise RuntimeError(f"failed paired validation: {tag}")
            paths.append(ROOT / row["run"])
        pairs = [compare([paths[i], paths[j]], 2) for i, j in ((0, 1), (3, 2))]
        a, b = [statistics.mean(pair[side]["mean_ms"] for pair in pairs) for side in ("baseline", "plugin")]
        self.summary.update(paired_gains_pct=[p["throughput_gain_pct"] for p in pairs],
                            baseline_mean_ms=a, plugin_mean_ms=b, throughput_gain_pct=100 * (a / b - 1))
        self.save("complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    opts = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_]+", opts.name):
        parser.error("use a unique alphanumeric run name")
    sweep = Sweep(opts.name)
    try:
        sweep.run()
    except Exception as exc:
        sweep.save(f"failed: {exc}")
        raise
