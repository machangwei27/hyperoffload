"""Run the frozen DS61 recipe with the external HyperOffload training entry."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

from run_boundary import run

ALLOCATORS = {
    "expandable": "expandable_segments:True",
    "native": "expandable_segments:False",
    "split256": "expandable_segments:False,max_split_size_mb:256",
    "split1024": "expandable_segments:False,max_split_size_mb:1024",
    "segment64": "expandable_segments:True,segment_size_mb:64",
    "page1g": "expandable_segments:True,page_size:1g",
}

parser = argparse.ArgumentParser()
parser.add_argument("name")
parser.add_argument("device")
parser.add_argument("--mbs", type=int)
parser.add_argument("--allocator", choices=ALLOCATORS, default="expandable")
parser.add_argument("--gc-interval", type=int, default=0)
parser.add_argument("--mode", choices=("saved", "inputs", "selective", "plain", "plain_trace_pool"), default="saved")
parser.add_argument("--steps", type=int, default=3)
parser.add_argument("--skip", type=int, default=0)
parser.add_argument("--host-gib", type=int, default=32)
parser.add_argument("--prefetch-mib", type=int, default=1024)
parser.add_argument("--alloc-mib", type=int, default=2048)
parser.add_argument("--min-mib", type=int, default=128)
parser.add_argument("--ops", default="topk")
parser.add_argument("--diagnose", action="store_true")
parser.add_argument("--profile", action="store_true")
opts = parser.parse_args()
world = int(os.environ["NPROC"])
if opts.device == "auto":
    opts.device = os.environ["ASCEND_VISIBLE_DEVICES"]
if world != 2 or opts.device not in ("0,1", "2,3", "4,5", "6,7"):
    parser.error("DS61 requires two distinct devices and NPROC=2")
if opts.gc_interval < 0:
    parser.error("invalid manual GC interval")
if opts.steps < 2 or not 0 <= opts.skip <= 61 or (opts.mbs is not None and opts.mbs < 1):
    parser.error("invalid steps, skip count or micro batch size")
args = SimpleNamespace(**json.loads(Path("config/train.json").read_text()))
if opts.mbs is not None:
    args.mbs = opts.mbs
opts.mbs = args.mbs
args.name = opts.name
args.alloc_conf = ALLOCATORS[opts.allocator]
args.gc_interval = opts.gc_interval
os.environ["DS61_ALLOC_CONF"] = args.alloc_conf
os.environ["DS61_GC_INTERVAL"] = str(args.gc_interval)
args.steps = opts.steps
args.ascend_profile = opts.profile
args.counts = [61 - opts.skip]
Path("experiment.json").write_text(json.dumps(vars(opts), indent=2))
run(args, args.counts[0])
result = json.loads((Path("profile_runs") / args.name / f"rc{args.counts[0]}" / "result.json").read_text())
if result["oom"]:
    raise SystemExit("OOM")
