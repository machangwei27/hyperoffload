"""Only the training entry changes. Model, optimizer and data are owned by the baseline."""
import json
import os
import sys
import time
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import original
import torch

from hyper_offload import (
    AllocationConfig,
    AllocatorSchedule,
    OffloadConfig,
    SavedTensorSession,
    calibrate_bandwidth,
)
from hyper_offload.integrations.mindspeed import install
from hyper_offload.integrations.checkpoint import expose_checkpoint_inputs


def profile_optimizer():
    from megatron.training import training

    train_step = training.train_step

    def measured(forward_step_func, data_iterator, model, optimizer, *args, **kwargs):
        update = optimizer.step

        def step(*a, **kw):
            # Include gradient preparation, clipping and parameter copies around AdamW.
            with torch.profiler.record_function("Megatron.optimizer_step"):
                return update(*a, **kw)

        optimizer.step = step
        try:
            return train_step(forward_step_func, data_iterator, model, optimizer, *args, **kwargs)
        finally:
            optimizer.step = update

    training.train_step = measured


def diagnose():
    from megatron.training import training

    train_step = training.train_step

    def mark(tag):
        torch.npu.synchronize()
        stats = torch.npu.memory_stats()
        stats = json.dumps({
            k: v for k, v in stats.items() if k.startswith("num_")
            or k in ("allocated_bytes.all.current", "reserved_bytes.all.current")
        })
        print(f"MARK {os.environ['RANK']} {tag} {time.monotonic()} {stats}", flush=True)

    def measured(forward_step_func, data_iterator, model, optimizer, *args, **kwargs):
        update = optimizer.step

        def forward(*a, **kw):
            result = forward_step_func(*a, **kw)
            mark("forward_end")
            return result

        def step(*a, **kw):
            mark("backward_end")
            return update(*a, **kw)

        mark("start")
        optimizer.step = step
        try:
            return train_step(forward, data_iterator, model, optimizer, *args, **kwargs)
        finally:
            optimizer.step = update
            mark("end")

    training.train_step = measured


class MeasuredSaved(SavedTensorSession):
    def __enter__(self):
        if self.profile is None:
            activation_mib = int(os.environ["MBS"]) * 7
            sizes = sorted({4, 32, activation_mib, 688})
            self.profile = calibrate_bandwidth(tuple(mib << 20 for mib in sizes))
            print(f"PROBE {os.environ['RANK']} {self.profile} {self.profile.rates_gib_s}", flush=True)
        return super().__enter__()

    def __exit__(self, *exc):
        result = super().__exit__(*exc)
        record = dict(self.stats, rank=int(os.environ["RANK"]), step=self._generation,
                      pool_bytes=self.pool.total_allocated)
        print(f"HyperOffload.transfer {json.dumps(record)}", flush=True)
        return result


class AllocatorScheduleFactory:
    """Patch the schedule factory without installing activation offload."""

    def __init__(self, target, allocation_config):
        self.target = target
        self.original = target.get_forward_backward_func
        self.config = allocation_config
        self.schedules = []
        self._wrapped_by_id = {}

    def __call__(self, *args, **kwargs):
        schedule = self.original(*args, **kwargs)
        cached = self._wrapped_by_id.get(id(schedule))
        if cached is not None and cached.schedule is schedule:
            return cached
        wrapped = AllocatorSchedule(schedule, self.config)
        self.schedules.append(wrapped)
        self._wrapped_by_id[id(schedule)] = wrapped
        return wrapped

    def close(self):
        if self.target.get_forward_backward_func is self:
            self.target.get_forward_backward_func = self.original
        for schedule in self.schedules:
            schedule.close()


def main():
    opts = json.loads(Path("/work/experiment.json").read_text())
    allocator = os.environ["PYTORCH_NPU_ALLOC_CONF"]
    if allocator != os.environ["DS61_ALLOC_CONF"]:
        raise RuntimeError("launcher overrode the requested allocator")
    print(f"DS61.allocator rank={os.environ['RANK']} {allocator}", flush=True)
    if opts["profile"]:
        if int(os.environ["WORLD_SIZE"]) == 2:
            sys.argv.insert(sys.argv.index("--profile-ranks") + 2, "1")
        profile_optimizer()
    if opts["diagnose"]:
        diagnose()
    if opts["mode"] == "plain":
        return original.main()
    if opts["mode"] == "plain_trace_pool":
        from megatron.training import training

        factory = AllocatorScheduleFactory(
            training,
            AllocationConfig(
                enabled=True,
                max_preallocate_mb=opts.get("alloc_mib", 2048),
                min_bytes=opts["min_mib"] << 20,
                # Keep model and activation allocations in the same NPU
                # caching allocator. A separate torch_npu MemPool duplicates
                # the model's already-reserved blocks on a 60 GiB card.
                use_mem_pool=False,
                best_effort=False,
            ),
        )
        training.get_forward_backward_func = factory
        try:
            return original.main()
        finally:
            factory.close()
    config = OffloadConfig(max_resident_activation_mb=opts["prefetch_mib"],
                           max_offload_activation_mb=opts["host_gib"] * 1024)
    factory = partial(MeasuredSaved, min_bytes=opts["min_mib"] << 20, trace_transfers=opts["profile"])
    plugin = install(config, session_factory=factory)
    with plugin, ExitStack() as stack:
        if opts["mode"] in ("inputs", "selective"):
            check_model = original.check_deepseek

            def prepare(model):
                check_model(model)
                ops = []
                if opts["mode"] == "selective":
                    registry = {"topk": torch.ops.aten.topk.default,
                                "attention": torch.ops.npu.npu_fusion_attention.default}
                    ops = [registry[name] for name in opts["ops"].split(",")]
                n = stack.enter_context(expose_checkpoint_inputs(model, cache_ops=ops))
                print("EXPOSED", n, flush=True)

            original.check_deepseek = prepare
        original.main()


if __name__ == "__main__":
    main()
