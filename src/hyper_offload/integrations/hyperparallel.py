# Copyright 2026 Huawei Technologies Co., Ltd
# SPDX-License-Identifier: Apache-2.0
"""Attach to an initialized HyperParallel trainer or its joint GraphCompiler."""

from __future__ import annotations

import logging
import weakref
from contextlib import nullcontext

from hyper_offload import OffloadConfig, OffloadSession

logger = logging.getLogger(__name__)


def _check_context(trainer):
    if not hasattr(trainer, "auto_offload_context"):
        raise ValueError("attach after the HyperParallel trainer has initialized auto_offload_context")
    if not isinstance(trainer.auto_offload_context, nullcontext):
        # A different context is valid in HyperParallel, but already owns the slot.
        raise ValueError("disable the trainer's built-in offload context before attaching HyperOffload")  # noqa: TRY004


class _Plugin:
    _closed = False

    def __enter__(self):
        if self._closed:
            raise RuntimeError("HyperParallel plugin is closed")
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        try:
            self.close()
        except Exception:
            if exc_type is None:
                raise
            logger.exception("HyperOffload cleanup failed during training error handling")
        return False


class HyperParallelPlugin(_Plugin):
    """Own one eager session and restore the trainer's previous context on exit."""

    def __init__(self, trainer, config: OffloadConfig, session_factory=None) -> None:
        _check_context(trainer)
        settings = getattr(trainer, "config", None)
        compile_config = getattr(settings, "compile", None)
        if getattr(trainer, "graph_compiler", None) is not None or getattr(compile_config, "enabled", False):
            raise ValueError("graph execution requires OffloadBackend or AutoOffloadPass in the compiler pipeline")
        if getattr(getattr(settings, "accelerator", None), "pp_size", 1) > 1:
            raise ValueError("HyperParallel eager offload does not support pipeline parallelism")
        checkpoint = getattr(settings, "activation_checkpoint", None)
        selective = getattr(checkpoint, "selective", None)
        if getattr(checkpoint, "mode", None) in ("selective", "hybrid") and getattr(selective, "swap_regions", None):
            raise ValueError("disable HyperParallel activation swapping before attaching HyperOffload")
        self.trainer = trainer
        self.previous = trainer.auto_offload_context
        self.session = (session_factory or OffloadSession)(config)
        self._closed = False
        trainer.auto_offload_context = self.session

    def close(self) -> None:
        """Restore the caller's context and explicitly close the standalone session."""
        if not self._closed:
            if self.trainer.auto_offload_context is self.session:
                self.trainer.auto_offload_context = self.previous
            self.session.close()
            self._closed = True


class GraphPlugin(_Plugin):
    """Apply the shared planner once to the final, executable joint FX graph."""

    def __init__(self, compiler, config: OffloadConfig) -> None:
        from hyper_offload import AutoOffloadPass

        passes = getattr(compiler, "pass_config", None)
        if passes is None or not callable(getattr(compiler, "add_post_compile_hook", None)):
            raise ValueError("expected a HyperParallel GraphCompiler with post-compile hooks")
        if getattr(compiler, "_hyper_offload_plugin", None) is not None:
            raise ValueError("HyperOffload is already attached to this GraphCompiler")
        if getattr(compiler, "dynamic", False) or getattr(passes, "pp_enabled", False):
            raise ValueError("joint offload requires a static graph without pipeline parallelism")
        if any(getattr(passes, name, "off") != "off" for name in ("inductor_mode", "aclgraph_mode")):
            raise ValueError("joint offload requires an FX graph before Inductor or ACLGraph capture")
        if any(getattr(passes, name, None) for name in ("ac_swap_regions", "ac_selective_swap_regions")):
            raise ValueError("disable HyperParallel activation swapping before attaching HyperOffload")
        self.compiler = compiler
        self.offload = AutoOffloadPass(config)
        self.plan = None
        self._module = self._original = self._replacement = None
        compiler._hyper_offload_plugin = self
        # The public hook API has no remove handle. A closed plugin must not
        # be retained or run if attachment ends before the first lazy compile.
        ref = weakref.ref(self)

        def apply():
            plugin = ref()
            if plugin is not None and not plugin._closed:
                plugin._apply()

        try:
            if getattr(compiler, "is_compiled", False):
                self._apply()
            else:
                compiler.add_post_compile_hook(apply)
        except BaseException:
            self.close()
            raise

    def _apply(self) -> None:
        from torch import fx

        from hyper_offload.compilation.joint import plan_joint_graph

        module = self.compiler.joint_graph.graph_module
        if not isinstance(module, fx.GraphModule):
            raise TypeError("HyperOffload requires an executable FX GraphModule")
        replacement, plan = plan_joint_graph(module, self.offload)
        if replacement is not module.graph:
            original = module.graph
            try:
                module.graph = replacement
            except BaseException:
                module.graph = original
                raise
            self._module, self._original, self._replacement = module, original, replacement
        self.plan = plan

    def close(self) -> None:
        """Restore only this plugin's rewrite, not subsequent graph replacements."""
        if self._closed:
            return
        if self._module is not None and self._module.graph is self._replacement:
            self._module.graph = self._original
        if getattr(self.compiler, "_hyper_offload_plugin", None) is self:
            del self.compiler._hyper_offload_plugin
        self._module = self._original = self._replacement = None
        self._closed = True


def attach(trainer, config: OffloadConfig, *, session_factory=None) -> HyperParallelPlugin | GraphPlugin:
    """Use the trainer's eager context or the joint compiler's post-compile hook."""
    # The public trainers delegate the actual forward/backward loop to base.
    base = getattr(trainer, "base", None)
    owner = base if hasattr(base, "auto_offload_context") else trainer
    direct = hasattr(owner, "add_post_compile_hook") and hasattr(owner, "pass_config")
    compiler = getattr(owner, "graph_compiler", None)
    if session_factory is not None and (direct or compiler is not None):
        raise ValueError("session_factory only applies to eager training")
    if direct:
        return GraphPlugin(owner, config)
    if compiler is not None:
        _check_context(owner)
        return GraphPlugin(compiler, config)
    return HyperParallelPlugin(owner, config, session_factory)
