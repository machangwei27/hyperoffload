# Copyright 2026 Huawei Technologies Co., Ltd
# SPDX-License-Identifier: Apache-2.0
"""Test installed imports with both training frameworks explicitly unavailable."""

import ast
from pathlib import Path
import subprocess
import sys
import textwrap


def test_installed_package_has_no_framework_runtime_dependency(tmp_path):
    program = textwrap.dedent('''
        import importlib.abc
        import sys

        class BlockFrameworks(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in {'mindspeed', 'hyper_parallel', 'megatron'}:
                    raise AssertionError('unexpected framework dependency ' + fullname)

        sys.meta_path.insert(0, BlockFrameworks())
        from hyper_offload import OffloadConfig, OffloadSession, skip_offload
        from hyper_offload.integrations.mindspeed import install, wrap_schedule
        from hyper_offload.integrations.hyperparallel import attach
        assert 'hyper_offload.compilation' not in sys.modules
        from hyper_offload import OffloadBackend, AutoOffloadPass
        from hyper_offload.tuning.measured_session import MeasuredOffloadSession
        assert OffloadConfig().max_offload_activation_mb > 0
        print('standalone import passed')
    ''')
    result = subprocess.run(
        [sys.executable, "-I", "-c", program], cwd=tmp_path, capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_core_contains_no_framework_imports():
    import hyper_offload

    root = Path(hyper_offload.__file__).parent
    for path in root.rglob("*.py"):
        if "integrations" in path.relative_to(root).parts:
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [entry.name for entry in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            assert not any(name.split(".")[0] in {"mindspeed", "hyper_parallel", "megatron"}
                           for name in names), path
