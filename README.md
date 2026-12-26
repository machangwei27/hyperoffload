# HyperOffload

> 第一版 / First version

[中文](#中文) | [English](#english)

## 中文

独立的 PyTorch 激活卸载组件，安装后的导入名为 `hyper_offload`。
核心运行时只依赖 PyTorch，可供 MindSpeed、HyperParallel 和自定义训练循环使用。
Ascend 环境还需安装与 PyTorch 匹配的 `torch_npu`，由调用方初始化设备。

## 安装

在本目录执行安装。已有合适 PyTorch 的训练环境可以保留其版本。

```bash
python -m pip install --no-deps -e .
```

支持 Python 3.10 及以上、PyTorch 2.7 及以上。FX 接口使用 PyTorch 内部编译 API，
升级 PyTorch 后需要运行编译路径回归。

## 公共接口

| 接口 | 用途 |
| --- | --- |
| `OffloadConfig` | 设备激活预算、Host 预算和规划器配置 |
| `OffloadSession` | dispatch eager 前向与反向作用域，首轮采集、后续按计划回放 |
| `SavedTensorSession` | native autograd 保存张量 hook，首步即可 Host 卸载 |
| `calibrate_bandwidth` | 当前设备的分方向、多包长 pinned-copy 探测 |
| `OffloadBackend` | `torch.compile` 的 AOTAutograd/FX 后端 |
| `AutoOffloadPass` | 接入调用方已有的 AOTAutograd 分区流程 |
| `skip_offload` | eager opaque 区域和编译图边界 |
| `integrations.mindspeed.install` | 接入 Megatron 完整前反向 schedule |
| `integrations.hyperparallel.attach` | 自动接入 trainer 的 eager 上下文或 GraphCompiler 联合图 |

eager 与 FX 共享 `OffloadConfig`、storage 生命周期 IR 和 Peak 规划器。
eager 从实际执行中采集 trace，FX 从静态图元数据建立 trace。
两种前端分别拥有执行器，传输和同步方式适配各自的执行环境。
提供 `transfer_profile=calibrate_bandwidth()` 时，Peak 规划使用小、中、大包实测时延
和计算间隔估算可隐藏的 D2H/H2D，并在显存约束内改变候选优先级。

## 普通训练循环

输入准备、梯度清理和优化器更新保留在 session 外。每个 session 内应包含完整的前向和反向。

```python
from hyper_offload import OffloadConfig, OffloadSession

session = OffloadSession(OffloadConfig(
    max_resident_activation_mb=256,
    max_offload_activation_mb=4096,
))
try:
    for inputs, labels in loader:
        optimizer.zero_grad(set_to_none=True)
        with session:
            loss = criterion(model(inputs), labels)
            loss.backward()
        optimizer.step()
finally:
    session.close()
```

当前 eager 路径需要 CUDA 或 Ascend NPU。首次采集使用同步计时，性能测量应排除该轮。

## Native Autograd Saved Tensors

当 dispatch warmup 会因大层激活 OOM、或大 opaque 区域遮挡保存值时，可试用
`SavedTensorSession`。它在首轮前反向前校准 pinned Host 传输，通过 PyTorch
`saved_tensors_hooks` 搬运满足条件的大型连续非叶张量；叶子参数、view 和小张量保持原位。
Host budget 限制保存副本，device budget 限制 speculative prefetch，不是整卡显存上限。
预取深度根据首轮 backward 消费间隔和实测 H2D 时延估计；不满足窗口时在 backward
按需回载。先观察搬运计数和数值，再比较稳态时间；预取命中率不等于隐藏的端到端耗时。

```python
from functools import partial
from hyper_offload import OffloadConfig, SavedTensorSession
from hyper_offload.integrations.hyperparallel import attach

factory = partial(SavedTensorSession, min_bytes=32 * 1024**2)
with attach(trainer, OffloadConfig(
    max_resident_activation_mb=128,
    max_offload_activation_mb=16384,
), session_factory=factory) as plugin:
    trainer.train()
    print(plugin.session.stats)
```

`MindSpeed` 的 `install` 也接受相同的 `session_factory` 参数。
在一个 session 中只支持单一 CUDA/NPU 设备。无搬运候选或带宽预算足够时，它不替代原生训练基线。

## MindSpeed

可在完成 MindSpeed 初始化、进入 Megatron 训练前显式安装适配器。
原框架内的 HyperOffload 开关保持关闭，避免重复安装。
上下文退出时恢复 factory 并释放所拥有的 session。

```python
from hyper_offload import OffloadConfig
from hyper_offload.integrations.mindspeed import install

with install(OffloadConfig(max_resident_activation_mb=256)):
    run_megatron_training()
```

`run_megatron_training` 表示调用方现有的训练入口。
默认适配目标为 `megatron.training.training.get_forward_backward_func`。
也可向 `install` 传入具有该 factory 的模块对象 `target`，或直接使用
`wrap_schedule(schedule, config)` 包装已有 schedule，并在结束后调用 wrapper 的 `close()`。
评估 `forward_only=True` 时绕过 session。FSDP2 第一次参数视图 materialize 保留一个 priming schedule。

也可用独立入口启动已有脚本，脚本路径之后的参数原样传给 Megatron：

```bash
torchrun --standalone --nproc-per-node=2 examples/mindspeed_train.py \
    --device-mb 256 --host-mb 4096 /path/to/pretrain_gpt.py "${megatron_args[@]}"
```

## HyperParallel

在 trainer 初始化完成后调用 `attach`，动态图和联合图使用相同的接入方式。
可直接传入 `TextTrainer`、`VLMTrainer` 或 `BaseTrainer`，前两者的上下文由 `trainer.base` 持有。
框架配置 `auto_offload.enable` 保持关闭，训练入口和优化器继续由 trainer 管理。

```python
from hyper_offload import OffloadConfig
from hyper_offload.integrations.hyperparallel import attach

with attach(trainer, OffloadConfig(max_resident_activation_mb=256)):
    trainer.train()
```

没有 GraphCompiler 时，插件在 `auto_offload_context` 中复用一个 eager session。
使用 `compile.enabled=true` 和 `compile.use_joint_graph=true` 时，插件通过
`add_post_compile_hook` 处理 FSDP 等框架 pass 执行后的联合 FX 图，不嵌套 eager session。
退出上下文后恢复原图。也可以直接传入编译器，包括已完成编译的实例：

```python
with attach(compiler, OffloadConfig(max_resident_activation_mb=256)) as plugin:
    loss, metrics = compiler.forward_backward(**inputs)
    print(plugin.plan.selected, plugin.plan.host_bytes)
```

联合图需要静态 shape、`autograd_backward` 标记和未封装的 FX 图。
当前不支持流水线并行、框架内置激活交换、联合图终端 Inductor 或 ACLGraph 捕获。
仅启用普通 `torch.compile` 时请使用下方的 `OffloadBackend`。
完整训练入口与双卡测试命令见 [BENCHMARK.md](BENCHMARK.md)。

## 编译训练

```python
import torch
from hyper_offload import OffloadBackend, OffloadConfig

backend = OffloadBackend(
    OffloadConfig(max_resident_activation_mb=256),
    compiler="aot_eager",
    min_offload_bytes=1024 * 1024,
)
model = torch.compile(model, backend=backend, dynamic=False)
```

`compiler="aot_eager"` 用于功能验证，省略 `compiler` 时使用 Inductor。
编译后的训练直接执行前反向，不能再包进 eager `OffloadSession`。
已有 AOTAutograd 后端可使用 `AutoOffloadPass(config, partition_fn=existing_partitioner)`，
由调用方保留原编译器和训练调度。
编译计划可通过 `backend.plans` 检查。

## 能力边界

- 本组件管理激活 storage。参数、梯度、优化器、通信 workspace 和 allocator 碎片仍占用额外显存。
- 配置中的 device budget 是受管激活的规划目标，整卡实际峰值需要单独测量。
- dispatch eager 的 warmup 与 replay 要求算子序列、shape、dtype 和相关 metadata 稳定。动态控制流可使用 opaque 区域，任意结构变化和自动重规划仍未支持。
- `SavedTensorSession` 是独立的按需路径，不使用 dispatch trace；当前限制连续、非叶、无 alias 的保存张量。
- FX 路径为实验能力，目前要求静态 shape 和 raw 传输。`skip_offload` 会形成 graph break，`fullgraph=True` 不能跨越该边界。
- SplitZip 为可选 Ascend 原生扩展，默认 raw 路径无需编译它。原生库可通过构造参数或 `HYPER_OFFLOAD_SPLITZIP_LIBRARY` 指定。
- 训练异常、关闭 session 或卸载插件时会保留原始训练异常。清理失败的 session 应丢弃。
- 同时在多个线程或多个框架中执行时，每条训练执行序列应使用独立 session。禁止 session 嵌套和重入。

## 验证

```bash
python -m pip install -e '.[test]'
python -m pytest
python examples/train.py --mode compile --device cpu
python -m pytest tests/system
python -m pytest tests/frameworks/test_hyperparallel.py
```

真实卡上的带宽对照、OOM 边界和完整命令见 [BENCHMARK.md](BENCHMARK.md)。

系统测试需要真实加速器。框架微步测试还需要安装 HyperParallel 和对应的训练依赖。
CPU 上的编译验证用于检查计划和数值行为。
独立包在双卡 18 层裁剪基准上相对全层重计算的步时减少 8.58%，并非所有训练的通用收益。
第三组对照、峰值显存和复现条件见 [BENCHMARK.md](BENCHMARK.md)。
代码来源及迁移差异见 [PROVENANCE.md](PROVENANCE.md)。

---

## English

HyperOffload is a standalone PyTorch activation offload component. The installed
package name is `hyper_offload`. Its core runtime depends on PyTorch and can be
used from MindSpeed, HyperParallel, or a custom training loop. Ascend users must
install a matching `torch_npu` build and initialize the device in the caller.

### Installation

```bash
python -m pip install --no-deps -e .
```

The first version supports Python 3.10+ and PyTorch 2.7+. CUDA and Ascend NPU
are supported by the eager runtime; CPU is useful for compile-path validation.

### Main APIs

| API | Purpose |
| --- | --- |
| `OffloadConfig` | Device activation budget, host budget, and planner options |
| `OffloadSession` | Eager dispatch warmup, trace capture, and planned replay |
| `SavedTensorSession` | Native autograd saved-tensor hooks with host offload |
| `calibrate_bandwidth` | Direction-aware pinned-copy calibration |
| `skip_offload` | Mark an eager opaque region or a compile graph boundary |
| `integrations.mindspeed.install` | Integrate with a Megatron/MindSpeed schedule |
| `integrations.hyperparallel.attach` | Integrate with an eager trainer or graph compiler |
| `OffloadBackend` | AOTAutograd/FX compile backend |

### Eager training

Keep input staging, gradient clearing, and optimizer updates outside the session.
Each session should contain a complete forward and backward pass.

```python
from hyper_offload import OffloadConfig, OffloadSession

session = OffloadSession(OffloadConfig(
    max_resident_activation_mb=256,
    max_offload_activation_mb=4096,
))
try:
    for inputs, labels in loader:
        optimizer.zero_grad(set_to_none=True)
        with session:
            loss = criterion(model(inputs), labels)
            loss.backward()
        optimizer.step()
finally:
    session.close()
```

The first eager pass captures a trace and builds a residency plan. Later passes
replay the plan. Eager replay requires stable operator structure, tensor metadata,
and relevant aliases. Dynamic regions can be wrapped with `skip_offload`.

### Saved tensors

Use `SavedTensorSession` when dispatch tracing is too expensive or a large opaque
region hides the native autograd saves. It moves eligible large, contiguous,
non-leaf tensors through `saved_tensors_hooks`, while leaf parameters, views, and
small tensors remain native. Host capacity limits snapshots and the device budget
limits speculative prefetch.

```python
from functools import partial
from hyper_offload import OffloadConfig, SavedTensorSession
from hyper_offload.integrations.hyperparallel import attach

factory = partial(SavedTensorSession, min_bytes=32 * 1024**2)
with attach(trainer, OffloadConfig(
    max_resident_activation_mb=128,
    max_offload_activation_mb=16384,
), session_factory=factory):
    trainer.train()
```

### Integrations

```python
from hyper_offload import OffloadConfig
from hyper_offload.integrations.mindspeed import install

with install(OffloadConfig(max_resident_activation_mb=256)):
    run_megatron_training()
```

```python
from hyper_offload import OffloadConfig
from hyper_offload.integrations.hyperparallel import attach

with attach(trainer, OffloadConfig(max_resident_activation_mb=256)):
    trainer.train()
```

MindSpeed's built-in HyperOffload switch should remain disabled when using this
external package, so the schedule is wrapped only once. HyperParallel can use the
same package for eager execution or its existing graph-compiler integration.

### Compile path

```python
import torch
from hyper_offload import OffloadBackend, OffloadConfig

backend = OffloadBackend(
    OffloadConfig(max_resident_activation_mb=256),
    compiler="aot_eager",
    min_offload_bytes=1024 * 1024,
)
model = torch.compile(model, backend=backend, dynamic=False)
```

The compile path is separate from eager `OffloadSession`; do not nest the two.
FX support is experimental and currently expects static shapes and raw transfers.

### Scope and validation

- HyperOffload manages activation storage only. Parameters, gradients, optimizer
  state, communication buffers, and allocator fragmentation remain external.
- The device budget is a planning target for managed activations, not a whole-card
  memory limit.
- `SavedTensorSession` is an independent demand-restore path and currently targets
  contiguous, non-leaf, non-alias saved tensors.
- SplitZip is an optional Ascend native extension; the default raw path needs no
  native build.
- Nested or re-entrant sessions are unsupported; use one session per execution
  sequence.

Run the test suite with:

```bash
python -m pip install -e '.[test]'
python -m pytest
```

See [BENCHMARK.md](BENCHMARK.md) for accelerator measurements, OOM boundaries,
and the full dual-device reproduction commands. Source provenance and migration
notes are documented in [PROVENANCE.md](PROVENANCE.md).
