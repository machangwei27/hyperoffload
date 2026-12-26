# 来源与拆分

本目录于 2026-12-25 从同工作区参考实现拆分，采用 Apache-2.0，保留已有版权声明。

| 内容 | 来源 | 来源状态 |
| --- | --- | --- |
| eager API、执行器、IR、规划器、运行时、调优和压缩 | `MindSpeed/mindspeed/core/memory` | `hyperofflaod` 分支基于 `d139a696` 的未提交工作树 |
| eager 单元与系统测试 | `MindSpeed/tests_extend` | 同上 |
| FX 分区、图适配、传输、自身测试及 retirement | `1215_torchcompile/hyper_parallel/auto_parallel/auto_offload` | `RenameHyperoffload` 分支 `8c44972a` |
| 完整功能参考 | `LiangZhibo_hyperofflaod` | `hyperoffload` 分支 `11b3ef7f` |
| 18 层裁剪性能基准 | `MindSpeed/tools/hyper_offload/deepseek_dsa_benchmark.py` | 改为独立导入，增加逐步跨 rank 规约、配置与搬运记录 |

## 迁移调整

- 所有核心路径调整为 `hyper_offload`，没有运行时依赖或源码目录路径回退。
- eager 和 FX 默认使用同一个 Peak 规划器，保留显式选择 Greedy 的接口。
- FX 采用当前 eager 的生命周期建模实现，并在 lowering 时校验跨图搬运边界。
- 自定义传输算子使用 `hyper_offload` namespace，可与框架内现有 `auto_offload` 算子共存。
- 合并 eager opaque 与编译排除语义，保留 checkpoint 的 backward-input 选项。
- 框架接入改为显式安装和显式配置，移除对 MindSpeed Feature Manager 的依赖。
- HyperParallel 的联合图由编译后钩子接入，按 `autograd_backward` 标记建立临时前反向图，对其运行同一 FX 规划和搬运流程，再合并为一个可执行图。插件退出时恢复原图。
- 增加 session 关闭、Host 池缓存释放和插件上下文恢复。
- 调优测试依赖的旧 Qwen 提案实现保留在 `tests/fixtures`，该测试资源不作为公共 API。
- SplitZip 原生来源见其 [供应商记录](src/hyper_offload/compression/native/vendor/PROVENANCE.md)。

## 历史性能口径

原 MindSpeed 的 `docs/zh/features/hyper-offload-validation.md` 给出了 18 层稀疏 MoE 裁剪基准的步时
20.703 s 与 18.916 s，步时减少 8.63%。同一数据换算的吞吐增长约为 9.45%。
这组数据来自原实现，独立组件没有继承其已验证性能结论。
当时显存分别为 3300 MiB 与 41733 MiB，该结果不能证明卸载降低了该配置的总显存峰值。

## 独立包验证（2026-12-25）

- CPU：PyTorch 2.12.1 默认测试集 888 项通过，包括 Inductor、独立导入与适配器用例。
- Ascend 910B3、PyTorch 2.7.1：系统测试 110 项通过，11 项可选原生扩展测试跳过。
  独立训练示例的 eager 与 `aot_eager` 各运行 3 步，loss、梯度和更新后权重均与基线一致。
- MindSpeed + Megatron-LM core_v0.12.1：用 `examples/mindspeed_train.py` 包装现有 GPT smoke 入口。
  两卡 FSDP2、2 层、hidden=256、seq=128、device budget=0 MiB、Host=512 MiB，训练 4 步。
  两个 rank 均进入 replay，均通过权重更新检查，零跳步、零 NaN。零预算用于触发搬运，不是性能配置。
- HyperParallel：以 `1215_torchcompile` 的真实 `BaseTrainer.forward_backward_step` 运行 3 个 NPU 微步，
  从 `TextTrainer` 挂载，loss 与梯度对齐，验证 Host 池有分配且退出后恢复上下文。
  另验证了编译前和编译后挂载、联合图的 loss 和额外指标、累积梯度、搬运算子及恢复后的执行。
- HyperParallel 双卡 FSDP：`TextTrainer` 的 eager 和联合图各跑了开启和关闭插件两组完整训练，
  各组 4 步，按模式对照日志中的 loss 和梯度范数一致。详见 [独立包复测](BENCHMARK.md)。

## 带宽与显存边界试验（2026-12-25）

- NPU 试传为独立探针的五次样本中位数。910B3 上 64 KiB 包约 1.9 GiB/s；
  32 MiB 包 D2H/H2D 约 14.4/13.7 GiB/s。已加入多档包长曲线，带宽 profile 可用于
  eager/FX 的传输窗口和候选评分。单次校准开销单独计时，不混入稳态训练。
- 30 层裁剪：零重计算和重计算 3 层 OOM，重计算 4 层通过，慢 rank 平均
  30.998 s、峰值 60047 MiB。SavedTensorSession 在零重计算下通过，
  30.867 s、54984 MiB；每 rank 往返 15,032,385,536 字节，Host 池 15,032,385,536 字节。
  该速度差小于测量波动，但可在该边界节省约 5 GiB 峰值显存。
- 36 层裁剪：重计算 9 层 OOM，重计算 10 层通过，慢 rank 平均 37.910 s、
  峰值 60137 MiB。SavedTensorSession 零重计算通过，36.855 s、54530 MiB；
  每 rank D2H/H2D 各 30,064,771,072 字节，Host 池 30,064,771,072 字节。
  三个稳态步复测提示约 2.8% 提速，需更多重复和较长测量确认。
- 预取对照：关闭 warmup 预取后，30 层零重计算同样搬运，prefetch on/off 慢 rank 均值
  30.867/30.928 s，on/off 命中为 447/0。差异约 0.2%，小于测量波动，不能声称有效提速。
  prefetch 是按测得消费间隔估计的受限调度，不宣称命中等于隐藏 latency。
- 新增 `tests/unit/test_calibrated_offload.py` 和 `tests/system/test_saved.py`；
  双卡 NPU 框架测试在 MindSpeed 与 HyperParallel eager 路径确认 loss/梯度对齐。

尚需在长稳态和多个真实模型上复测、观察 pinned memory 压力与动态执行；
这些裁剪模型没有训练步内的数据并行梯度同步，不能外推生产吞吐。
