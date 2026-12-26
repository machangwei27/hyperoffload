# 独立插件实测，2026-12-25

## DeepSeek-V3 61L 双卡验收

从[单卡冻结快照](../hyperoffload-env/baselines/DeepSeek-V3-61L-baseline-v1/README.md)派生，
未改模型实现或结构。保留 61 层 MLA、3 Dense + 58 MoE、1,535,880,064 参数、序列 4096、
随机权重和 mock 数据。双卡 910B3、FSDP2 分片 2、MBS=52、GBS=104，两组均重算全部 61 层。
每个 rank 有 767,940,032 个本地参数，HCCL 同步。原单卡 MBS=43 的包保留不变。

| 物理卡及运行顺序 | 基线秒/步 | 插件秒/步 | 步时下降 | 吞吐提升 |
| --- | ---: | ---: | ---: | ---: |
| 4,5 基线先跑 | 46.086 | 38.542 | 16.37% | 19.57% |
| 2,3 插件先跑 | 45.971 | 38.459 | 16.34% | 19.53% |
| 两轮合计 | 46.028 | 38.501 | 16.35% | 19.55% |

每轮每组独立进程 7 步，排除前 2 步，使用含 barrier 的端到端步时。合计各 10 个样本，
每步 425,984 tokens，双卡吞吐从 9,255 到 11,064 tokens/s。基线稳态范围
42.042–49.147 秒，插件 38.327–38.594 秒。首步 loss 和梯度范数在日志精度下一致，
后续步有数值差异；均无跳步或 NaN，均通过权重更新检查。这是短程性能结果，不是收敛证明。

只统计 HyperOffload 激活传输，基线每卡每步 0 次卸载、0 次加载，插件组各 62 次
（双卡各 124 次）。每次 364 MiB，首步试传不计入，稳态预取命中 61 次不重复计数。
原生 Profile 第 2 步的两个 rank 均有 61 个 checkpoint 输入和 1 个末尾 RMSNorm
保存值卸载，反向加载同形状的 62 个 BF16 张量，和插件每方向 23,664,263,168 字节一致。
旧采集没有包编号，以上是总数和字节数交叉核对，并非逐包身份验证。
框架自身的 58 层 MoE 路由计数回传（前向、重算各一次）和 4 个训练输入上卡均排除。
比较的是卸载和预取的整体效果，不是带宽探测或预取单独带来的加速。未减少重算层数。
无卸载少重算前 1 或 2 层均在第 1 步前向交叉熵申请 14.63 GiB 时 OOM；
完全关闭重算第 1 步在 MLA 前向的 npu_fusion_attention 申请 3.32 GiB 时 OOM。

另起进程采集第 2 步，两 rank 的 PTA allocated 一致。基线与插件的前向交叉熵主峰分别为
57.80 和 36.12 GiB，完整优化器峰均为 17.64 GiB，步初和步末均为 16.22 GiB。
解析器提示 4216 条内存记录不完整，和冻结单卡采集相同；四个 rank 数据库均通过
SQLite quick_check，时间线主峰与非采集运行 allocator 峰值吻合。

[复现和校验](tools/ds61/README.md)；实测目录位于 `hyperoffload-env/perf_runs/ds61`：
`run_D52A` 对 `run_D52B45`，`run_D52A23` 对 `run_D52B`；负对照为
`run_D52skip1`、`run_D52skip2`、`run_D52none45`，采集为 `run_D52profA`、`run_D52profB`。
原生包 `xftp/DeepSeek-V3-61L-2NPU-MBS52-HyperOffload-profiles.tar.gz`，
SHA256 `0c84c1abab6e83ca0aa93510d81fb7093ece1928a9cab4d735916e15dfdcd773`。

## 其他负载的历史实验

环境：Ascend 910B3、CANN 9.1.0、PyTorch 2.7.1、torch_npu 2.7.1.post8、Python 3.12。
命令在已安装独立包的环境中从组件根目录执行。使用空闲设备，确保进程可见的两张卡一致。

## 18 层稀疏 MoE

双卡 4、5，BF16，AdamW。固定 attention index_topk=2048，序列长 2048。
沿用原裁剪脚本的 attention 和 MoE opaque 边界。每组独立启动，预热 1 步、测量 3 步。
每步包含前反向、优化器更新和设备同步，不含清梯度；先对两个 rank 逐步取最大值，再计算均值。
峰值是整个进程（含预热）的 NPU allocator 最大 allocated，取两卡较大值，并非整卡 HBM 占用。

| 配置 | 逐步最大值 (s) | 平均 (s) | rank 0 平均 (s) | 峰值 (MiB) |
| --- | --- | ---: | ---: | ---: |
| 全部 18 层重计算 | 20.71960, 20.71997, 20.72022 | 20.71993 | 20.70095 | 3300.33 |
| 无重计算，插件预算 128 MiB | 18.97510, 18.92802, 18.92641 | 18.94318 | 18.89845 | 41729.24 |
| 无重计算，关闭插件 | 18.28216, 18.28898, 18.28763 | 18.28626 | 18.28626 | 41752.71 |

- 相比全层重计算，插件组步时减少 8.58%，等工作量吞吐增加 9.38%，但峰值增加约 37.5 GiB。
- 相比不重计算且不开插件，插件组步时增加 3.59%，峰值仅减少 23.47 MiB（0.056%）。
  三组均未 OOM。本配置显存充足时，直接关闭重计算和卸载最快。
- 另跑 1 次预热和 1 次回放验证搬运：rank 0 计划中 D2H 和 H2D 各 35 次，Host 池分配
  28,524,544 字节。该次结果不并入计时，分配量也不等于传输总量。
- 单卡 2 的辅助对照按表中顺序分别为 20.687、18.851、18.285 s，结论与双卡一致。

历史记录未列全 heads 和 FFN 等参数，本次显式固定为 4 和 512。原脚本仅对峰值做跨 rank
规约，步时输出的是 rank 0；本次另列按步取最大值的口径。该基准用 HCCL 初始化和汇总，但每个
rank 单独训练相同的小模型，训练步内没有数据并行梯度同步。它用于复核历史趋势，不能外推到
实际分布式训练吞吐、自然 OOM 边界或生产 MoE 的动态路由性能。

```bash
bench=(torchrun --standalone --nproc-per-node=2 tools/hyper_offload/deepseek_dsa_benchmark.py
       --layers 18 --hidden 256 --heads 4 --ffn 512 --experts 8 --router-topk 2
       --seq 2048 --batch 1 --vocab 4096 --steps 4 --warmup-steps 1)
"${bench[@]}" --checkpoint-layers 18
"${bench[@]}" --checkpoint-layers 0 --hyper-offload --device-mb 128
"${bench[@]}" --checkpoint-layers 0
```

## HyperParallel FSDP

使用 `1215_torchcompile` 的 `tests/torch/compile/models/fsdp.yaml`、合成数据和原生
`TextTrainer.train()`，在 2、3 号卡完成 4 步。每种模式独立比较开启和关闭插件，逐步打印的
loss 与梯度范数在各自模式内一致，不要求两种模式彼此一致。联合图两个 rank 各选中 46 个值，
计划 Host 用量 4,465,669 字节；动态图两个 rank 均进入 replay。

| 模式 | 4 步 loss（开关插件相同，按日志精度） | 4 步 grad norm |
| --- | --- | --- |
| eager | 6.42171, 6.46530, 6.40089, 6.43276 | 2.03680, 2.02963, 2.02747, 2.03219 |
| 联合图 | 6.42171, 6.46484, 6.40176, 6.43477 | 1.44026, 1.43744, 1.43411, 1.43576 |

零预算用于强制触发搬运。小模型两种模式均有明显额外开销，这组实验只验证接入和数值。
以下命令依赖参考仓库及其训练依赖，`HP` 指向仓库根目录。

```bash
export HP=/data/disk1/machangwei/1215_torchcompile
export PYTHONPATH="$HP:$HP/tests/torch/compile:${PYTHONPATH:-}"
run=(torchrun --standalone --nproc-per-node=2 examples/hyperparallel_train.py)
cfg=("$HP/tests/torch/compile/models/fsdp.yaml" --training.train_iters=4
     --fsdp_config.dp_shard_size=2 --training.global_batch_size=2
     --model.vocab_size=512 --dataset.vocab_size=512 --activation_checkpoint.mode=off)
eager=(--compile.enabled=false --compile.use_joint_graph=false)
"${run[@]}" --baseline "${cfg[@]}"
"${run[@]}" --device-mb 0 --host-mb 512 "${cfg[@]}"
"${run[@]}" --baseline "${cfg[@]}" "${eager[@]}"
"${run[@]}" --device-mb 0 --host-mb 512 "${cfg[@]}" "${eager[@]}"
```

## 带宽校准与自然显存边界

单独试传在 910B3 上测到约 64 KiB D2H/H2D 1.9/1.9 GiB/s，
32 MiB D2H/H2D 14.4/13.7 GiB/s。曲线用来估算每个包的传输时延，而不是把大包带宽
线性外推到所有 tensor。带宽预算、已测计算间隔和候选包长参与 Peak planner 的排序和
prefetch window；当降低优先级会破坏 device budget 时，规划器仍会卸载以满足内存目标。

`SavedTensorSession` 是新增的实验路径：原 dispatch trace 在 opaque 注意力块内看不到
原生 autograd 保存值，且 warmup 必须先跑一次原始模型；逼近 HBM 上限时 warmup 本身就 OOM。
saved tensor hook 在第一次 forward 保存时即排队 D2H，并在 backward 首次请求时按需 H2D。
首轮不做预取，先收集反向消费间隔，再于 steady-state 依据 H2D profile 做受 device budget
限制的 speculative prefetch。它不重计算，也不把参数或可见输出卸载。

910B3 双卡，固定 18 层、seq=2048、hidden=256、8 experts、index_topk=2048 的裁剪模型：

| 配置 | 慢 rank 步时 | allocator 峰值 |
| --- | ---: | ---: |
| 全层重计算 | 20.720 s | 3300 MiB |
| 无重计算、dispatch HyperOffload | 18.943 s | 41729 MiB |
| 无重计算、无卸载 | 18.286 s | 41753 MiB |

该模型未触及显存边界，确认无重计算+无卸载最快，dispatch 插件没有有效显存收益。

更大的 30/36 层裁剪模型每步峰值接近 61 GiB，形成自然 OOM 边界：

| 模型 | 配置 | 结果 | 慢 rank 平均步时 | 峰值 allocated |
| --- | --- | --- | ---: | ---: |
| 30 层 | 无重计算、无卸载 | OOM，forward 请求 450 MiB | - | 61251 MiB |
| 30 层 | 重计算 3 层 | OOM，forward 请求 450 MiB | - | 61256 MiB |
| 30 层 | 重计算 4 层 | 通过 | 30.998 s | 60047 MiB |
| 30 层 | SavedTensorSession，无重计算，Host 14 GiB/rank | 通过 | 30.867 s | 54984 MiB |
| 36 层 | 重计算 9 层 | OOM，forward 请求 450 MiB | - | 61289 MiB |
| 36 层 | 重计算 10 层 | 通过 | 37.910 s | 60137 MiB |
| 36 层 | SavedTensorSession，无重计算，Host 28 GiB/rank | 通过 | 36.855 s | 54530 MiB |

30 层下 prefetch on/off 慢 rank 均值为 30.867/30.928 s；447 个 on-path 命中，
off-path 命中 0。约 0.2% 差异小于当前三步样本的测量波动，不能认定预取提速。
36 层三步复测显示 saved tensor hook 比刚好能跑完的重计算基线快约 2.8%、
峰值少约 5.5 GiB。数据仅为三步、单次 run，当前只把“在 OOM 边界更省显存且成功运行”
视为已验证；稳定提速、不同包大小及长稳态传输仍需要重复实验。

不同配置下建议明确指定方法，避免把两种策略误认为同一 planner：

```bash
# Dispatch warmup/replay path
torchrun --standalone --nproc-per-node=2 tools/hyper_offload/deepseek_dsa_benchmark.py \
  --layers 30 --hidden 256 --heads 4 --ffn 512 --experts 8 --router-topk 2 \
  --seq 2048 --steps 4 --warmup-steps 1 --checkpoint-layers 0 \
  --hyper-offload --device-mb 128 --host-mb 14336

# Native saved-tensor path: first pass can offload before an OOM warmup
torchrun --standalone --nproc-per-node=2 tools/hyper_offload/deepseek_dsa_benchmark.py \
  --layers 30 --hidden 256 --heads 4 --ffn 512 --experts 8 --router-topk 2 \
  --seq 2048 --steps 4 --warmup-steps 1 --checkpoint-layers 0 \
  --saved-tensors --min-packet-mb 32 --device-mb 128 --host-mb 14336
```
