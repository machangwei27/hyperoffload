# HyperOffload 交接记录：DeepSeek-V3 61L 双卡

交接日期：2026-12-26，时间均为北京时间。新会话可直接使用 [交接口径](NEXT_CHAT.md)。

**目前未完成最终性能验收。** 已确认模型、显存曲线和原始配置的前向 OOM 边界。相对原始全重算基线，
插件曾有 **+19.55% 吞吐**，但两组都重算 61 层，差距主要与显存压力和分配等待有关。
用户要求先找出更强的无卸载基线，再判断插件还有多少稳定收益。不要把旧结果当成最终结论。

## 1. 接班先查正在运行的任务

2026-12-26 09:09:05 已启动用户级临时服务 `ds61-baseline-1226-0909.service`。
09:44:00 的 [队列快照](../hyperoffload-env/perf_runs/ds61/ds61_sweep_1226_0909/summary.json)
显示已选定物理卡 **4,5**。以下都是无卸载、全 61 层重算的初筛，不是最终 A/B 结果：

| 任务 | 分配器 | 截至交接时的结果 |
| --- | --- | --- |
| `screen0` | expandable | 通过。7 步去前 2 步，均值 **45.234 s/步**、**9,417 tokens/s**，峰值 **57.80 GiB**，插件 D2H/H2D 为 0/0。 |
| `screen1` | native | 关闭 expandable 后只完成 1 步。两个 rank 在第 2 步前向交叉熵 `vocab_parallel_logits.float()` 申请 14.63 GiB 时 OOM。该策略淘汰，不是少重算负对照。 |
| `screen2` | split256 | 两 rank 日志均已确认 `expandable_segments:False,max_split_size_mb:256`，结果待查。 |

在宿主机的当前用户下执行以下只读检查；后续示例沿用这些变量：

```bash
cd /data/disk1/machangwei/HyperOffload
export DS61_ROOT=/data/disk1/machangwei/hyperoffload-env/perf_runs/ds61
Q=ds61_sweep_1226_0909
UNIT=ds61-baseline-1226-0909.service
cat "$DS61_ROOT/$Q/summary.json"
systemctl --user status "$UNIT" --no-pager
journalctl --user -u "$UNIT" -n 30 --no-pager
npu-smi info
```

若状态为 `waiting_or_running`，从最后一个任务的 `name` 取后缀，如 `screen2`。
外层日志可区分等卡与已启动；训练细节在相邻的独立运行目录，不在队列目录里：

```bash
TAG=screen2
NAME=${Q}_${TAG}
RUN="$DS61_ROOT/run_$NAME"
tail -n 12 "$DS61_ROOT/$Q/$TAG.log"
cat "$RUN/experiment.json"
tail -n 12 "$RUN/profile_runs/$NAME"/rc*/train.log
```

| 状态 | 处理 |
| --- | --- |
| `waiting_or_running` | 已有任务就继续跟踪。启动器每 10 秒查空闲卡，首轮自动择同 NUMA 卡对，后续固定。等卡时可能还没有训练日志。 |
| `failed: ...` 或服务不在 | 临时服务不保证重启后存在。核对 summary 时间、journal、容器、训练日志和 `result.json`，先排除已完成、仍在训练、环境错误及资源争用。 |
| `boundary_changed` | 停止验收。逐个看 `skip1/skip2/skip61` 的堆栈，不能把少重算可跑、反向 OOM、未知失败当成前向 OOM。 |
| `complete` | 只代表脚本跑完。查 `selected`、`reference_ms`、`selected_ms`、`boundary_pass`、`paired_gains_pct`、`throughput_gain_pct` 及逐步数据，再决定是否补测或采集。 |

不要重复排队、抢占设备、清理历史结果或覆盖冻结包。该轮实际使用
`$DS61_ROOT/$Q/snapshot/{tools/ds61,src/hyper_offload}`，修改组件源码不会更新已启动的这轮。
确认没有活跃任务且确需重跑时，才从组件根目录用 `python3 -B tools/ds61/sweep.py <新的唯一名称>`。
脚本按新目录创建，不会断点续跑；如只需补个别 case，按 [双卡操作说明](tools/ds61/README.md) 单独跑。

## 2. 目标和验收条件

- 组件独立于 MindSpeed，以 `import hyper_offload` 接入 MindSpeed 或 HyperParallel。动静态共用配置和规划能力，不把插件再塞回框架。
- 之后性能实验只跑 **两张 Ascend 910B3**。只用这一个 DeepSeek-V3 配置裁剪网络，随机初始化，无需下载权重。不能删层、改模型实现、替换算子、制造额外显存占用或人为限制 HBM。
- 无卸载时，全 61 层重算应稳定完成；少重算 1 层、2 层及完全关闭重算均须在**前向** OOM。前向逐层积累，主峰位于前向末尾与反向交界，优化器有独立较小峰。仅看最大值或反向 OOM 均不够。
- 同一对物理卡、同一工作量、同一训练与内存管理设置，正式 A/B 只允许重算与卸载策略不同。先固定全重算，分离卸载效果；如再减少重算，另列层数和结果，不能混合归因。
- 验收是相对**调优后稳定可跑的无卸载方案**有明确、可重复的端到端吞吐收益。用户没有指定固定百分比。显存节约、预取命中、单轮加速或脚本返回成功都不能单独验收。
- 若新的配置使少重算也能跑，先报告边界变化，测最快可行的无卸载策略；如需调整负载，只改配置，重新验证曲线、边界并请用户确认。不要悄悄换基线。

## 3. 固定负载与复现入口

工作区根目录 `/data/disk1/machangwei`，组件目录名大小写为 `HyperOffload`。
用户批准的 [单卡 v1](../hyperoffload-env/baselines/DeepSeek-V3-61L-baseline-v1/README.md)
及 [配置](../hyperoffload-env/baselines/DeepSeek-V3-61L-baseline-v1/baseline.yaml) 是来源，MBS=43，
保留不动，不能直接拿单卡数字做双卡对照。双卡用 `$DS61_ROOT` 内已解包的冻结工作树，
不是工作区顶层可能有本地改动的 MindSpeed/Megatron-LM。每次 [run.sh](tools/ds61/run.sh)
先执行 `bash baseline.sh verify`，再建立独立工作目录。

| 项目 | 双卡配置 |
| --- | --- |
| 模型 | Megatron-Core GPTModel + MindSpeed，61 层 MLA，前 3 Dense、后 58 MoE，1,535,880,064 参数 |
| 宽度 | hidden 896，FFN 2304，16 heads，词表 18432；32 路由专家、Top-8、8 组取 4、共享专家 1 |
| 训练 | seq 4096，MBS 52，GBS 104，425,984 tokens/步；MockGPTDataset，随机权重，seed 42，BF16，Adam，LR 1e-4 |
| 并行 | HCCL，FSDP2 分片 2，reshard_after_forward=true，每 rank 767,940,032 参数；TP/PP/CP/EP 均为 1；无参数或优化器 CPU 卸载 |
| 重算 | 按 TransformerLayer 做非重入 checkpoint，默认 61 层。`--skip N` 是前 N 层**不重算**，不是削掉 N 层 |
| 环境 | 910B3，aarch64，CANN 9.1.0，Python 3.12，PyTorch 2.7.1，torch_npu 2.7.1.post8；镜像与依赖见冻结说明 |

双卡相对单卡只调整了分片和批量。双卡 MBS 43 压力偏小，55 全重算也会 OOM，故使用 52。
对具体运行以 `run_<name>/experiment.json` 和 `profile_runs/<name>/rc<count>/{args.json,fsdp.yaml,train.log,result.json}` 为准。
有效参数看两 rank 的实际日志，不要只看外层 Docker 环境变量或文件名。

## 4. 已有实测及其边界

旧计时结果已用 [compare.py](tools/ds61/compare.py) 复核。每次独立进程 7 步，去掉前 2 步，
取 Megatron 含 barrier 的完整步时，包含前反向、同步和优化器。每组合计 10 个稳态样本。

| 物理卡、顺序 | A：无卸载 | B：插件 inputs | A → B 秒/步 | 吞吐变化 |
| --- | --- | --- | --- | ---: |
| 4,5，先 A | run_D52A | run_D52B45 | 46.086 → 38.542 | +19.57% |
| 2,3，先 B | run_D52A23 | run_D52B | 45.971 → 38.459 | +19.53% |
| 合并 | 9,255 tokens/s | 11,064 tokens/s | 46.028 → 38.501 | +19.55% |

步时下降 **16.35%**，与吞吐提升分母不同。A 稳态 42.042 至 49.147 秒，B 为 38.327 至 38.594 秒。
首步 loss 和梯度范数在打印精度下一致，后续不完全相同；通过权重更新检查，无跳步或 NaN。短程性能实验不能证明收敛等价。

原始无卸载负对照：`run_D52skip1`、`run_D52skip2` 分别重算 60、59 层，第 1 步前向交叉熵申请
14.625 GiB 时 OOM；`run_D52none45` 全关重算，第 1 步 MLA 前向 `npu_fusion_attention` 申请 3.32 GiB 时 OOM。
这只证明原始分配器策略下的边界，切换策略后必须再测。

旧 Profile 单独采集，`run_D52profA` 用卡 4,5，`run_D52profB` 用卡 2,3。每组 3 步采第 2 步，
两 rank 的 PTA allocated：步初/末均 16.22 GiB，前向交叉熵主峰 **57.80 → 36.12 GiB**，
完整优化器区间峰值均 **17.64 GiB**。不是 reserved 或整卡 HBM。原生解析提示 4216 条不完整内存记录，
数据库 quick_check 通过，主峰与非采集 allocator 一致；不能据此推断每个张量的完整生命周期。
旧 Profile 用于解释现象，不拿跨卡对的采集时间算吞吐。

### 为什么未减少重算也能提速

两组均启用 `PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`、`empty_unused_memory_level=0`。
都保留 61 个 checkpoint，没有选择性缓存。历史 Profile 中 attention、GMM 和 topk 的前向与重算次数相符。
旧 A/B 衡量的是插件接入、输入适配、卸载和预取的**整体效果**，没有隔离纯 DMA 或带宽建模的独立收益。

- 旧 Profile 两 rank 的 mallocPhysical 次数由 2182/3474 降至 350/350，freePhysical 从 2084/3352 降至 0/0。设备计算总时长都约 37 秒，差距约 0.2 秒。分配等待和同步空闲减少是当前主要解释。
- 交叉熵前 BF16 logits 转 FP32，形状 `[4096,52,18432]`，单次申请 14.625 GiB。对应空隙约从 1988/1836 ms 降到 242/273 ms，伴随分配和映射调用。这是交界峰会突然抬高的原因之一。
- B 仍有约 428/441 ms 的计算流空隙，位于第 59 层 RMSNorm 后、router 前。该区间未见相应大额分配或设备工作，Host 下发存在间隔。A 靠近第 61 层也有相似现象。Python GC、Host 调度、采集扰动均待验证，不能直接归因于 H2D。优化器侧另有约 150 ms 间隔。
- 后续用相同策略的非采集计时和局部 Host 时间戳做对照，核对 GC、Host 下发、stream wait、拷贝完成与分配 API 的时间关系。需要时补双卡“相同 checkpoint 适配、禁用实际搬运”消融；现有 `run_no_copy` 是单卡，不能替代。

## 5. 插件、带宽与传输统计

见 [公共接口](README.md)、[来源](PROVENANCE.md) 和 [实测记录](BENCHMARK.md)。
`LiangZhibo_hyperofflaod`、`1215_torchcompile` 是历史参考。早期约 8% 的结果来自不同负载，
其中无重算、无卸载反而更快，不能挪作 DS61 收益。HyperParallel eager 和联合图有小模型接入及数值验证，
不等于 DS61 在两框架、动静态上均已获得性能收益。

- 常规 eager dispatch 与 FX 路径共享配置、生命周期表示和 Peak 规划器；DS61 本轮走的是 MindSpeed eager 的 [SavedTensorSession](src/hyper_offload/api/saved.py)，不是通用 Peak 排序路径。它可在第一次前向就卸载，避免先跑一遍可能 OOM 的原模型。
- A 为 `--mode plain`，未安装运行时 hook；B 为 `--mode inputs --host-gib 24 --min-mib 340 --prefetch-mib 1024`。通过 [MindSpeed 适配器](src/hyper_offload/integrations/mindspeed.py) 和 [checkpoint 适配器](src/hyper_offload/integrations/checkpoint.py) 使 hidden_states 对 saved tensor hooks 可见，实际调用层时恢复关键字传参。未改网络数学定义。另一框架入口见 [HyperParallel 适配器](src/hyper_offload/integrations/hyperparallel.py)。
- [训练入口](tools/ds61/smoke.py) 在每个 rank 首次进入时用 [带宽探测](src/hyper_offload/runtime/bandwidth.py) 试传 pinned Host 双向 4、32、364、688 MiB。例：旧 D52B45 rank 0 的 364 MiB 包 D2H/H2D 约 16.32/16.52 ms。各次看自己的 `PROBE`，不要硬编码带宽。
- DS61 的 D2H 候选主要由张量条件、大小门槛和 Host 预算决定。首轮按需加载并记录消费顺序和间隔；稳态预取深度按 H2D 估时除以消费间隔中位数向上取整，再受设备预取预算约束。1024 MiB 不是整卡显存上限。尚未证明只靠探测或预取就有显著增益。

**只统计 HyperOffload 实际提交的激活拷贝。** 历史 A 每卡每步 0/0；B 为 61 个 checkpoint 输入和
1 个末尾 RMSNorm 保存值，每卡每步 D2H/H2D 各 62 次，每包 364 MiB，每方向 23,664,263,168 字节，
双卡每步各 124 次。稳态 61 次预取命中是已加载包的消费，不能再加到 H2D。
排除带宽试传、训练输入上卡、MoE 路由元数据和其他框架拷贝，不能统计整个进程的 memcpy。

旧日志和 Profile 只能按形状、节点数和字节数交叉核对，缺包编号，工具输出 `null` 不代表 0。
新版日志 `HyperOffload.transfer` 按 rank、step 校验次数、字节、漏加载和重复加载；
`compare.py` 的汇总为**双卡全步含预热**。新版 Profile 用 `HyperOffload::D2H/H2D step=... packet=...`
在同一 rank 内逐包配对；新采集 B 必须有非空标记，每个包一出一入。旧包不能事后证明逐包身份。

## 6. 正在做的基线筛选和后续交付

1. [sweep.py](tools/ds61/sweep.py) 先跑无插件的 expandable、native、split256、split1024、segment64、page1g、expandable + 每 5 步手动 GC。若最快策略名不是 expandable，再试它与 GC 的组合。精确环境值见 [launch.py](tools/ds61/launch.py)。冻结启动器有默认覆盖，外部 [train.sh](tools/ds61/train.sh) 在 torchrun 前设置；两 rank 均须有正确的 `DS61.allocator`，有回退或失败则不参与排名。
2. 前两名和原始配置去重复测，反序运行。候选两轮都比原始快，且合并平均步时下降 **超过 2%** 才替换原始配置。这个数是筛选策略，不是用户验收阈值。检查所有候选的波动，必要时增加稳态样本。
3. 对选中项做三组前向 OOM 负对照。通过后同卡、同分配器、同 GC 跑独立 A1/B1/B2/A2。检查每对收益、汇总、方差、权重更新、数值和搬运配对。吞吐为 `425984 / 平均秒数`，相对收益为 `A平均步时 / B平均步时 - 1`。若结果接近噪声或变负，明确报告，不能回退挑选较慢的 A。
4. 若强基线下收益不明显，先定位剩余空隙，再用卸载释放的余量尝试减少重算。另跑匹配的无卸载对照，区分少重算、搬运与显存管理的贡献。现有 `compare.py` 只读取 `rc61`，不能直接拿来验证不同重算层数。
5. 只有收益稳定后才另起两组同卡 Profile。按 [采集命令](tools/ds61/README.md#原生采集) 给两组都显式传入选中的 `--allocator` 和 `--gc-interval`，用新的运行名；核实两 rank 的主峰、尾峰、原生文件和 [逐包校验](tools/ds61/check_profile.py)。队列本身不采集、不发布。仅将两组双 rank 的原生 Profile 放进新包，说明和摘要留在组件内，不覆盖旧包。

队列完成后可独立复核两对（第二对仍按 A、B 顺序传给工具）：

```bash
python3 -B tools/ds61/compare.py "$DS61_ROOT/run_${Q}_a1" "$DS61_ROOT/run_${Q}_b1"
python3 -B tools/ds61/compare.py "$DS61_ROOT/run_${Q}_a2" "$DS61_ROOT/run_${Q}_b2"
```

交接时 [xftp 目录](../xftp/) 实查只有历史双卡包
`DeepSeek-V3-61L-2NPU-MBS52-HyperOffload-profiles.tar.gz`，
SHA-256：`0c84c1abab6e83ca0aa93510d81fb7093ece1928a9cab4d735916e15dfdcd773`。
单卡冻结目录仍在，勿假定早期两个单卡归档仍在 xftp，也不要自行清理或补发。
