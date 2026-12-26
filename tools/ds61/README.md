# DeepSeek-V3 61L 双卡对照

使用已冻结的 `DeepSeek-V3-61L-baseline-v1` 解包目录，目录内应有
`baseline.sh`、`runner/`、`Megatron-LM/`、`MindSpeed/` 和 `SHA256SUMS`。
镜像和 Ascend 环境要求见基线包的 README。以下命令在 HyperOffload 根目录执行。
每个运行名只能用一次，结果位于 `$DS61_ROOT/run_<name>/profile_runs/<name>/rc<层数>/`。

```bash
export DS61_ROOT=/data/disk1/machangwei/hyperoffload-env/perf_runs/ds61
bash tools/ds61/run.sh 4,5 base45 --mode plain --mbs 52 --steps 7
bash tools/ds61/run.sh 4,5 off45 --mode inputs --mbs 52 --steps 7 --host-gib 24 --min-mib 340
python3 tools/ds61/compare.py "$DS61_ROOT/run_base45" "$DS61_ROOT/run_off45"
```

在同一对设备上比较，换一对设备时交换先后顺序。对照脚本核对训练参数、分片策略、
两卡权重更新和传输记录，排除诊断、采集及 OOM 的运行。Megatron 的
`interval-time.elapsed(barrier=True)` 包含前向、反向、梯度同步和优化器更新。
每次排除前 2 步，吞吐用 104 × 4096 除以稳态平均秒数，峰值取两卡整个运行中
较大的 allocator allocated 值。不要将设备 HBM 使用量或 reserved 值混入这个指标。

原模型为 3 层 Dense + 58 层 MoE，61 层均为 MLA。双卡只改 FSDP2 分片为
2、每卡批量为 52、全局批量为 104。两组都保留全部 61 个非重入 checkpoint，
不用选择性缓存。插件将 checkpoint 的 `hidden_states` 参数暴露给 PyTorch
saved tensor hooks，调用真实层时仍用关键字参数。每卡独立试传 4、32、364、
688 MiB，随后用 H2D 耗时和实测反向消费间隔确定预取深度。主机预算为每卡
24 GiB，设备预取预算为每卡 1024 MiB。没有修改模型、替换算子或卸载优化器。

## 双卡基线筛选

在组件根目录执行 `python3 -B tools/ds61/sweep.py <唯一实验名>`。自动等待第一对空闲的
同 NUMA 设备，之后固定这对卡串行执行。工作目录为 `$DS61_ROOT/<唯一实验名>/`，
包括启动时的插件和脚本快照、每轮启动日志及持续更新的 `summary.json`。各轮原始
训练日志在相邻的 `run_<唯一实验名>_<轮次>/profile_runs/` 下。

依次尝试原始 expandable、关闭 expandable、关闭后分别设置 256/1024 MiB 分割阈值、
64 MiB 分段、1 GiB 大页及每 5 步手动 GC。预筛的最快分配器若非原始配置，再尝试与
手动 GC 组合。固定每轮 7 步、排除前 2 步。两个 rank 的配置都要核对，出现分配器回退
警告、OOM 或训练校验失败的候选不参加排名。前两名和原始配置复测；两次均快于原始配置
且合并平均步时至少降低 2% 才考虑替换。对选中项验证前 1、2、61 层不重算时的前向
OOM 边界。仅在边界通过后按 A/B/B/A 复测，A、B 使用相同的分配器和 GC 设置。
该任务仅产出实测记录，不自动修改冻结配置或发布 Profile。

## 卸载节点口径

只计插件实际提交的激活拷贝。按 rank 和 step 查看日志中的 `HyperOffload.transfer`：
`d2h_nodes` 是卸载次数，`h2d_nodes` 是按需加载与预取的合计，命中已预取的包不再计数。
输入搬运、MoE 路由元数据、带宽试传和框架自身的其他拷贝均不计入。基线未安装插件，均为 0。
对照脚本检查各步的次数、字节数、漏加载和重复加载，汇总值为两卡所有步骤之和（含预热）。
新 Profile 以 `HyperOffload::D2H`、`HyperOffload::H2D` 标记，按 rank、step 和 packet
配对。旧日志只有字节数，旧 Profile 没有包标记，缺少直接证据的字段显示为 `null`，
不能用整个进程的 memcpy 总数代替。

## 边界检查

```bash
bash tools/ds61/run.sh 4,5 skip1 --mode plain --mbs 52 --skip 1
bash tools/ds61/run.sh 4,5 skip2 --mode plain --mbs 52 --skip 2
bash tools/ds61/run.sh 4,5 no_rc --mode plain --mbs 52 --skip 61
```

以上各自独立运行，`--skip N` 表示前 N 层不重算，不是删除层。遇到 OOM 时
启动脚本按失败退出；必须用 `result.json` 和 `train.log` 中出错 rank 的调用栈
确认发生步骤和前向位置。反向 OOM、进程异常、通信超时均不算前向容量证据。

## 原生采集

```bash
bash tools/ds61/run.sh 4,5 profA --mode plain --mbs 52 --steps 3 --profile
bash tools/ds61/run.sh 4,5 profB --mode inputs --mbs 52 --steps 3 --profile --host-gib 24 --min-mib 340
python3 tools/ds61/check_profile.py "$DS61_ROOT/run_profA/profile_runs/profA/rc61/ascend"
python3 tools/ds61/check_profile.py "$DS61_ROOT/run_profB/profile_runs/profB/rc61/ascend"
```

采集第 2 步、两个 rank 的 CPU/NPU 活动、shape 和内存，采集运行不参与测速。
校验使用原生 `trace_view.json` 的交叉熵、交叉熵反向和 `Megatron.optimizer_step`
事件以及 `memory_record.csv` 的 PTA 分配记录。优化器区间包含准备梯度、裁剪、
AdamW 更新和参数回写。反向峰包含交叉熵反向，不等于 Transformer 层反向峰。
