# HyperOffload 新对话交接口径

以下内容可以直接发给新会话：

请继续跟进 `/data/disk1/machangwei/HyperOffload`。先读该目录的 `HANDOFF.md` 和
`tools/ds61/README.md`。先检查已有队列，不要重复提交、抢卡、改冻结基线或清理 xftp。

当前任务是找出更强的**无卸载双卡基线**，再验证 HyperOffload 相对它是否有明确、稳定的端到端吞吐收益。
先查 `systemctl --user status ds61-baseline-1226-0909.service --no-pager` 和
`/data/disk1/machangwei/hyperoffload-env/perf_runs/ds61/ds61_sweep_1226_0909/summary.json`，
结合训练日志判断进度。队列已取得 4,5 卡，原始策略通过，关闭 expandable 后全重算第 2 步前向交叉熵 OOM。
这是候选淘汰，不是少重算负对照。若仍在跑就跟进，失败先定位，完成后复核原始数据，不要把 `complete` 当成验收通过。

后续性能实验只跑双卡 910B3。固定 DeepSeek-V3 61 层、3 Dense + 58 MoE、MLA、seq 4096、
MBS 52、GBS 104、FSDP2 分片 2、随机权重。只做配置裁剪，不改网络、算子，不人为制造 OOM。
无卸载全重算能跑，少重算 1、2 层和全关重算都须前向 OOM，反向 OOM 不接受。
前向逐层积累，主峰在前反向交界，优化器有小尾峰。边界变化先报告，不直接沿用旧结论。

旧结果 46.028 → 38.501 秒/步，吞吐 +19.55%，峰值 57.80 → 36.12 GiB。
两组都重算 61 层且已开 expandable_segments，主要差异是显存压力和分配等待，**未最终验收**。
先看 allocator/GC 筛选及负对照，再看相同卡对、相同分配器与 GC 的 A/B/B/A。
分开报告每对步时、波动、吞吐、峰值和数值检查。2% 是基线筛选规则，不是验收线。
继续查第 59 层附近约 0.43 秒计算空隙，不能先认定是 GC 或传输。若收益消失，照实报告，再考虑减少重算。

只统计插件的实际激活搬运，按 rank、step、packet 一一配对。历史基线每卡每步 0/0，
插件 62/62，不能加上框架拷贝、带宽试传或重复计预取。旧包无 packet 标记，须用新采集验证。
计时不开 Profiler；明确收益后再单独采两组双 rank 原生 Profile，检查通过才以新包放到 xftp。
组件保持独立 `import hyper_offload`，面向 MindSpeed 和 HyperParallel；当前 DS61 验收仅针对 MindSpeed eager。
