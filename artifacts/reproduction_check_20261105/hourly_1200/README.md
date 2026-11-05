# 2026-11-05 12:00 +08 巡检

三卡正常，训练/监督/等待worker命令行匹配、日志持续更新。与11:00相比，无新完成或故障。Pick图4STPM首次快照epoch384，随后复查epoch385，最近日志step42600/100000；上轮epoch364，继续原预算。

| 运行 | 当前评估 | 最新完整评估 | 中途Top-3 SR | 论文目标 | 判定 |
|---|---:|---:|---:|---:|---|
| Lift STC500 | 110k | 105k | 73.33% | 72.67% | 未完成300k，继续 |
| Poke STC500 | 275k | 270k | 90.00% | 91.67% | 未完成300k，继续 |

最新单点success_once为69%/88%，不替换Top-3。日志进度条109999/274999对应更新后正在评估，不能当作已完成评估指标。原始快照保留全部逐mask SR、success_at_end、legacy CE及配置；不将legacy CE冒充论文L2。无新完成结果需验收或debug重跑。

本机首次GPU11%、3932MiB，复查100%、3934MiB且日志推进，未见停滞；远端21%/23%、16503/10760MiB（仿真评估阶段）。磁盘空闲本机24.15GiB、远端599.65GiB。本轮没有新增归档项目释放依赖，不新增删除；活动及后续单mask/RePaint数据和权重保留。

LIBERO远端READY=true、MANISKILL_COMPLETE=false，两service active、worker WAITING；远端两个ManiSkill正文worker存活并WAITING_UPSTREAM，未断档。部署验证已完成，不重复smoke、不提前正式训练。

保持原训练，更新README、队列README、HANDOFF并同步证据到远端。小时/依赖timer active，下次13:00；全部实验未完成，未写COMPLETE。

证据：[本机快照](local_snapshot.json)、[远端快照](takeshi_snapshot.json)、[本机进程日志](local_health.json)、[远端进程日志](takeshi_health.json)、[本机GPU复查](local_gpu_recheck.txt)、[本机进度复查](local_progress_recheck.json)、[远端进度](active_log_counters.json)、[服务](libero_services.txt)、[定时器](timers.txt)、[动作记录](health.json)。远端-05:00换算上海+08加13小时。
