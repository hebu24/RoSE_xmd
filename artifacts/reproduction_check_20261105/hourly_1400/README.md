# 2026-11-05 14:00 +08 巡检

三卡正常，训练/监督/等待worker命令行匹配、日志持续更新。与13:00相比，无新完成或故障。Pick图4STPM epoch426，最近日志step47200/100000；上轮epoch405/step44900，继续原预算。

| 运行 | 当前评估 | 最新完整评估 | 中途Top-3 SR | 论文目标 | 判定 |
|---|---:|---:|---:|---:|---|
| Lift STC500 | 130k | 125k | 73.33% | 72.67% | 未完成300k，继续 |
| Poke STC500 | 295k | 290k | 90.00% | 91.67% | 未完成300k，继续 |

最新单点success_once为72%/88%，不替换Top-3。日志129999/294999对应更新后正在评估，不能当作完整评估指标。逐mask SR、success_at_end、legacy CE及配置保留原始快照，不将legacy CE冒充论文L2。Poke接近预算末端但仍未完成，不提前验收。

本机首次GPU16%、4000MiB，复查99%、4000MiB且日志新鲜；远端21%/19%、16752/10760MiB（仿真评估阶段）。磁盘空闲本机23.99GiB、远端593.41GiB。本轮无新增归档项目释放依赖，不新增删除，保留活动及后续单mask/RePaint资产。

LIBERO远端READY=true、MANISKILL_COMPLETE=false，两service active、worker WAITING；两个远端ManiSkill正文worker存活、WAITING_UPSTREAM。后续队列未断档，部署验证已完成，不重复smoke、不提前正式训练。

保持原训练，更新README、队列README、HANDOFF并同步证据到远端。小时/依赖timer active，下次15:00；全部实验未完成，未写COMPLETE。

证据：[本机快照](local_snapshot.json)、[远端快照](takeshi_snapshot.json)、[本机进程日志](local_health.json)、[远端进程日志](takeshi_health.json)、[本机GPU复查](local_gpu_recheck.txt)、[本机进度复查](local_progress_recheck.json)、[远端进度](active_log_counters.json)、[服务](libero_services.txt)、[定时器](timers.txt)、[动作记录](health.json)。远端-05:00换算上海+08加13小时。
