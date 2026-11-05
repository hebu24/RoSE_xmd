# 2026-11-05 11:00 +08 巡检

三卡正常，训练/监督/等待worker命令行匹配、日志持续更新；与10:00相比无新完成或故障。Pick图4STPM epoch343→364，继续100k优化器更新预算。

| 运行 | 当前评估 | 最新完整评估 | 中途Top-3 SR | 论文目标 | 判定 |
|---|---:|---:|---:|---:|---|
| Lift STC500 | 105k | 100k | 73.33% | 72.67% | 未完成300k，继续 |
| Poke STC500 | 265k | 260k | 90.00% | 91.67% | 未完成300k，继续 |

最新单点success_once为73%/90%，不替换Top-3。进度条104999/264999对应更新后正在评估，不能当作完整评估指标。逐mask SR、success_at_end、legacy CE及完整配置保留原始快照；不将legacy CE冒充论文L2。无新增完整结果需要验收或debug重跑。

采样GPU：本机100%、3934MiB；远端23%/23%、16503/10760MiB，远端两项处于仿真评估阶段。磁盘空闲本机24.01GiB、远端599.70GiB。本轮没有新归档项目释放后续依赖，不新增删除；保留活动数据和必要权重。

LIBERO远端READY=true、MANISKILL_COMPLETE=false，两service active、worker WAITING；两个远端ManiSkill正文worker正常WAITING_UPSTREAM。部署验证已完成，不重复smoke，不提前启动LIBERO。

本轮保持原训练，更新README、队列README、HANDOFF及证据并同步远端。小时/依赖timer active，下次12:00；全部实验未完成，未写COMPLETE。

证据：[本机快照](local_snapshot.json)、[远端快照](takeshi_snapshot.json)、[本机进程日志](local_health.json)、[远端进程日志](takeshi_health.json)、[服务](libero_services.txt)、[定时器](timers.txt)、[动作记录](health.json)。远端-05:00换算上海+08加13小时。
