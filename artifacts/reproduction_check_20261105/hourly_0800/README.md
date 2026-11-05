# 2026-11-05 08:00 +08 巡检

三卡正常，训练进程、监督及等待worker命令行均匹配，日志持续更新；与07:00比较无新增完成或故障。Pick图4STPM epoch281→301，日志记录step33400/100000，继续既定预算。

| 运行 | 当前评估 | 最新完整评估 | 中途Top-3 SR | 论文目标 | 判定 |
|---|---:|---:|---:|---:|---|
| Lift STC500 | 80k | 75k | 72.67% | 72.67% | 未完成300k，继续 |
| Poke STC500 | 230k | 225k | 90.00% | 91.67% | 未完成300k，继续 |

当前训练进度条分别79999/229999；更新后正在评估，不当作已记录完整评估。最新单点SR分别70%/88%，不能替换Top-3。全部逐mask SR、success_at_end及legacy CE在原始快照；不将legacy CE换算冒充论文L2。无新增完整实验需验收或重跑。

采样GPU：4070为100%、4000MiB；远端两4090为20%/23%、16507/10760MiB（仿真评估阶段）。磁盘空闲本机24.03GiB、远端617.19GiB。本轮无新增删除，继续保留在跑任务与后续单mask/RePaint所需资产。

LIBERO两service active、worker WAITING，远端DEPLOYMENT_READY=true、MANISKILL_COMPLETE=false；两个远端ManiSkill正文worker仍WAITING_UPSTREAM且存活。部署验证已完成，无需重复smoke；按约定等待所有ManiSkill正文队列完成才正式训练。

本轮保留训练，更新README/HANDOFF及队列记录，并同步远端。小时与依赖timer active，下次09:00；全部实验未完成，未写COMPLETE。

证据：[本机快照](local_snapshot.json)、[远端快照](takeshi_snapshot.json)、[本机进程日志](local_health.json)、[远端进程日志](takeshi_health.json)、[进度计数](active_log_counters.json)、[服务](libero_services.txt)、[定时器](timers.txt)、[动作记录](health.json)。远端-05:00换算上海+08加13小时。
