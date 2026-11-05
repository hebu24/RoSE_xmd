# 2026-11-05 07:00 +08 巡检

三卡及训练/监督/等待worker身份、日志更新均正常，无新完成或故障。与06:00相比：Pick图4STPM从epoch260到281（目标100k优化器更新）；Lift STC最新完成评估55k→65k，当前70k评估；Poke STC最新完成205k→215k，当前220k评估。日志训练进度条分别停在69999/219999，更新后评估，不能当已完成评估记录。

| 运行 | 最新完整评估 | 中途Top-3 SR | 论文目标 | 状态 |
|---|---:|---:|---:|---|
| Lift STC500 | 65k | 72.67% | 72.67% | 继续300k预算，未验收 |
| Poke STC500 | 215k | 90.00% | 91.67% | 继续300k预算，未验收 |

原始逐mask SR/CE、success_once/at_end、全部评估及参数在 [远端快照](takeshi_snapshot.json)；CE保留原legacy口径，不换算冒充论文L2。无新增完整结果需要验收或debug重跑。

本机GPU100%、3934MiB；远端GPU0/1采样均24%、16554/10760MiB，两项处于仿真评估阶段。磁盘空闲本机24.04GiB、远端626.03GiB。本轮不删除仍有后续依赖的训练资产，也不重复部署或运行已通过的smoke。

LIBERO部署验证已完成：远端READY=true、MANISKILL_COMPLETE=false，两个service active、worker WAITING；ManiSkill后续两个正文worker WAITING_UPSTREAM，进程正常。保持依赖，不提前启动LIBERO。全部仿真未完成，不写COMPLETE。

已更新根README、队列README、HANDOFF及本轮证据；小时和10分钟依赖timer均active，下次小时巡检08:00。原始 [本机快照](local_snapshot.json)、[本机进程日志](local_health.json)、[远端进程日志](takeshi_health.json)、[动作记录](health.json)。远端时间-05:00，换算上海+08需加13小时。
