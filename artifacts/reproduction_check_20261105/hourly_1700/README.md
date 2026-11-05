# 2026-11-05 17:00 +08 巡检

三卡正常，进程身份、日志新鲜度、队列依赖已实测。Pick图4STPM epoch489/最近step54200，目标100k；Lift STC正在155k评估，最新完整150k单点76%、中途Top3=74.67%，继续300k，不提前验收。无新增完成训练。

Poke STC已归档通过，不重复训练。DiT配对已完成三组，全部退出0，三组plain/RePaint的权重、源ID、reset seeds、采样seed和100回合均一致；当前latest(300k) plain正在运行，PID481759/worker3057389正常。

| 权重 | 模式 | SR | legacy CE(all) | L2 CE(all) |
|---|---|---:|---:|---:|
| 225k | plain | 95% | 0.025952 | 0.109325 |
| 225k | repaint | 78% | 0.004947 | 0.013725 |
| 255k | plain | 95% | 0.023408 | 0.099568 |
| 255k | repaint | 80% | 0.010907 | 0.026578 |
| 270k | plain | 94% | 0.024446 | 0.101756 |
| 270k | repaint | 82% | 0.006898 | 0.018811 |

虽然已有三个RePaint点，latest配对仍未完成，暂不将三点均值当整组Top3或论文验收结论。全部结束后只在保留四权重范围内报告Top3，不冒充全训练历史RePaint曲线。20源×5mask与普通DiT训练评估100源协议分别保留；两种CE不混用。详细原始结果/逐mask/完成命令见 [部分评估快照](poke_repaint_partial.json)。

本机GPU初次0%、3934MiB，复查100%、3934MiB，日志持续推进；远端21%/23%、16706/8500MiB。磁盘空闲本机24.06GiB、远端593.04GiB，活动/后续依赖资产继续保留，本轮无新增删除。

LIBERO两service active、worker WAITING，READY=true、MANISKILL_COMPLETE=false；Lift正文worker正常等待STC。部署验证已完成，不重复smoke、不提前启动LIBERO。定时器正常，下次18:00；未写COMPLETE。已更新README、队列README、HANDOFF及证据并同步远端。

原始 [本机快照](local_snapshot.json)、[远端快照](takeshi_snapshot.json)、[本机日志进程](local_health.json)、[远端日志进程](takeshi_health.json)、[本机进度](local_progress_recheck.json)、[GPU复查](local_gpu_recheck.txt)、[定时器](timers.txt)、[服务](libero_services.txt)、[动作](health.json)。远端-05:00换算上海加13小时。
