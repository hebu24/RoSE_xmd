# 2026-11-05 16:00 +08 巡检

三卡正常，训练/评估/监督/等待worker命令行及日志更新已核实。Pick图4STPM epoch468，最近step51800/100000（上轮49600）；Lift STC正在145k评估，最新完整140k单点73%、中途Top3=73.67%，继续300k预算，未提前验收。无新完成训练。

Poke已通过的STC保持归档，不重训。后续DiT保留权重配对正常推进，当前top255k RePaint PID457849。已经结束的三项评估均退出0：

| 权重 | 模式 | SR | legacy CE(all) | L2 CE(all) |
|---|---|---:|---:|---:|
| 225k | plain | 95% | 0.025952 | 0.109325 |
| 225k | RePaint | 78% | 0.004947 | 0.013725 |
| 255k | plain | 95% | 0.023408 | 0.099568 |

225k两种模式的checkpoint、source_indices、reset_seeds、seed和100回合数量完全一致。该单点RePaint提高约束符合程度但SR降低；整组仍未完成，不把单点当Top3或据此重启。来源是20源×5mask，不能混作普通DiT训练评估的100源。所有原始逐mask及CE明细、完成标记/命令保存于 [部分评估快照](poke_repaint_partial.json)。最终仅报告保留权重范围内Top3，不冒充全训练RePaint曲线。

GPU本机首次2%、3998MiB，复查97%、4000MiB且日志持续；远端21%/20%、16704/8202MiB。空闲本机23.97GiB、远端593.08GiB。现有保留权重和共享数据仍有后续依赖，本轮无新增删除。

LIBERO READY=true、MANISKILL_COMPLETE=false，两service active/worker WAITING，Lift正文worker仍正常等待STC。部署验证已完成，不重复smoke或提前训练。定时器正常，下次17:00；未写全仿真COMPLETE。已更新README、队列README、HANDOFF并同步证据。

原始 [本机快照](local_snapshot.json)、[远端快照](takeshi_snapshot.json)、[本机日志进程](local_health.json)、[远端日志进程](takeshi_health.json)、[本机进度](local_progress_recheck.json)、[GPU复查](local_gpu_recheck.txt)、[定时器](timers.txt)、[服务](libero_services.txt)、[动作](health.json)。远端-05:00换算上海加13小时。
