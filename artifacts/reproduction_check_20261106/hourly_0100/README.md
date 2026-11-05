# 2026-11-06 01:00 +08 巡检

新完成Poke图4DiT100：100k更新、20点评估，完整Top-3 SR=68.3333%（65k/75k/100k），最终once67.50%、at_end61.25%。已归档原始指标/曲线/配置/数据划分/源码，CPU加载并SHA256核验六份保留权重，latest100k包含optimizer/scheduler/EMA。复现命令默认dry-run已验证；见 [完整归档](../poke_fig4_dit100/README.md)。论文图4(b)无mask DiT标注57.2%，但无单任务值，等待三任务汇总再核实聚合及Top-3口径，不能当作Poke目标或混用表1DiT500=93%。本项训练完成，不冒称图4整体验收通过。

三卡进度与PID/cmdline均实测：4070 Pick STPM epoch656、最近step72700/100k；GPU0 Lift STC首次220k评估，复查220565更新/300k，最新完整220k单点70%、中途Top3=74.67%；GPU1自动接Poke STPM100，PID652827、epoch2/最近step400，目标100k。监督worker正常，Lift正文worker仍等STC，42项独立mask尚未开始。无重复启动、无训练故障。

本机GPU初始0%，复查0/0/100%，4000MiB，日志正常更新；远端21%/3%、16695/10147MiB。瞬时利用率不单独判停滞。空闲本机24.06GiB、远端589.00GiB。六份新完成DiT权重按既定Top3/两个best/latest保留，其余资产有STPM/独立mask/报告依赖，本轮无新增删除。

LIBERO READY=true、MANISKILL_COMPLETE=false，两个service active/worker WAITING；完整部署验证已完成，不重复smoke或提前正式训练。小时和依赖timer正常，下次02:00，未写COMPLETE。

原始证据：[本机快照](local_snapshot.json)、[远端快照](takeshi_snapshot.json)、[本机进程日志](local_health.json)、[远端进程日志](takeshi_health.json)、[本机复查](local_progress_recheck.json)、[远端复查/220k指标](active_log_counters.json)、[定时器](timers.txt)、[LIBERO服务](libero_services.txt)、[动作](health.json)。快照和稍后复查分开保留；远端-05:00时间换算上海加13小时。README/HANDOFF及证据同步远端。
