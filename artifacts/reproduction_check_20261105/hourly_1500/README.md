# 2026-11-05 15:00 +08 巡检

新增完成：**Poke STC500 300k，Top-3=90%对论文91.67%，SR近似通过**。完整60点评估、最终恢复checkpoint、SHA256、SR/legacyCE曲线和复现命令已归档 [Poke STC](../poke_stc/README.md)。最终单点87%；CE口径不同，未宣称论文L2 CE通过。14:29 +08正常退出0，后续worker自动开始DiT plain/RePaint配对，15:00实测top225k的RePaint运行正常，未断档。

其他两卡正常：Pick STPM epoch447，随后读到最新日志step49600/100000；Lift STC约135.1k/300k，最新完整135k单点74%、中途Top3=73.67%，目标72.67%，未完不提前验收。训练/监督/等待worker身份及日志更新已实测，无故障，不重启。

GPU初次采样本机37%、4000MiB，远端61%/23%、16704/8202MiB；任务持续推进。磁盘空闲本机23.99GiB、远端593.33GiB。新归档STC仅六个必要保留权重，无额外中间快照；共享数据及DiT权重仍有后续依赖，本轮不删除。

LIBERO两service active/worker WAITING，READY=true、MANISKILL_COMPLETE=false；仍等待全部ManiSkill正文队列，部署已验证，不重复smoke、不提前正式训练。小时/依赖timer active，下次16:00。全部仿真未完成，不写COMPLETE。

本轮实际完成指标核对、checkpoint审计、曲线生成、命令dry-run及归档，更新README、队列README、HANDOFF并同步远端。

证据：[本机快照](local_snapshot.json)、[远端快照](takeshi_snapshot.json)、[本机进程日志](local_health.json)、[远端进程日志](takeshi_health.json)、[本机进度](local_progress_recheck.json)、[定时器](timers.txt)、[服务](libero_services.txt)、[动作](health.json)。远端时区-05:00，换算上海加13小时。
