# 2026-11-05 09:00 +08 巡检

三卡正常，训练/监督/等待worker的PID和命令行匹配、日志持续更新；与08:00相比，无新完成或故障。Pick图4STPM epoch301→322，继续100k优化器更新预算。

| 运行 | 当前进度 | 最新完整评估 | 中途Top-3 SR | 论文目标 | 判定 |
|---|---|---:|---:|---:|---|
| Lift STC500 | 正在85k评估 | 80k | 72.67% | 72.67% | 未完成300k，继续 |
| Poke STC500 | 约242.6k训练 | 240k | 90.00% | 91.67% | 未完成300k，继续 |

最新单点success_once为69%/88%，分别记录，不替换Top-3。Lift进度条84999表示更新后正在85k评估，尚未完整记入指标。逐mask SR、success_at_end、legacy CE及全参数保留原始快照，不将legacy CE换算冒充论文L2。没有新增完整结果需验收或重跑。

采样GPU：本机100%、3932MiB；远端23%/58%、16503/10760MiB。空闲磁盘本机24.02GiB、远端608.35GiB。检查远端活动STC checkpoint目录，每项仅Top-3、两个best和latest；过去两小时项目outputs内更新的大于500MiB文件仅这两个latest，未见活动STC权重堆积。没有据此推断整个远端磁盘增长来源，未干预其他项目。本轮不新增删除，保留活动及后续依赖资产。

LIBERO部署已验证：远端READY=true、MANISKILL_COMPLETE=false，两service active、worker WAITING。两个远端ManiSkill正文worker等待STC且存活，后续队列未断档。保持原训练，不重复smoke或提前开LIBERO。

已更新README、队列README、HANDOFF及证据，同步远端。小时和依赖timer active，下次10:00；全部实验未完成，未写COMPLETE。

证据：[本机快照](local_snapshot.json)、[远端快照](takeshi_snapshot.json)、[本机进程日志](local_health.json)、[远端进程日志](takeshi_health.json)、[权重及进度核查](storage_and_counters.json)、[服务](libero_services.txt)、[定时器](timers.txt)、[动作记录](health.json)。远端-05:00换算上海+08加13小时。
