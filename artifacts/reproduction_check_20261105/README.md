# 2026-11-05 00:00 +08 仿真实验巡检

23:00更新：[本轮实测](hourly_2300/README.md)，Pick STPM68.1k、Lift STC正在205k评估、Poke图4DiT100正在75k评估；三卡正常，无新完成/故障，LIBERO继续等待。

22:00更新：[本轮实测](hourly_2200/README.md)，Pick STPM65.8k、Lift STC正在195k评估、Poke图4DiT100约61k；三卡正常，无新完成/故障，LIBERO继续等待。

21:00更新：[本轮实测](hourly_2100/README.md)，Pick STPM63.4k、Lift STC正在190k评估、Poke图4DiT100正在50k评估；三卡正常，无新完成/故障，LIBERO继续等待。

20:00更新：[本轮实测](hourly_2000/README.md)，三卡正常，Pick STPM61.1k、Lift STC正在180k评估、Poke图4DiT100正在35k评估；无新完成/故障，LIBERO继续等待。

19:00更新：[本轮实测](hourly_1900/README.md)，三卡正常，Pick STPM58.8k、Lift STC正在170k评估、Poke图4DiT100正在20k评估；无新完成/故障，LIBERO继续等待。

18:00新增归档：[Poke RePaint四权重配对](poke_repaint/README.md)，保留范围Top3=80.67%（正文62.20%），记录协议差异；GPU1已自动接图4DiT100。[本轮实测](hourly_1800/README.md)。

17:00更新：[本轮实测](hourly_1700/README.md)，Pick STPM54.2k，Lift STC正在155k评估，Poke完成三组配对并进入latest plain；整组未完成，LIBERO继续等待。

16:00更新：[本轮实测](hourly_1600/README.md)，Pick STPM51.8k，Lift STC正在145k评估，Poke已进入top255k RePaint；首个225k配对SR95%/78%，整组未完成不验收。

15:00新增验收：[Poke STC500](poke_stc/README.md)完成300k，Top-3=90%对91.67%，SR近似通过；完整曲线和复现命令已归档，GPU1自动接RePaint。[本轮巡检](hourly_1500/README.md)。

14:00更新：[本轮实测](hourly_1400/README.md)，Pick STPM已记录47,200更新，Lift/Poke STC正在130k/295k评估；三卡正常，Poke尚未完成300k，后续worker存活等待，LIBERO继续等待。

13:00更新：[本轮实测](hourly_1300/README.md)，Pick STPM已记录44,900更新，Lift/Poke STC正在120k/285k评估；三卡正常，无新完成项目，LIBERO继续等待。

12:00更新：[本轮实测](hourly_1200/README.md)，Pick STPM已记录42,600更新，Lift/Poke STC正在110k/275k评估；三卡正常，无新完成项目，LIBERO继续等待。

11:00更新：[本轮实测](hourly_1100/README.md)，三卡正常，Pick STPM epoch364，Lift/Poke STC正在105k/265k评估；无新完成项目，LIBERO继续等待。

10:00更新：[本轮实测](hourly_1000/README.md)，三卡正常，Pick STPM epoch343，Lift/Poke STC正在95k/255k评估；无新完成项目，LIBERO继续等待。

09:00更新：[本轮实测](hourly_0900/README.md)，三卡正常，Pick STPM epoch322、Lift STC正在85k评估、Poke约242.6k训练；无新增完成项目，LIBERO继续等待。

08:00更新：[本轮实测](hourly_0800/README.md)，三卡正常，Pick STPM已记录33,400更新，Lift/Poke STC正在80k/230k评估。无新增完成项目，LIBERO继续等待。

07:00更新：[本轮实测](hourly_0700/README.md)，三卡正常，Pick STPM epoch281、Lift/Poke STC当前70k/220k评估；尚无新完成项目，LIBERO继续依赖等待。

06:00增量：Pick STPM epoch260、Lift STC完成55k评估、Poke STC正在210k评估，三卡正常；见 [hourly_0600](hourly_0600/README.md)。

05:00增量：Pick STPM epoch240、Lift STC约53.9k、Poke STC正在200k评估，三卡正常；见 [hourly_0500](hourly_0500/README.md)。

04:00增量：Pick STPM epoch219，Lift/Poke STC正在45k/190k评估，三卡正常；见 [hourly_0400](hourly_0400/README.md)。

03:00增量：Pick STPM epoch199、Lift STC完成30k评估、Poke STC约179.4k，三卡正常；见 [hourly_0300](hourly_0300/README.md)。

02:00增量：Pick STPM epoch179、Lift/Poke STC最新25k/160k评估，三卡正常；见 [hourly_0200](hourly_0200/README.md)。

01:00增量巡检：三卡正常推进，无新完成项目；最新进度与健康证据见 [hourly_0100](hourly_0100/README.md)。

本轮从完整评估JSONL重算Top-3，核实训练完成标记和实时进程；原始证据为 [本机](local_snapshot.json)、[takeshi](takeshi_snapshot.json)、[汇总](summary.json)。阈值继续使用完成训练SR与目标差≤3个百分点近似通过，超过目标单列协议差异；不把未完成或100-demo结果和300k/500-demo表1混用。

| 新完成项目 | Top-3 SR | 论文 | 差值/百分点 | 结论 |
|---|---:|---:|---:|---|
| Poke DiT500 | 94.00% | 93.00% | +1.00 | SR近似通过 |
| Lift DiT500 | 99.00% | 94.67% | +4.33 | 超过目标，保留新数据/实现差异 |
| Lift IP500 | 100.00% | 100.00% | 0.00 | SR近似通过 |
| Pick DP500 | 81.00% | 69.33% | +11.67 | 超过目标，保留新数据/实现差异 |
| Pick图4 DiT100 | 63.75% | 不用表1的87.33%替代图4基线 | — | 100k/100示范/80eval完成，后续用于同协议mask比较 |

Poke DiT的Top-3节点为225k95%、270k94%、255k93%；Lift DiT为300k100%、255k99%、225k98%。Lift IP的130k/135k/170k均100%；Pick DP为135k82%、75k81%、240k80%。所有通过仅指SR，CE和正文图4/图5另验收。

Pick DiT保留3个Top权重加latest的plain/RePaint配对复评已完成，每个权重20源×5mask=100回合。RePaint四点SR为96/90/89/88%，这四点内Top-3=91.67%（论文Pick82.13%）；普通推理四点80/86/85/82%。这是**保留四点内选择**，不是全训练轨迹RePaint Top-3，也不取代原DiT训练Top-3=89%。参考初态/源数与原训练评估不同，且CE为Pick单任务，不能与论文三任务平均CE直接比较。逐mask、两种CE和重置seed保存在 [配对原始指标](pick_repaint)。没有低于目标的已完成表1项目，因此未重复重训已通过模型。

三张卡仍运行：4070执行Pick图4专属STPM，约epoch138（100k优化器更新预算），进程存活且日志推进；takeshi GPU0已接Lift STC（首次5k评估），GPU1 Poke STC已评估到140k/300k，中途Top-3=89.33%。本机空闲24.2GiB，远端清理前641.4GiB。其他项目GPU进程未改动。

## 新完成实验复现命令

下列命令均已在takeshi完成dry-run，保存全部参数、数据路径和源码hash；要实际重训才添加 `--execute`，使用新输出目录。此次没有重训这些已通过实验。

```bash
cd /home/hebu/code/RoSE_xmd
.venv/bin/python scripts/reproduce_maniskill_protocol.py \
  --protocol outputs/dit_stc_20261102/PokeCube-v1/dit_500_md300k_protocol.json \
  --trainer scripts/dit_stc_20261102/source/train_dp.py \
  --output outputs/reproduction_verified/PokeCube_DiT --gpu 1

.venv/bin/python scripts/reproduce_maniskill_protocol.py \
  --protocol outputs/dit_stc_20261102/LiftPegUpright-v1/dit_500_md300k_protocol.json \
  --trainer scripts/dit_stc_20261102/source/train_dp.py \
  --output outputs/reproduction_verified/LiftPeg_DiT --gpu 0

.venv/bin/python scripts/reproduce_maniskill_protocol.py \
  --protocol outputs/mam_lift_poke_20261101/LiftPegUpright-v1/LiftPegUpright-v1_mam500_single128_md300k_protocol.json \
  --trainer scripts/mam_lift_poke_20261101/source/train_mam.py \
  --output outputs/reproduction_verified/LiftPeg_IP --gpu 0
```

完整原参数分别见 [Poke DiT dry-run](poke_dit_dryrun.txt)、[Lift DiT dry-run](lift_dit_dryrun.txt)、[Lift IP dry-run](lift_ip_dryrun.txt)。历史Pick及其他已通过实验命令继续见 [11月4日核查](../reproduction_check_20261104/README.md)。

## LIBERO部署与定时巡检

[LIBERO队列](../../scripts/libero_paper_suite_20261104/README.md)已完成部署验证，远端两项systemd worker等待三项ManiSkill正文worker全部完成。DEPLOYMENT_READY已由验证脚本产生，MANISKILL_COMPLETE尚未产生，尚未开始正式LIBERO训练。

[验证记录](../libero_deployment_20261104/validation.json)包括完整DP/DiT/STC/IP模型的真实数据更新、STPM两步训练、实际仿真plain/RePaint、short0覆盖、native两阶段模型/优化器/调度器续训和全部100测试初态哈希隔离。修复baseline固定初态开关、ImageNet图像归一化、RePaint短窗覆盖与条件宽度分离；保留运行轨迹供CE复核。smoke不是SR复现结果。

每小时定时消息已持续成功投递，但**投递成功不等于每小时已完成模型巡检**；本轮以00:00实测快照为准。定时器继续运行，下次01:00，未写全实验COMPLETE。新增清理见 [11月5日审计](../storage_cleanup_20261105/README.md)。
