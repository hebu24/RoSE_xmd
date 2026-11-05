# Poke 图4 DiT100：训练完成归档

2026-11-06 00:52 +08完成100000更新，20次完整评估，exit0。完整训练Top-3 SR **68.3333%**：65k=68.75%、75k=68.75%、100k=67.50%。最终单点success_once=67.50%，success_at_end=61.25%。训练完成；图4整体对照待齐，暂不标论文复现通过或失败。

直接查看本地论文第7页图4(b)，DiT无mask柱标注 **0.572**，图中没有各任务独立数值。正文说明每任务100示范、80 held-out回合。不能把57.2%当Poke单任务目标，也不能与表1Poke DiT500的93%混比；后续等Lift/Pick/Poke图4结果齐全再核实聚合及Top-3口径。纸面证据 [paper_page7.png](paper_page7.png)。普通DiT不使用控制参考，本项未记录CE，不冒称CE验收。

参数：100示范、80固定评估源、100k更新、batch64、lr1e-4、seed1、每5k评估，hidden512/6 blocks/FF2048、DDPM100、obs/act/pred=2/8/16、Poke horizon160，无mask、无RePaint；其他沿用20261028说明与队列配置。新solver数据、seed0子集划分、单卡及本地实现差异保留，非历史相同数据。source IDs与reset seeds均确认100/80互斥。DiT动作归一化仅拟合100训练源；共享mask预处理180源统计语义另记于manifest，不能混用。

已在CPU成功加载并SHA256记录全部6份保留权重，latest真实iteration100000且含optimizer/scheduler/EMA；保留Top-3、两个best及latest，无新增删除。权重仍在takeshi原目录，不复制数GB到本机。GPU1已自动接fig4_stpm100；没有重复启动训练。

原始证据：[指标](eval_metrics.jsonl)、[CSV](metrics.csv)、[结论](result.json)、[曲线PNG](curves.png)、[曲线PDF](curves.pdf)、[配置](fig4_dit100_protocol.json)、[数据划分](data_manifest.json)、[权重审计](checkpoint_audit.json)、[完成标记](fig4_dit100.done)。源码train_dp.py、worker_source.py和resolved_args.json已保存；图表可用summarize.py重建。

复现命令（takeshi，默认dry-run，本轮已成功验证，不会重跑）：

```bash
cd /home/hebu/code/RoSE_xmd
.venv/bin/python scripts/reproduce_maniskill_protocol.py \
  --protocol artifacts/reproduction_check_20261106/poke_fig4_dit100/replay_protocol.json \
  --trainer scripts/dit_stc_20261102/source/train_dp.py \
  --output outputs/reproduction_verified/PokeCube_Figure4_DiT100 \
  --gpu 1
```

原协议没有environment字段，replay_protocol.json仅补入归档worker.py明确设置的PYTHONPATH/OMP_NUM_THREADS，args保持原样。命令输出见 [dry-run证据](reproduce_dryrun.txt)；如确需独立重跑，加`--execute`，目标目录必须不存在，并先确认GPU可用。目前该卡正跑STPM，不另起重复实验。
