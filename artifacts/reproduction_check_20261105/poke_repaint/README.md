# Poke DiT＋RePaint 保留权重配对验收（2026-11-05）

四个保留DiT权重（225k/255k/270k/latest300k）的plain/RePaint共8次评估已正常退出0。**四权重范围内RePaint Top-3 SR=80.67%**，对照正文表1/20261028说明的Poke62.20%，高18.47个百分点，记为超过参考值并归档；不为降低成绩重跑。普通推理同范围Top3=95%。这不是全训练历史RePaint Top3，不标为严格同协议复现。

| 权重 | 模式 | success_once | success_at_end | legacy CE(all) | L2 CE(all) |
|---|---|---:|---:|---:|---:|
| 225k | plain | 95% | 93% | 0.025952 | 0.109325 |
| 225k | repaint | 78% | 47% | 0.004947 | 0.013725 |
| 255k | plain | 95% | 94% | 0.023408 | 0.099568 |
| 255k | repaint | 80% | 46% | 0.010907 | 0.026578 |
| 270k | plain | 94% | 93% | 0.024446 | 0.101756 |
| 270k | repaint | 82% | 51% | 0.006898 | 0.018811 |
| 300k | plain | 95% | 95% | 0.023988 | 0.100152 |
| 300k | repaint | 80% | 45% | 0.006143 | 0.017548 |

RePaint最低三次legacy CE(all)均值0.005996，L2 CE(all)均值0.016695；SR Top3与最低CE选择分开。论文0.014为ManiSkill三任务汇总，不能用本任务数值单独判CE通过。RePaint的success_at_end明显低于success_once，原始两列均保留；不能用其中较高者替换另一口径。RePaint减少约束误差但降低同权重SR，与无参考baseline的行为有区别，未发现执行失败，不据此自动重训已通过的DiT。

四对均核实相同checkpoint、source_indices、reset_seeds、seed1、20源×5mask=100回合（20个唯一初态），jump_length=0、num_resample=0。每步覆盖已知动作，参考通过物理单位转至DiT训练归一化，CE回原参考坐标计算。使用重新训练的STPM、新solver数据和单卡实现；DiT原评估100源与本次20源×5mask不同。历史完整检查点缺失，图仅画实际四点，不插值补曲线。逐mask结果来自同一模型配对，不能替代42项独立mask训练。

原始每回合CE及metrics在各`dit_repaint_*`目录，原始8条命令和退出码在同名`.done`；整组清单 [dit_repaint.done](dit_repaint.done)。[结论和配对核查](result.json)、[CSV](metrics.csv)、[证据SHA](evidence_sha256.json)、[实际四点图PNG](retained_points.png)、[PDF](retained_points.pdf)、[生成脚本](summarize.py)、[评估源码快照](repaint_eval.py)。参考值由本地论文提取`tmp/docs/paper.txt`表1第391行及`docs/codex/实验训练指令汇总_20261028.md`§1/§2.4核对。

## 复现命令

```bash
cd /home/hebu/code/RoSE_xmd
bash artifacts/reproduction_check_20261105/poke_repaint/reproduce_pair.sh \
  /home/hebu/code/RoSE_xmd/outputs/reproduction_verified/PokeCube_DiT_RePaint_pair
```

默认仅检查权重存在并打印8条完整命令，本轮在takeshi dry-run退出0，见 [记录](reproduce_dryrun.txt)。确需重评时在上述命令末尾加`--execute`，必须使用不存在的新输出目录；脚本恢复原worker的PYTHONPATH、GPU1及离线环境。当前已完成，不重复执行，不覆盖旧结果。

GPU1已自动进入图4Poke DiT100（100-demo、100k更新、80回合）；18:00后复查已完成首次5k评估，训练正常。四DiT权重和数据仍供后续报告/诊断使用，保留；本轮不删除活动/共享依赖。该任务完成不代表全部ManiSkill或LIBERO已完成。
