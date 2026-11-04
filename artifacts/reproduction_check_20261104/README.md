# 2026-11-04 ManiSkill 训练核查、验收与复现命令

用户要求：差距小的归档通过，明显低于论文的先debug再重跑，补充README。依据论文表1（本地 `tmp/docs/paper.txt` 表1；[完整论文](https://arxiv.org/html/2610.23002v1)）和 `docs/codex/实验训练指令汇总_20261028.md`；只处理正文范围。

## 验收口径与结果

本轮以**完成训练后的success_once Top-3均值**为主要指标，绝对差不超过3个百分点记为“近似通过”。这是工程容差，不是统计显著性结论。高于目标超过3个百分点单列“超过目标”，不声称数值贴合，也不为了降低成功率反复训练。低于目标超过3个百分点才进入性能debug/重跑；未完成训练、单点和Top-3分别记录。Pick IP单点与旧Pick DP按此前用户决定保留已通过状态。

| 已完成项目 | 本次SR | 论文SR | 差值/百分点 | 判定 |
|---|---:|---:|---:|---|
| Pick DiT500 | 89.00% | 87.33% | +1.67 | 近似通过 |
| Pick STC500 | 64.67% | 65.67% | −1.00 | 近似通过，旧评估网格差异保留 |
| Poke IP500 | 92.00% | 87.67% | +4.33 | 超过目标；新数据/单卡协议差异 |
| Lift DP500 | 92.67% | 86.33% | +6.34 | 超过目标；新数据/协议差异 |
| Poke DP500 | 72.33% | 69.67% | +2.66 | 近似通过 |
| Pick IP500修复复评 | 89.00% | 90.33% | −1.33 | 用户接受；本次300k单点，对照论文Top-3 |
| Pick旧DP100 | 69.58% | 69.33% | +0.25 | 用户接受；不同示范数，DP500另跑 |

新完成的Pick DiT Top-3节点：135k=90%、240k=89%、225k=88%，最后300k=86%。Pick STC节点：285k=66%、235k=64%、275k=64%，最后记录295k=61%。Poke IP节点：200k/215k/270k均92%，最后300k=92%。原始完整指标和配置嵌入 [本机快照](local_snapshot.json) 与 [takeshi快照](takeshi_snapshot.json)，Top-3已从全部原始评估重新计算，并核对各run的top3.json。

本轮没有已完成且明显低于论文的项目，未启动重复的300k正式训练。以上仅为SR验收，不代表CE、RePaint、图4/图5全部通过。旧CE实现与论文L2定义的区别仍见正文队列README。

## 三张卡与剩余队列

快照时间2026-11-04 03:01 +08（远端系统显示11-03 14:01 -05，是同一时刻）。

| GPU | 当前阶段 | 进度 | 中途Top-3 | 论文 | 后续 |
|---|---|---:|---:|---:|---|
| 本机4070 | Pick DP500 | 163603/300000 | 80.67% | 69.33% | RePaint/图4等正文补全 |
| takeshi GPU0 | Lift IP500 | 264999/300000，正在评估 | 100.00% | 100.00% | Lift DiT → STC → 正文补全 |
| takeshi GPU1 | Poke DiT500 | 116954/300000 | 83.33% | 93.00% | Poke STC → 正文补全 |

Poke DiT最近105k单点89%，仍在学习；不将约三分之一训练预算的Top-3与完整300k结果混同，不据此重启。Lift已达到数值目标，仍完成原300k预算。三个正文worker存活，42项单mask训练尚未开始；现有joint结果不是分mask训练结果。

## 已执行的debug与修复

STC旧循环在一次更新之后使用0-based编号。Pick完整做了300000次更新，但评估节点标为0/5000/…/295000，实际对应第1/5001/…/295001次更新；latest也只包含第295001次更新，最后4999次更新未保存。不能把旧latest称为300k模型，也不能声称Pick STC包含最终300k评估。已通过的Pick Top-3继续按实际记录保留。

修复：`scripts/dit_stc_20261102/source/train_stc.py` 改为从1计数，后续正式STC评估5k/…/300k；即使总步数不是save_freq倍数，也保存最终latest。同时移除结束处重复关闭writer/env的代码。模型、损失、数据和训练预算不变。

真实验证在takeshi Poke执行：batch128、2次更新、eval_freq=2、save_freq=3、五mask共5回合，退出0；评估只记录iteration=2，latest也是2，并包含optimizer/scheduler/EMA。验证结果见 [stc_validation.json](stc_validation.json)，参数见 [stc_validation_command.json](stc_validation_command.json)，远端日志 `outputs/stc_iteration_validation_20261104/train.log`。smoke成绩不作性能结果。

已核实远端没有正在运行的正式STC，再将验证通过的源码部署给后续Lift/Poke队列，见 [部署记录](stc_deployment.json)。运行中的MAM和DiT未重启。旧源码完整保存在 [source_before/train_stc.py](source_before/train_stc.py)，SHA256为 `df4c368f1e8da7643b50be2a069ddfa19d318a64055e4936990ed4e03ce500ac`；新源码为 `47526565b14d5b5f39f2e7289af56175d7621d6ef6333931a866aaf162a4ffcc`。

另核对了三任务500/100源ID划分互斥（[本机](local_split_check.json)、[远端](remote_split_check.json)）。Poke IP全部60次评估均为20源×5mask=100回合，每次按槽位加权平均与总SR一致；最后五槽85/100/95/90/90%，平均92%。MAM/STC归一化使用全600源统计（含eval）的已知差异仍保留，源ID互斥不代表归一化完全train-only。

## 已通过实验的重跑命令

新入口 `scripts/reproduce_maniskill_protocol.py` 读取保存的全部args和环境，要求新输出目录，不改seed、batch、lr、训练预算或数据。默认dry-run；加`--execute`才实际训练。输入路径和PYTHONPATH来自原主机，命令应在对应主机执行。新目录内保存launch.json、status.json、train.log以及runs。相同参数重新训练仍可能有数值波动。

**下面是日后独立重跑命令，本轮只验证dry-run，未重复启动已通过实验。**

本机Pick DiT500，300k/batch128/lr5e-5/seed1/500训练源/100评估源，完整其余参数取自已保存protocol：

```bash
cd /home/hebu/code/mam/RoSE_xmd
REPRO_PYTHON=/tmp/rose_xmd_fresh.UrBvll/repo/.venv/bin/python
"$REPRO_PYTHON" scripts/reproduce_maniskill_protocol.py \
  --protocol outputs/dit_stc_20261102/PickCube-v1/dit_500_md300k_protocol.json \
  --trainer scripts/dit_stc_20261102/source/train_dp.py \
  --output outputs/reproduction_verified/PickCube_DiT --gpu 0 --execute
```

本机Pick STC500，复用本次通过实验的原源码和原评估网格；300k/batch128/lr5e-5/seed1、500源×4训练mask、20源×5评估mask：

```bash
"$REPRO_PYTHON" scripts/reproduce_maniskill_protocol.py \
  --protocol outputs/dit_stc_20261102/PickCube-v1/stc_500_md300k_protocol.json \
  --trainer artifacts/reproduction_check_20261104/source_before/train_stc.py \
  --output outputs/reproduction_verified/PickCube_STC --gpu 0 --execute
```

若使用修复后的计数与最终保存逻辑，将trainer替换为 `scripts/dit_stc_20261102/source/train_stc.py`，并使用另一个新输出目录；该评估网格与旧Pick记录有上述差异，不能把新结果覆盖到旧记录中。

takeshi Poke IP500，复用已完成的正式STPM与数据；300k/batch128/lr5e-5/seed1、long32/short0/2DConv128/average loss、不启用inpainting：

```bash
cd /home/hebu/code/RoSE_xmd
.venv/bin/python scripts/reproduce_maniskill_protocol.py \
  --protocol outputs/mam_lift_poke_20261101/PokeCube-v1/PokeCube-v1_mam500_single128_md300k_protocol.json \
  --trainer scripts/mam_lift_poke_20261101/source/train_mam.py \
  --output outputs/reproduction_verified/PokeCube_IP --gpu 1 --execute
```

完整数据采集/预处理/STPM从零训练流程见 [MAM README](../../scripts/mam_lift_poke_20261101/README.md)。其他已通过实验的现有完整命令：[Pick IP 89%复评](../../scripts/ip_pick_md20261028/README.md)、[Lift/Poke DP500](../../scripts/baselines/md20261028/README.md)、[历史Pick DP100](../../BASELINE_REPRODUCTION.md)。已有队列正常运行，日后重跑应等待对应卡空闲。

三个新重跑命令均通过本机/远端实际数据路径和全部参数dry-run验证，记录为 `dit_replay_dryrun.txt`、`stc_replay_dryrun.txt`、`poke_ip_replay_dryrun.txt`。以上只保证入口和参数可解析，不把dry-run当作新训练已完成。

## 继续检查

只读检查脚本会重新计算全部Top-3并保存状态、完整指标、参数、权重列表、GPU和磁盘信息。输出到新文件，以保留本轮快照：

```bash
python artifacts/reproduction_check_20261104/collect.py > /tmp/maniskill_local_current.json
ssh -o BatchMode=yes lab-takeshi \
  'cd /home/hebu/code/RoSE_xmd && .venv/bin/python -' \
  < artifacts/reproduction_check_20261104/collect.py > /tmp/maniskill_takeshi_current.json
```

后续项目完成后，若SR低于论文超过3个百分点，先核对成功率定义/Top-3、训练预算、源ID及初态、在线状态排序、动作/MAS归一化、STPM进度与mask预算；确定修复后用新run重训，保留失败对照。不得通过更换评估初态、使用不同horizon或混入单点成绩来宣称通过。
