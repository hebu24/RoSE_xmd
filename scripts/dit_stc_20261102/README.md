# ManiSkill 三任务 DiT / STC：六项实验

2026-11-09 01:00：Poke修复dense.5完整100k已完成，Top3=92.08%（原81.25%，+10.83pp），6权重与20次评估审计通过；已自动接上.2约10k。4070 Pick约45k，GPU0 Lift.2约25k，均正常。Lift/Pick离线验证全部完成。新增Lift dense.5完整重跑排在其.2和7/15后，保证三任务修复协议齐全；LIBERO继续等待验收。 [证据](../../artifacts/reproduction_check_20261109/hourly_0100/README.md)。

2026-11-06 20:00更新：六项DiT/STC训练均完成，既有验收保持。后续Lift图4DiT100约55.6k/100k，55k SR51.25%，尚未完成；三卡继续原队列。[本轮证据](../../artifacts/reproduction_check_20261106/hourly_2000/README.md)。

## 2026-11-04 核查与验收

Pick DiT、STC均完成300k，分别为Top-3 **89.00% / 64.67%**，论文为87.33% / 65.67%，差+1.67 / −1.00个百分点，按本轮3个百分点容差记为近似通过。DiT三个保留节点为135k=90%、240k=89%、225k=88%；STC为285k=66%、235k=64%、275k=64%。Poke DiT仍在训练；Lift等待MAM完成后开始。完整证据和从保存参数重跑的命令见 [核查 README](../../artifacts/reproduction_check_20261104/README.md)。

本轮发现并修正STC计数/最终保存问题：旧循环在更新后用0-based编号评估，Pick的60次记录为0/5k/…/295k，分别对应实际更新1/5001/…/295001；训练确实完成300k，但最后4999次更新没有保存，原latest不是300k。上述64.67%是该实际评估网格的Top-3，不能称为包含最终300k评估。原代码已保存为 `artifacts/reproduction_check_20261104/source_before/train_stc.py`，原指标和权重未修改。

后续Lift/Poke STC已部署1-based计数，评估为5k/…/300k，同时保证最后一次更新保存latest。Poke真实batch128、2次训练更新＋五mask rollout验证退出0；测试刻意令save_freq=3而total_iters=2，确认latest仍为第2次更新并含optimizer/scheduler/EMA。已通过的Pick不因该记录问题重训。验证见 `artifacts/reproduction_check_20261104/stc_validation.json`。

2026-11-02 用户要求：Pick IP 89%作为近似恢复结果归档，继续下一项；ManiSkill三个任务的DiT和STC均需运行。

## 论文与指南核对

依据本地论文 `/home/hebu/code/mam/45168_Robotic_Spatiotemporal_E.pdf`（提取文本 `tmp/docs/paper.txt`，Baseline段310–318、Table1段379–391）及 `docs/codex/实验训练指令汇总_20261028.md` §2.1/§2.2和对应完整shell附录。

| 方法 | Lift目标Top-3 | Pick目标Top-3 | Poke目标Top-3 | 实现 |
|---|---:|---:|---:|---|
| DiT Policy | 94.67% | 87.33% | 93.00% | 无参考条件，DiT替代DP的U-Net |
| STC | 72.67% | 65.67% | 91.67% | 展平参考轨迹作为额外条件输入DiT |

STC不是MAM改个名称，也不是RePaint。现有 `train_subgoal_condition.py` 将整条MAS前7维pad到训练/评估集最大长度，再展平并拼入观测条件；没有MAM的滑动窗口编码器，不调用STPM。指南shell虽export了STPM和long32等变量，但当前可访问的STC trainer不消费这些参数。历史4卡trainer缺失，不能声称完整还原历史实现；本次使用与论文文字一致的现有STC源码，原文件保存在 `upstream/`。

ManiSkill论文IP-RePaint行对应普通DiT权重的推理时RePaint，本轮六项队列尚未包含RePaint评估，DiT权重会保留以支持后续实验。

## 六项队列（已启动，不要重复执行）

| 主机 / GPU | 当前或等待条件 | 后续顺序 |
|---|---|---|
| 本机4070 / 0 | Pick DiT / STC均完成并近似通过 | 正文补全队列已开始Pick DP500 |
| takeshi4090 / 0 | 等待已运行的Lift STPM→MAM完整队列完成 | Lift DiT 300k → Lift STC 300k |
| takeshi4090 / 1 | Poke MAM已完成，DiT正在训练 | Poke STC 300k |

Pick已通过DiT batch128/1回合及STC batch128/5mask回合smoke（各2训练更新）；远端在前置MAM完成后进行自身smoke再接正式训练。smoke不用于成功率报告。后台supervisor独立于SSH/聊天，队列有文件锁，失败即停，不覆盖已有run。启动PID仅供追踪：本机3221240，远端Lift2936447/Poke2936448；实时状态以status及进程为准。

## 参数

共用：500训练源、300000更新、单卡global batch128、lr5e-5、seed1、Transformer hidden512/6blocks/FFN2048、t_embed64、obs/act/pred=2/8/16、DDPM100、AdamW betas0.95/0.999 wd1e-6、500步warmup+cosine、EMA0.75、RGB128、pd_ee_pose、CPU物理、单评估环境、Lift220步/Pick和Poke160步。

- DiT：原始state，训练集动作min/max归一化；每15000步评估100个固定held-out初态、每10000步写latest，num_workers4。
- STC：500源×4mask=2000条，各points@1、3D_points@1、3D_points@0.2、pose_motion_planning@0.2占25%；每5000步评估20源×5mask=100回合（另含mix0），每5000步latest，num_workers0。保留原trainer的原始state输入，在线按Gym Dict相同字段顺序排列；额外的normalized obs/state字段不被该trainer读取。动作和MAS仍使用原预处理归一化。SR、CE(all)及各mask槽位结果写jsonl。
- 两方法都保存Top-3和best策略权重，latest额外含optimizer/scheduler/EMA；不会随步数无限累积完整checkpoint。Top-3为最高三次评估的均值，不是三个seed均值。
- STC没有重采样/已知动作覆盖，DiT同样不带inpainting。MAM的long32/Conv128/loss-mask选项没有冒充STC配置。

## 数据与差异

DiT原始数据从对应MAM manifest的500/100源ID恢复，STC直接复用MAM四/五mask数据；同任务两个新方法共享训练/held-out源集合。DiT评估100个源，STC评估其中选出的20源×5mask，这是指南指定的不同评估安排；不要称两者100次rollout逐一同初态。Lift/Poke原DP从640条中划分，本次MAM/DiT/STC从前600条划分，与旧DP不同。

Pick来自已回放的官方示范，Lift/Poke来自新solver数据；均不是原服务器数据。STC继承MAM全600源预处理归一化统计（含eval），DiT仅训练500源拟合动作统计。现有baseline视觉编码器是PlainConv全局池化，历史脚本标记resnet；采用本地实现并明确记录。STC历史4卡global batch语义未知，当前单卡global128；同步单环境评估替代历史多卡/多环境及外部worker。以上均记录在每个run的protocol，不宣称逐项严格复现。

## 启动命令

本机（当前已运行）：

```bash
cd /home/hebu/code/mam/RoSE_xmd
/tmp/rose_xmd_fresh.UrBvll/repo/.venv/bin/python scripts/dit_stc_20261102/pipeline.py \
  --task PickCube-v1 --gpu 0 --maniskill /home/hebu/code/mam/ManiSkill \
  --mam-work outputs/ip_pick_md20261028
```

takeshi（两个等待队列当前已运行，前置MAM失败会停止，不自动抢占）：

```bash
cd /home/hebu/code/RoSE_xmd
.venv/bin/python scripts/dit_stc_20261102/pipeline.py \
  --task LiftPegUpright-v1 --gpu 0 --maniskill /home/hebu/code/ManiSkill \
  --mam-work outputs/mam_lift_poke_20261101/LiftPegUpright-v1 --wait-mam
.venv/bin/python scripts/dit_stc_20261102/pipeline.py \
  --task PokeCube-v1 --gpu 1 --maniskill /home/hebu/code/ManiSkill \
  --mam-work outputs/mam_lift_poke_20261101/PokeCube-v1 --wait-mam
```

输出：各主机项目根目录 `outputs/dit_stc_20261102/<task>/`。`status.json`、`supervisor.log`、各阶段`.log/.done`；完整参数及源码hash为 `dit_500_md300k_protocol.json` 和 `stc_500_md300k_protocol.json`；实际默认参数在各run的`resolved_args.json`；指标在 `runs/<method>_500_md300k/eval_metrics.jsonl`，Top-3在`top3.json`。前置等待时正式protocol尚未生成。

Pick启动期间发现smoke的1条DiT示范不足batch128，已改8条并加dataset长度检查；另经输入审计撤销了不应施加于原始state的归一化wrapper。两次未完成smoke保存在 `diagnostic_undersized_smoke/`、`diagnostic_stc_state_audit/`，正式训练在修正并通过smoke后才开始。有效STC smoke含五个mask及CE输出。
