# ManiSkill 正文实验补全队列

2026-11-09 01:00：Poke修复dense.5完整100k已完成，Top3=92.08%（原81.25%，+10.83pp），6权重与20次评估审计通过；已自动接上.2约10k。4070 Pick约45k，GPU0 Lift.2约25k，均正常。Lift/Pick离线验证全部完成。新增Lift dense.5完整重跑排在其.2和7/15后，保证三任务修复协议齐全；LIBERO继续等待验收。 [证据](../../artifacts/reproduction_check_20261109/hourly_0100/README.md)。

2026-11-07吞吐优化：两张4090的STPM已从原生checkpoint切换到冻结CLIP特征缓存，batch/LR/预算保持；稳定训练约30步/秒。后续独立mask默认4环境并行评估、4个DataLoader worker和pin_memory预取，修复batched episode解析，原80回合和初态不变。缓存STPM默认每5000步保存latest，最佳/最终权重规则不变。4070当前任务继续原进程。实测、续训采样差异和回退方法见[优化审计](../../artifacts/gpu_tuning_20261107/README.md)。

本次在4090启用第二mask队列（`--auxiliary-masks --resume-existing`）：等待本任务STPM完成，按反向顺序领取同一catalog中的独立mask；主队列顺向执行。每个job由`job_locks/<name>.lock`互斥，完成标记共享，不增加实验预算或重复训练。副队列状态在`<task>/parallel/status.json`，也需巡检；主队列会等所有唯一job完成后才汇总和放行LIBERO。4070保持单队列。

2026-11-06 20:00更新：4070第二独立mask3D_points0.05约16.7k/100k，15k SR48.75%；Lift DiT100约55.6k，55k SR51.25%；Poke STPM57.6k。三卡正常，中途不验收。首mask0.02完整Top3=76.67%归档保持，42项完成训练1项/运行1项。[本轮证据](../../artifacts/reproduction_check_20261106/hourly_2000/README.md)。

2026-11-04核查：Pick前置DiT/STC已完成并近似通过，本机worker已进入DP500（约164k/300k）；远端两个worker仍等待对应前置队列。42个单mask训练尚未开始，不把联合模型的结果当作分mask训练结果。最新验收及复现命令见 [核查 README](../../artifacts/reproduction_check_20261104/README.md)。

范围按2026-11-02用户确认：**只复现正文表1、图4、图5，不新增补充材料专属消融**。使用[完整论文](https://arxiv.org/html/2610.23002v1)中的实施细节明确正文实验参数，并参考 `docs/codex/实验训练指令汇总_20261028.md` 的历史脚本。完整可执行清单为 [catalog.json](catalog.json)。

## 已核对的缺项

| 正文项目 | 配置 | 新增 |
|---|---|---:|
| 图4(a)，mask ratio | 每任务3D_points、random_mask，各0.02/0.05/0.10/0.20/0.50 | 30个IP训练 |
| 图4(b)，等预算mask | 每任务points@0.70、3D_points@7/15、orientation@7/15、pose_motion_planning@0.20 | 12个IP训练 |
| 图4(b)，随机mask | random_mask@0.20，与图4(a)共享 | 不重复训练 |
| 图4(b)，无参考DiT | 每任务100-demo DiT | 3个训练 |
| 表1，Pick DP500 | 原Pick已认可的是100-demo记录；补MD要求的500-demo版本，旧结果保留 | 1个训练 |
| 表1/图5，DiT+RePaint | 三任务DiT保留Top-3/latest，各做plain/RePaint配对复评 | 3组评估 |
| 图4进度模型 | 每任务只用该100个训练源，重训专属STPM | 3个辅助训练 |
| 数据与图5汇总 | 三个100/80共同划分；分mask SR/CE及实际检查点曲线 | 3个数据任务＋3个报告 |

共 **58个队列节点**，包括 **42个单mask IP＋3个DiT100＋1个DP500** 策略训练、3个STPM训练、3组RePaint评估和6个数据/汇总节点。三任务DiT500、STC500及Lift/Poke MAM已在旧队列中，不在此重复启动。Pick IP89%按用户决定归档，不为补曲线重新训练该联合模型。

## 图4参数及实现

论文§2.2明确：**100示范、100000更新、batch64、lr1e-4、80 held-out回合**。沿用DiT hidden512/6 encoder＋6 decoder blocks/FFN2048，约49M参数。等预算3D点及姿态用精确7/15，不用图中显示的舍入0.4667。3D点ratio按时刻采样，random ratio按全部标量动作项采样，不把两者的相同比例当作相同信息量。

其余未单独列明的设置沿用用户复现说明及已验证IP：seed1、obs/act/pred=2/8/16、long32/short0、Conv128、average loss、DDPM100、每5k评估、Lift220步/Pick与Poke160步、关闭RePaint。原500-demo joint仍为300k/batch128/lr5e-5；两套预算严格区分。

`orientation`在原本地mask代码中缺失，本队列补充为选定时刻仅显示Euler旋转第3:6列。每种mask使用相同100训练源和80评估源，来源为现有MAM不相交集合，以seed0确定子集；输出完整原source ID、seed映射及实际visible-token数量。预处理使用共180源的min/max，保留原预处理语义，明确包含eval统计；DiT动作统计只拟合100个训练源。新STPM只用这100个训练源，内部90/10分割，100k预算沿用之前接受的重训配置。

单卡/新数据/本地视觉编码器/模拟器差异仍存在，不宣称原始文件逐项相同。论文部分文字描述加权loss，但历史训练指南明确average；本次按用户要求参考历史指南保留average，并记录该差异。

## RePaint与指标

按用户MD核实的ManiSkill表1对应关系，使用**普通DiT权重＋RePaint，j=0/r=0**，不把MAM+RePaint替代该行。复评20源×5mask=100回合，另跑同seed/plain配对；条件参考先经物理动作单位转换到DiT训练的归一化坐标，避免将MAM的全600源统计直接混进DiT训练统计。

记录success_once、success_at_end、CE(all)、各mask槽位、每条轨迹CE和使用的初态/权重。保留原实现CE，同时新增未除可见维数的`ce_l2`/`ce_all_l2`，以区分旧实现与论文写出的L2公式。旧已运行实验只保存旧CE，不能无证据地换算。

**图5限制**：Pick原60点评估受STPM映射错误影响，只能使用修复后的4个保留权重；其他旧检查点也不是全部留存。RePaint先复评实际保留的DiT Top-3/latest，报告会明确“可用检查点”，不把其最高三项冒充完整训练全区间Top-3，不插值制造缺失历史点。图5四类汇总可由5槽位保留明细后合并dense2D/3D flow；跨环境汇总与本轮ManiSkill三任务平均需分开。

## 排队与存储

三个独立worker已启动，等待对应的现有DiT→STC队列`PIPELINE_DONE`后自动开始：

- 本机4070：Pick；worker初始PID3264253。
- takeshi GPU0：Lift；worker初始PID3057388。
- takeshi GPU1：Poke；worker初始PID3057389。

不打断现有训练。前置失败则停止并写原因，不抢占其他用户进程。每阶段有日志、状态、完成标记和完整protocol/hash，失败不会伪装完成；未完成run拒绝覆盖。

4070所在磁盘空间有限，新worker生成的**已完成**策略checkpoint会先复制到takeshi的 `outputs/paper_suite_archive/PickCube-v1/<run>/checkpoints/`，逐文件核对SHA256一致后才移除本机重复副本，并留下`REMOTE_ARCHIVE.json`。旧Pick/IP/DiT/STC数据与权重不迁移、不删除；远端验证或连接失败保留本机副本并停止归档。其余数据和指标仍留本机。takeshi自身训练权重直接保留。

## 可复现命令（当前已启动，不要重复执行）

本机：

```bash
cd /home/hebu/code/mam/RoSE_xmd
/tmp/rose_xmd_fresh.UrBvll/repo/.venv/bin/python scripts/maniskill_paper_suite_20261102/worker.py \
  --task PickCube-v1 --gpu 0 --maniskill /home/hebu/code/mam/ManiSkill \
  --mam-work outputs/ip_pick_md20261028 --archive-host lab-takeshi
```

takeshi：

```bash
cd /home/hebu/code/RoSE_xmd
.venv/bin/python scripts/maniskill_paper_suite_20261102/worker.py \
  --task LiftPegUpright-v1 --gpu 0 --maniskill /home/hebu/code/ManiSkill \
  --mam-work outputs/mam_lift_poke_20261101/LiftPegUpright-v1
.venv/bin/python scripts/maniskill_paper_suite_20261102/worker.py \
  --task PokeCube-v1 --gpu 1 --maniskill /home/hebu/code/ManiSkill \
  --mam-work outputs/mam_lift_poke_20261101/PokeCube-v1
```

实时状态在各主机项目根目录 `outputs/maniskill_paper_suite_20261102/<task>/status.json`；各节点`<name>.log/.done`，策略完整参数`<name>_protocol.json`，训练指标`runs/<name>/eval_metrics.jsonl`，数据`fig4_data/`和`mask_data/`。

## 已执行验证

- 14个去重mask配置×3种轨迹长度，42项token预算/坐标检查通过；三任务共42个单mask训练配置，见 `artifacts/paper_suite_20261102/mask_budget_validation.json`。
- 本机Pick真实数据完成100/80划分和orientation@7/15预处理，逐轨迹验证可见token数。
- takeshi Poke完成同样预处理，orientation完整batch64训练2步＋在线rollout成功退出0，模型49,022,007参数；测试权重不作实验结果。
- 本机DiT smoke权重完成五槽RePaint rollout，记录5/5回合和CE；验证了STPM排序修复和归一化转换的执行路径。
- 全部新入口语法检查通过。验证输出与正式run分目录，未覆盖既有训练。
