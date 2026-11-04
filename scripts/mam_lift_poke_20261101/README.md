# takeshi：Lift / Poke MAM-Aug

## 2026-11-04 03:01 +08 核查

Poke正式MAM已完成300k，60次评估的Top-3为 **92.00%**（200k/215k/270k均92%），论文87.67%，高4.33个百分点；最后300k也是92%。记为“超过目标、保留数据/协议差异”，不为降低成绩重复训练。最后评估为20源×5mask=100回合，五槽SR分别为dense3D 85%、sparse3D 100%、mix0 95%、points 90%、pose 90%，均值92%，已核对汇总口径。每个槽位的原始标签和指标保存在快照。

Lift仍在约265k/300k，最近已完成260k评估；当前Top-3为100%，达到论文100%，待完整训练结束再归档。GPU1已自动转入Poke DiT；GPU0仍运行Lift MAM。Pick本机已完成DiT/STC并转入DP500补全。复现命令、原始配置/指标及限制见 [本轮核查 README](../../artifacts/reproduction_check_20261104/README.md)。下方11-02内容为历史快照。

2026-11-01 用户明确要求两张4090分别运行另两个任务的MAM。GPU0：LiftPegUpright-v1；GPU1：PokeCube-v1。本机4070继续Pick IP复评。远端既有无关仿真进程不停止。

## 2026-11-02 01:30 +08 核实

两个任务的prepare、STPM smoke、MAM batch128/五mask rollout smoke均已成功退出0。正式STPM仍运行，Lift约51328/100000步、Poke约53228/100000步；supervisor及训练进程均存活、日志持续更新。正式MAM300k尚未开始，STPM完成后自动启动，无需重启。当前1.2秒/步左右，剩余STPM粗估各16–17小时，实际随负载变化。检查快照 `artifacts/mam_lift_poke_20261101/status_check_20261102.json`；配置和完成标记已同步到同目录remote_snapshot。该目录是核查快照，不代表远端实时状态。

## 参数与流程

沿用 `docs/codex/实验训练指令汇总_20261028.md` 的ManiSkill MAM-Aug：500训练源，每源4类mask各一份（points@1、3D_points@1、3D_points@0.2、pose_motion_planning@0.2），300000更新，单卡global batch128，lr5e-5，seed1；DiT hidden512/6层/FFN2048，obs/act/pred=2/8/16，long32/short0、2DConv128、average loss、inpainting=false。每5000步评估20源×5mask=100回合，Lift220步/Poke160步；latest及Top-3权重保留。

自动队列：数据预处理 → STPM 2-step smoke → MAM完整batch128及5mask rollout smoke → STPM正式100k → MAM正式300k。任一失败即停，状态与日志保留，不能把启动队列说成已经进入MAM正式训练。

STPM沿用Pick本轮重训设置：d768/8层/12头、batch64、lr5e-5、100k、seed1，500个训练源去除mask重复后分90/10训练验证。按当前任务数据推导state路径/维度；**在线STPM布局使用与ordered_obs wrapper一致的字段排序**，已合入Pick刚定位的修复。

## 数据及与历史协议的差异

- 复用新采集的640条solver成功轨迹及RGB回放；MAM按stock预处理选前600条并以seed0划分500/100。该划分与DP从640条中选500/100不同，原始源ID、seed、hash均记录。
- stock MAM归一化在划分前拟合全部600源（包含eval），不冒称train-only。
- 历史训练为6卡，原trainer缺失，global batch含义未知；本次每任务单卡global128，沿用用户已接受的单卡适配。
- 重新训练任务专属STPM；不是论文历史STPM权重。模拟器和依赖版本保存在protocol。
- 同步单环境评估；每5k存latest/Top-3供复核，与历史仅保留best的存储方式不同。

## 启动与监控

代码在远端 `/home/hebu/code/RoSE_xmd/scripts/mam_lift_poke_20261101/`，输出 `/home/hebu/code/RoSE_xmd/outputs/mam_lift_poke_20261101/<task>/`。

启动命令（**已启动，不要重复执行**）：

```bash
cd /home/hebu/code/RoSE_xmd
.venv/bin/python scripts/mam_lift_poke_20261101/pipeline.py \
  --task LiftPegUpright-v1 --gpu 0 --maniskill /home/hebu/code/ManiSkill \
  --source outputs/baselines/md20261028/local_collection/LiftPegUpright-v1/LiftPegUpright-v1/motionplanning/trajectory.rgb.pd_ee_pose.physx_cpu.h5
.venv/bin/python scripts/mam_lift_poke_20261101/pipeline.py \
  --task PokeCube-v1 --gpu 1 --maniskill /home/hebu/code/ManiSkill \
  --source outputs/baselines/md20261028/local_collection/PokeCube-v1/PokeCube-v1/motionplanning/trajectory.rgb.pd_ee_pose.physx_cpu.h5
```

实际由独立session supervisor启动，SSH/聊天断开不影响。初始supervisor PID2785219/2785220，PID仅供历史追踪，以 `status.json` 和实时进程为准。每阶段有 `.log` 和 `.done`；正式MAM完整参数在 `*_protocol.json`，指标在 `runs/<task>_mam500_single128_md300k/eval_metrics.jsonl`。原有DP/Pick数据、权重未覆盖。
