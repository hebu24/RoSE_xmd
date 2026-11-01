# 新指南 DP 500-demo 复现

使用新采集数据；Pick 已确认完成，不重训。本流程复现 Lift/Poke 的已知训练超参，不声称恢复原服务器的数据或外部评估实现。

## 采集

本机已验证 Python `/tmp/rose_xmd_fresh.UrBvll/repo/.venv/bin/python`，ManiSkill `/home/hebu/code/mam/ManiSkill`。当前 takeshi 的 Python3.12/NumPy2/mplib0.1.1 采集出现段错误；采集使用本机 NumPy1兼容目录，不修改全局环境。

```bash
PYTHONPATH=/home/hebu/code/mam/ManiSkill \
/tmp/rose_xmd_fresh.UrBvll/repo/.venv/bin/python scripts/baselines/md20261028/collect.py \
  --task LiftPegUpright-v1 --count 640 --start-seed 290000 \
  --numpy-compat tmp/maniskill/paper/compat_numpy \
  --output outputs/baselines/md20261028/local_collection/LiftPegUpright-v1
```

Poke 替换 task 和输出目录。现存输出会被拒绝覆盖。官方 solver 只保存成功轨迹；640条为回放失败预留余量。不对成功后尾段裁剪，不按 episode length 过滤。日志中官方 failed_motion_plan_rate 使用 seed+1作分母，在非零起始seed下不应作为失败比例；以实际成功数/尝试数为准。

## 远端流水线

将 scripts/baselines/md20261028、artifacts/baselines/dependencies_remote、artifacts/baselines/source/overlay 同步到 takeshi 同一项目相对路径，将采集结果同步到 `outputs/baselines/md20261028/local_collection/`。在 takeshi 项目根目录：

```bash
nohup .venv/bin/python scripts/baselines/md20261028/pipeline.py \
  --task LiftPegUpright-v1 --gpu 0 --maniskill /home/hebu/code/ManiSkill \
  --source-raw /home/hebu/code/RoSE_xmd/outputs/baselines/md20261028/local_collection/LiftPegUpright-v1/LiftPegUpright-v1/motionplanning/trajectory.h5 \
  > /tmp/rose_md_lift_pipeline.log 2>&1 < /dev/null &
```

Poke 使用 GPU1，替换全部任务名及日志名。`--name` 可指定新的实验目录。后台进程不依赖聊天窗口。

流水线：4 CPU环境回放为 RGB128×128/pd_ee_pose → 验证成功、动作维度/有限值、T+1观测、无重复seed → split seed0随机选500/100 → 新数据2步batch128及2回合smoke → 300k正式训练。每阶段独立日志、状态和done文件，失败立即停止；不会偷偷降低batch或改变超参。未完成的旧训练目录禁止覆盖。不自动续训或重置学习率。

训练：seed1、batch128、lr5e-5、U-Net200/432/840、扩散嵌入64、obs/action/pred=2/8/16、DDPM100、AdamW、500步warmup+cosine、EMA0.75；Lift220/Poke160。视觉按本地resnet选项实现使用PlainConv全局池化；保留此前在线状态排序和评估统计修复。action norm只拟合训练数据，原动作数据不修改。同步单环境每15k评估100个固定held-out初态，替代原4GPU×5env外部worker；这属于明确记录的评估执行差异。

每10k保存权重，并额外保存每次评估权重；保留optimizer/scheduler/EMA，旧归档源码未改。`*_protocol.json`记录参数及源代码哈希，`data/manifest.json`记录来源、split、seed和文件哈希。

```bash
.venv/bin/python scripts/baselines/md20261028/summarize.py outputs/baselines/md20261028
```

至少3次正式评估才报告Top-3；smoke结果不用于论文对比。最终与旧目标Lift86.33%、Poke69.67%比较；同时报告最佳、最终和Top-3，不把同参数新数据等同于严格复现。
