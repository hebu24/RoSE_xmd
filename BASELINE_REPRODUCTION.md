# RoSE 正文实验复现

## 1. 论文实验清单

范围为论文第 4 节。SR 表示任务成功率，CE 表示控制误差。[仓库内论文 PDF](rose6.pdf) · [论文官网原件](https://robotic-spatiotemporal-editing.github.io/rose.github.io/paper/rose6.pdf)

| 正文位置 | 实验 | 比较项 |
|---|---|---|
| §4.1 图 4a | ManiSkill 可见信息量 | LiftPegUpright、PickCube、PokeCube 各用 100 条示范、80 个留出回合。比较 3D 点与随机掩码在五个可见比例下的 SR。 |
| §4.1 图 4b | ManiSkill 约等量可见信息 | 比较 2D 点、3D 点、朝向、7D 位姿、随机掩码和无条件 DiT 的 SR。 |
| §4.2 表 1 | 多种参考条件下的联合训练 | ManiSkill 三个任务各训一个策略，LIBERO-10 十个任务共用一个策略。比较 DP、DiT、STC、IP、IP-RePaint 的 SR，以及后三种方法的 CE(all)。 |
| §4.2 图 5 | 掩码泛化与训练动态 | 比较 STC、IP、IP-RePaint 在 3D 点、7D 位姿、2D/3D flow 和训练未见的 Mix0 上的 SR；比较 IP 与 RePaint 随训练步数变化的 CE。 |
| §4.3 图 6 | Franka R3 真机控制 | 摆杯与试管倒液。比较 DP、IP 在不同参考数量与位置下的任务 SR，分别测杯子到参考点的距离及试管倾角误差。 |

## 2. 已完成的实验、成功率与命令

### 表 1 · ManiSkill

每格为「本次 SR / 论文 SR」，单位为 %。本次使用 500 条训练示范；常规结果取训练期间最高三次 `success_once` 的均值。三任务均值等权计算。数据重新采集，单卡评估与论文协议有差异。

| 方法 | LiftPegUpright | PickCube | PokeCube | 三任务均值 |
|---|---:|---:|---:|---:|
| DP | 92.67 / 86.33 | 81.00 / 69.33 | 72.33 / 69.67 | 82.00 / 75.11 |
| DiT | 99.00 / 94.67 | 89.00 / 87.33 | 94.00 / 93.00 | 94.00 / 91.67 |
| STC | 74.67 / 72.67 | 64.67 / 65.67 | 90.00 / 91.67 | 76.44 / 76.67 |
| IP | 100.00 / 100.00 | 89.00 / 90.33 | 92.00 / 87.67 | 93.67 / 92.67 |
| IP-RePaint（DiT 上推理） | 93.33 / 95.80 | 91.67 / 82.13 | 80.67 / 62.20 | 88.56 / 80.04 |

Pick IP 的 89.00% 来自修正进度模型状态映射后，300k 权重在 20 个初态 × 5 个掩码上的单次复评，因此 IP 行均值也混有单点结果。Pick STC 的最后一次已存评估在第 295001 次更新。RePaint 只在保留的 DiT 权重中取 Top-3，Lift 的重复权重已去重。表中只对照 SR。[Pick IP 复评协议](scripts/ip_pick_md20261028/README.md) · [联合训练协议](scripts/dit_stc_20261102/README.md)

### 图 4 · ManiSkill

42 个独立掩码策略和 3 个无掩码 DiT 均已完成 100k 更新。下表给出每个任务的 Top-3 SR（%），以及三任务均值与论文图 4 的对照。论文未标数值的点用「未标」表示。随机掩码 0.20 在两幅图中共用同一训练结果。[掩码配置与训练协议](scripts/maniskill_paper_suite_20261102/README.md)

| 配置 | Lift | Pick | Poke | 三任务均值 | 论文 SR |
|---|---:|---:|---:|---:|---:|
| 3D 点 0.02 | 79.58 | 76.67 | 56.67 | 70.97 | 57.0 |
| 3D 点 0.05 | 77.08 | 68.33 | 52.08 | 65.83 | 未标 |
| 3D 点 0.10 | 77.08 | 71.67 | 69.17 | 72.64 | 未标 |
| 3D 点 0.20 | 74.58 | 76.67 | 81.67 | 77.64 | 未标 |
| 3D 点 0.50 | 85.83 | 78.75 | 81.25 | 81.94 | 91.7 |
| 随机 0.02 | 76.25 | 67.50 | 58.75 | 67.50 | 未标 |
| 随机 0.05 | 82.92 | 71.67 | 58.33 | 70.97 | 未标 |
| 随机 0.10 | 81.25 | 70.42 | 56.25 | 69.31 | 未标 |
| 随机 0.20 | 85.00 | 73.75 | 56.67 | 71.81 | 60.0（图 4b） |
| 随机 0.50 | 83.33 | 78.33 | 82.08 | 81.25 | 71.7 |
| 2D 点 0.70 | 99.17 | 80.83 | 83.33 | 87.78 | 82.5 |
| 3D 点 7/15 | 82.08 | 77.50 | 82.50 | 80.69 | 84.2 |
| 朝向 7/15 | 88.75 | 82.08 | 72.92 | 81.25 | 67.5 |
| 7D 位姿 0.20 | 85.00 | 86.67 | 82.50 | 84.72 | 85.8 |
| DiT 无掩码 | 66.67 | 63.75 | 68.33 | 66.25 | 57.2 |

另一次完整重跑修正了 STPM 的 RGB 缩放。Poke 的 3D 点 0.50 从 81.25% 升至 92.08%。论文 91.7% 为三任务汇总值，表中保留同一版协议的三任务结果。

### 表 1 · LIBERO-10 已完成的不同数据规模对照

已完成 1000 示范版 DP、DiT（每任务 100 条，180k 更新）。50 回合列取全部 36 次评估的 Top-3，100 回合列取 5 个复评权重的 Top-3。数据规模与评估初态均有差异，正文设置的完成情况见第 3 节。

| 方法 | 本次 SR，50 回合 | 本次 SR，100 回合 | 论文表 1 SR |
|---|---:|---:|---:|
| DP | 95.33% | 94.00% | 60.00% |
| DiT | 93.33% | 92.67% | 59.67% |

### 运行命令

以下均从仓库根目录执行。ManiSkill 命令使用已配置模拟器的 Python 环境；历史数据划分、进度模型和指定策略权重需从实验机恢复，部分旧权重已清理。各任务的训练与评估流水线会复用已完成节点。

```bash
# 表 1：Lift、Poke 的 DP 与 IP。source-raw 是 solver 轨迹，IP 接收回放后的 RGB 数据。
ms=${ROSE_MANISKILL_ROOT:-"$HOME/code/mam/ManiSkill"}
for task in LiftPegUpright-v1 PokeCube-v1; do
  data="outputs/baselines/md20261028/local_collection/$task/$task/motionplanning"
  python scripts/baselines/md20261028/pipeline.py --task "$task" --gpu 0 \
    --maniskill "$ms" --source-raw "$data/trajectory.h5"
  python scripts/mam_lift_poke_20261101/pipeline.py --task "$task" --gpu 0 \
    --maniskill "$ms" --source "$data/trajectory.rgb.pd_ee_pose.physx_cpu.h5"
done

# 表 1：Pick IP 的 89% 单点，使用原 300k EMA 权重与修正映射。
python scripts/ip_pick_debug_20261101/run_eval.py \
  --checkpoint latest.pt --mode fixed --sources 20 --tag pick_ip300k_fixed100_reproduce

# 第一条流水线训练 DiT、STC；第二条执行 Pick DP500、三任务 RePaint、
# 图 4 的 DiT100 与各掩码训练，并导出图 5 可用检查点的分掩码 SR 和 CE。
for task in LiftPegUpright-v1 PickCube-v1 PokeCube-v1; do
  work="outputs/mam_lift_poke_20261101/$task"
  if [ "$task" = PickCube-v1 ]; then work=outputs/ip_pick_md20261028; fi
  python scripts/dit_stc_20261102/pipeline.py --task "$task" --gpu 0 --maniskill "$ms" --mam-work "$work"
  python scripts/maniskill_paper_suite_20261102/worker.py --task "$task" --gpu 0 --maniskill "$ms" --mam-work "$work"
done

# 图 4：载入修正后的 STPM，重跑 Poke 的 3D 点 0.50。
python scripts/dense_mask_debug_20261108/run_rescaled_policy.py --task PokeCube-v1 --gpu 0 --run fig4_3D_points_0p5

# LIBERO-10 的 1000 示范版：在备有 tmp/libero1000_20261111/launch.py 和数据的 Grogu 环境运行。
bash scripts/train_libero1000_grogu.sh dp
bash scripts/train_libero1000_grogu.sh dit
```

## 3. 剩余未跑或尚缺完整结果的正文实验

| 正文项目 | 剩余工作 | 论文对照目标 |
|---|---|---|
| 表 1，LIBERO-10 | 500 示范正文队列已验证训练和仿真入口；未找到五种方法的正式全程结果。需完成 DP、DiT、STC、两阶段 IP 及基线权重的 RePaint 评估。 | 按左列方法顺序，SR 为 60.00、59.67、50.67、64.67、51.33%；后三项 CE(all) 为 0.060、0.045、0.026。 |
| 表 1，ManiSkill | 需补 Pick IP 修正后的全程 Top-3、RePaint 全程采样及三任务统一口径的 CE(all)。旧 CE 实现按可见维数做了除法，部分记录只有旧 CE。 | STC、IP、IP-RePaint 的三任务 CE(all) 分别为 0.041、0.023、0.014。 |
| 图 4，修正 STPM 后的复核 | 原版训练已齐。修正版 3D 点 0.50 尚缺 Lift、Pick 的完整结果，0.20 和 7/15 尚缺三任务完整汇总。 | 0.50 为 91.7%，7/15 为 84.2%；0.20 仅有图上曲线。 |
| 图 5，分掩码 SR 与 CE 曲线 | 已有 ManiSkill 三任务按掩码的明细。需补齐修正映射后的 Pick IP 和 RePaint 历史检查点、核实论文汇总范围，完成四类 SR 和同口径 CE 曲线对照。 | Mix0 上 IP 为 80.56%；密集 flow 上 STC 为 80.00%；IP 的 CE 约从 0.049 降至 0.022，RePaint 约为 0.014–0.015。 |
| 图 6，Franka 真机 | 仓库中未找到本次摆杯和倒液的逐回合实测记录。需完成 DP/IP 实机试验，记录 SR、终点距离和倾角误差。 | 正文报告参考点 ≥3 时 SR 超过 93%，仅在末端给一个参考点时低于 30%；摆杯距离平均 44.3 mm，倒液倾角误差平均 7.8°。 |

LIBERO-10 的数据划分、两阶段设置与正式执行入口见 [正文队列说明](scripts/libero_paper_suite_20261104/README.md)。
