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

## 2. 已完成实验结果

### 表 1 · ManiSkill

500 条训练示范。每格为「复现 / 论文」成功率（%）。复现取各任务成功率最高三轮的均值（Top-3），再对三任务等权平均。[最佳权重与成绩索引](outputs/rose-paper-dec10/results.json)

| 方法 | LiftPegUpright | PickCube | PokeCube | 三任务均值 |
|---|---:|---:|---:|---:|
| DP | 92.67 / 86.33 | 81.00 / 69.33 | 72.33 / 69.67 | 82.00 / 75.11 |
| DiT | 98.33 / 94.67 | 93.67 / 87.33 | 90.67 / 93.00 | 94.22 / 91.67 |
| STC | 73.00 / 72.67 | 65.33 / 65.67 | 91.00 / 91.67 | 76.44 / 76.67 |
| IP | 99.67 / 100.00 | 91.33 / 90.33 | 96.00 / 87.67 | 95.67 / 92.67 |
| IP-RePaint（DiT 上推理） | 99.00 / 95.80 | 92.67 / 82.13 | 88.33 / 62.20 | 93.33 / 80.04 |

控制误差 CE(all) 采用最近点 L2。两种选点方式均先按任务计算，再取三任务均值。

| 方法 | 按 SR 最高三轮取 CE | 按 CE 最低三轮取 CE | 论文 CE(all) |
|---|---:|---:|---:|
| STC | 0.1607 | 0.1246 | 0.041 |
| IP | 0.0844 | 0.0704 | 0.023 |
| IP-RePaint | 0.0054 | 0.0038 | 0.014 |

### 图 4 · ManiSkill 掩码对照

每任务 100 条训练示范，每轮评估 80 回合。表内为 Top-3 SR（%），末三行为修正 STPM 的 RGB 缩放后的复核结果。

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
| 3D 点 0.20（修正） | 77.92 | 77.92 | 91.25 | 82.36 | 约 86.6（图 4a） |
| 3D 点 0.50（修正） | 85.42 | 79.17 | 92.08 | 85.56 | 91.7 |
| 3D 点 7/15（修正） | 87.08 | 73.33 | 95.00 | 85.14 | 84.2 |

### 图 5 · ManiSkill 分掩码结果

各任务按总体 SR 选 Top-3，再对三任务等权平均。最后一列为 300k 权重在全部掩码上的最近点 L2。

| 方法 | 3D 点 SR（%） | 7D 位姿 SR（%） | 2D/3D flow SR（%） | Mix0 SR（%） | 300k CE |
|---|---:|---:|---:|---:|---:|
| STC | 62.78 | 40.00 | 94.72 | 90.00 | 0.1600 |
| IP | 96.67 | 92.22 | 96.11 | 97.22 | 0.0882 |
| DiT（普通） | 94.44 | 95.00 | 99.17 | 94.44 | 0.0983 |
| IP-RePaint | 94.44 | 89.44 | 94.72 | 93.33 | 0.0060 |

### 表 1 · LIBERO-10 数据规模对照

复现使用 1000 条示范，论文正文使用 500 条。50 回合列在全部 36 轮中取 Top-3，100 回合列在 5 个复评权重中取 Top-3。

| 方法 | 本次 SR，50 回合 | 本次 SR，100 回合 | 论文表 1 SR |
|---|---:|---:|---:|
| DP | 95.33% | 94.00% | 60.00% |
| DiT | 93.33% | 92.67% | 59.67% |

### 表 1 · LIBERO-10，500 条示范（修正版）

每轮固定 50 回合，SR 取成功率最高三轮的平均值，CE(all) 单独取最低三轮的平均值。DP、DiT 各有 40 轮；IP 使用第二期 18 轮。论文只给出一行 RePaint，未逐一列出各底座的成绩。

| 方法 | 本次 Top-3 SR | 论文普通 SR | 本次 CE(all) | 本次 RePaint SR | 本次 RePaint CE(all) |
|---|---:|---:|---:|---:|---:|
| DP | 99.33% | 60.00% | 0.04050 | 71.33% | 0.01517 |
| DiT | 91.33% | 59.67% | 0.05329 | 70.67% | 0.02039 |
| IP | 95.33% | 64.67% | 0.03863 | 70.00% | 0.02674 |

论文 IP 的普通 CE(all) 为 0.045；论文 RePaint 行为 51.33% 和 0.026。DP、DiT、IP 的普通 SR 均高于原文。STC 待完成后补入。

## 3. 复现命令

在 Grogu 已分配的 GPU 作业内运行。下列仓库脚本从项目根目录执行，使用已配置的模拟器环境和对应数据。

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

# Pick IP：固定状态映射重训；第二条命令复评历史 300k 权重。
python scripts/ip_pick_debug_20261101/train_fixed.py --tag PickCube_ip500_fixed_retrain --execute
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
```

Grogu 正文部署的入口如下。ManiSkill 使用各任务回放数据；LIBERO 使用 500 示范和已完成的 10 个 STPM，IP 第二阶段读取第一阶段的 90k 权重。

```bash
cd ~/rose-paper-dec10
for task in LiftPegUpright-v1 PickCube-v1 PokeCube-v1; do
  bash ops/ms_train.sh joint "$task"  # 表 1、图 5 的联合训练
  bash ops/ms_train.sh fig4 "$task"  # 图 4 修正版
done
for method in dp dit stc ip_random ip_refmix; do
  bash ops/job.sh policy "$method"
done

# LIBERO-500 修正版，每种方法占一张卡。DP、DiT 从第 1001 步起用微批 32（有效批次 128）；
# STC 从第 3001 步、IP 第一期从第 4001 步起用微批 24（有效批次 96）。
# DP 95k、DiT 90k、STC 105k、IP 第二期 117k 断点后启用无损帧缓存和 8 个加载进程。
bash ops/repair-dec20/run.sh dp  # dit、stc、ip_random、ip_refmix 同入口

# LIBERO-10 的 1000 示范对照使用独立部署
cd ~/RoSE_xmd
bash scripts/train_libero1000_grogu.sh dp
bash scripts/train_libero1000_grogu.sh dit
```

### LIBERO-500 代码位置

| 用途 | 入口 |
|---|---|
| 训练和断点恢复 | [run.sh](ops/repair-dec20/run.sh) 启动 [train.py](ops/repair-dec20/train.py)，后者校验已有断点、选择微批大小并启动训练。 |
| 数据修复与加速 | [dataset.py](ops/repair-dec20/dataset.py) 修复示范对齐；[fast_frames.py](ops/repair-dec20/fast_frames.py) 和 [train_cached.py](ops/repair-dec20/train_cached.py) 实现节点本地帧缓存。 |
| 本批次验收与资源回收 | [reconcile_dec24.py](tmp/grogu_paper/reconcile_dec24.py) 核对完成回执和逐轮评测，计算 Top-3 指标，并管理这批实验的 Slurm 分配。历史迁移脚本 `switch_once.py` 和 `transfer-dec21.py` 含当时的作业编号。 |
| Takeshi 归档 | [归档入口](tmp/grogu_paper/events/archive_batch.sh) 调用已完成方法和低空间归档脚本；[systemd 配置](ops/repair-dec20/systemd/) 提供对应定时器。 |

## 4. 待完成实验

| 正文项目 | 待完成项 |
|---|---|
| 表 1 · LIBERO-10，500 示范 | 修正版 DP、DiT、IP 已完成。待 STC 达到 300k 后核对 150 轮评测并汇总 Top-3 SR 和 CE(all)。 |
| 图 5 · LIBERO-10 与跨套件汇总 | 完成 LIBERO 的分掩码 SR 与 CE 曲线，再与已完成的 ManiSkill 结果等权汇总。 |
| 图 6 · Franka 真机 | 待取得授权设备或逐回合实测记录，汇总 DP、IP 在摆杯和倒液任务上的 SR、终点距离及倾角误差。 |
