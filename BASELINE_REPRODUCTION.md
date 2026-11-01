# ManiSkill DP baseline 复现入口

2026-11-01 核实：takeshi 两项新500-demo DP均完成300k。Lift Top-3 **92.67%**（目标86.33%，+6.34个百分点），Poke **72.33%**（目标69.67%，+2.66个百分点）；最终分别93%和61%。均达到旧记录数值目标，但使用新采集数据和同步评估，不能称为同数据严格复现。原始指标和配置已归档 `artifacts/baselines/results/md500_20261101/`。

2026-10-29 新轮：用户授权按最新指南为 Lift/Poke 重新采集数据，已各采集640条成功solver轨迹；takeshi两卡正在执行回放→500/100划分→新数据smoke→300k训练流水线。Pick不重训，尚无新正式成功率。新参数、代码、启动及监控命令见 [新轮说明](scripts/baselines/md20261028/README.md) 和 [执行记录](scripts/baselines/md20261028/EXECUTION_20261029.md)。新结果与下表旧100-demo结果分开报告。

更新：2026-10-28。Pick 按用户确认视为验证完成；Poke 清理版达到论文数值目标；Lift 继续 debug。所有数字均为 `success_once`，Top-3 为训练期间最高三次评估的均值，不是三个训练 seed 的均值。

| 实验 | 状态 | Top-3 | 论文 DP | 差值（百分点） | 最佳 / 最后 |
|---|---|---:|---:|---:|---:|
| PickCube，空间特征，100k | 验证完成 | 69.58% | 69.33% | +0.25 | 71.25% / 57.50% |
| PokeCube，空间特征，200k，清理尾段 | 达到数值目标，预处理变体 | 74.58% | 69.67% | +4.91 | 77.50% / 70.00% |
| PokeCube，空间特征，200k，原数据 | 对照未达标 | 57.92% | 69.67% | −11.75 | 58.75% / 48.75% |
| LiftPegUpright，空间特征，200k，220步 | 未达标 | 77.08% | 86.33% | −9.25 | 78.75% / 72.50% |

## 完整参数与证据

- [Pick 参数](configs/experiments/baselines/pick_verified.json)
- [Poke 达标版参数](configs/experiments/baselines/poke_trim_verified.json)
- [Poke 原数据对照参数](configs/experiments/baselines/poke_original.json)
- [Lift 当前参数](configs/experiments/baselines/lift_current.json)

每个 JSON 包含从原始 TensorBoard 读取的全部 Args（包括默认值）、训练环境变量、源码位置、原始参数与优化器/扩散过程等代码固定参数。`artifacts/baselines/results/<实验>/` 保留原始指标、动作归一化参数、启动记录、Top-3 和分段训练损失。源码及依赖快照位于 `artifacts/baselines/source/`、`dependencies_remote/`，SHA256 清单会在启动前校验。

Python 包版本保存在 `artifacts/baselines/{local,remote}_environment.json`；远端清单还包含 Pick/Poke 原始和清理版训练/评估文件哈希。数据划分元数据和固定评估初态另存于 `artifacts/baselines/data_metadata/`。本项目仍依赖外部 ManiSkill 和已安装的模拟器环境；模拟器版本未完全对齐论文，不能将数值达标等同于严格协议复现。

共用设置：100 条训练示范、80 个固定 held-out 初态；seed=1；RGB 128×128、PlainConv 保留 8×8 空间布局，输出256维；U-Net [64,128,256]；batch=64；AdamW lr=1e-4，betas=(0.95,0.999)，weight_decay=1e-6；warmup=500 后 cosine；EMA power=0.75；DDPM 100步，squaredcos_cap_v2、epsilon prediction、clip_sample=True。obs/act/pred horizon=2/8/16，pd_ee_pose，CPU物理/GPU渲染与网络；每5000更新评估80回合，4环境。在线状态字段排序修复已包含。

## 启动已完成验证的实验

在项目根目录运行。本机解释器和外部 ManiSkill 路径如下；takeshi 对应 `.venv/bin/python` 和 `/home/hebu/code/ManiSkill`。数据路径相对项目根目录解析。启动器清除继承的 `DP_*`，检查源码与数据哈希，并拒绝覆盖已有 run。

```bash
export BASELINE_PYTHON=/tmp/rose_xmd_fresh.UrBvll/repo/.venv/bin/python
export BASELINE_MANISKILL=/home/hebu/code/mam/ManiSkill

# Pick：100000 updates，160步评估
"$BASELINE_PYTHON" scripts/baselines/run.py \
  configs/experiments/baselines/pick_verified.json \
  --exp-name PickCube_dp_verified_repro_seed1 \
  --maniskill-root "$BASELINE_MANISKILL" --gpu 0 --execute

# Poke：200000 updates，160步评估，使用清理版训练数据
"$BASELINE_PYTHON" scripts/baselines/run.py \
  configs/experiments/baselines/poke_trim_verified.json \
  --exp-name PokeCube_dp_trim_verified_repro_seed1 \
  --maniskill-root "$BASELINE_MANISKILL" --gpu 0 --execute
```

去掉 `--execute` 只校验并输出命令。两条训练命令应分配不同 GPU 或依次执行。新输出为 `outputs/baselines/runs/<exp-name>/`，包括 `train.log`、`resolved_launch.json`、`status.json`、指标和 checkpoint。长时间训练可在 tmux 中运行。

## Poke 清理版的可复现预处理

原训练集100条、21291帧；首次成功后的帧占48.34%。每条轨迹在首次连续6帧成功处截断，得到11456帧，100/100轨迹末帧成功。保留动作前缀和 T+1 个观测，训练示范 ID 不变，评估数据不变。相同训练预算下 Top-3 比未清理版提高16.67个百分点。

当前清理文件已存在，直接复用。只有在重建缺失文件时执行以下命令；脚本拒绝覆盖。新脚本已验证与原实验全部2800个HDF5对象及属性、文件SHA256、JSON元数据一致。

```bash
"$BASELINE_PYTHON" scripts/baselines/trim_poke.py \
  tmp/maniskill/paper/debug/data/PokeCube-v1/train.h5 \
  tmp/maniskill/paper/baseline_round2/data/PokeCube-v1/train.h5
```

原始预处理源码及逐轨迹裁剪清单保存在 `artifacts/baselines/source/trim_poke_original.py` 和 `artifacts/baselines/results/poke_trim_verified/trim_manifest.json`。

## 原始权重和数据保留位置

原始 Pick/Poke 权重在 takeshi：`/home/hebu/code/RoSE_xmd/tmp/maniskill/paper/runs/`；Lift 在本机同项目相对路径。run 名见各参数文件 `original_run`。各 run 的 `checkpoints/` 保留 `best_eval_success_once.pt`、`best_eval_success_at_end.pt`、`latest.pt`；训练时其他编号权重被滚动覆盖，不能声称全部 Top-3 权重仍存在。最佳成功率权重：Pick 60000步，Poke trim 155000步，Poke原始125000步，Lift150000步。

数据仍保留在 `tmp/maniskill/paper/debug/data/<task>/`，Poke 清理数据在 `baseline_round2/data/PokeCube-v1/`。这些目录、原始权重和环境均为有效复现资产，不要按临时文件清理。此轮未重训或覆盖已验证实验。

Pick 最佳权重的三个采样 seed 历史复评66.25/72.50/57.50%，作为波动记录保留；按用户决定不再作为继续调试 Pick 的阻碍。

Lift 最新诊断与下一步见 [诊断记录](artifacts/baselines/results/lift_diagnostics/REPORT.md)。
