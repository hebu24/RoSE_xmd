# RoSE

## 2026-11-13：按用户要求清理 takeshi 旧实验输出

已删除 3,209 个旧权重／训练数据文件，文件总大小约 354.85 GB（330.48 GiB）；保留并逐文件校验 17,503 个结果、配置、日志、曲线和评估轨迹文件（约 1.18 GB）。约 313 MB 的压缩记录备份在 takeshi 和本机各存一份。正在运行的 `outputs/libero1000_20261111` 完整排除，HAMSTER 小时巡检已停用。此次为存储清理，不代表所有论文实验完成；以下历史记录中的旧权重／数据路径可能已失效，不能直接续训或复评。清单及校验见 [清理记录](artifacts/storage_cleanup_20261113/completed.json) 和 [完整文件清单](artifacts/storage_cleanup_20261113/manifest.json)。

## 最新巡检：2026-11-09 01:00 +08

Poke修复dense.5完整100k已完成，Top3=92.08%（原81.25%，+10.83pp），6权重与20次评估审计通过；已自动接上.2约10k。4070 Pick约45k，GPU0 Lift.2约25k，均正常。Lift/Pick离线验证全部完成。新增Lift dense.5完整重跑排在其.2和7/15后，保证三任务修复协议齐全；LIBERO继续等待验收。 [完整指标、曲线、审计与命令](artifacts/reproduction_check_20261109/hourly_0100/README.md)。

## 已完成结果及部署：2026-11-05 00:00 +08

Poke DiT500已完成，Top-3 **94%**（论文93%）；Lift IP **100%**（论文100%），SR近似通过。Lift DiT **99%**（94.67%）、Pick DP500 **81%**（69.33%）记录为超过目标，并保留协议差异。4070正跑Pick图4专属STPM，takeshi两张4090正跑Lift/Poke STC。完整结果、原始证据和复现命令见 [本轮核查](artifacts/reproduction_check_20261105/README.md)。

[LIBERO全部正文队列](scripts/libero_paper_suite_20261104/README.md)已部署并通过训练、实际仿真、RePaint和两阶段续训验证，两条worker等待ManiSkill正文队列完成后接续，尚未开始正式LIBERO训练。固定50/100评估、单卡和历史参数差异均分别记录。

本窗口每小时整点巡检程序运行中（上海时区）；本机需开机、用户服务与Codex登录可用，投递和实际巡检分别记录。见 [定时维护](docs/codex/SIMULATION_AUTOMATION.md)。清理已审计：[11月4日约32.69GiB](artifacts/storage_cleanup_20261104/README.md)、[11月5日新增约6.48GiB](artifacts/storage_cleanup_20261105/README.md)。

## ManiSkill 复现核查：2026-11-04

按论文表1的 `success_once` 对照：已完成实验与论文相差不超过 **3 个百分点**记为近似通过；明显超过目标的单列为“超过目标”，保留数据/协议差异；未完成训练只报告中途成绩，不据此重启。该阈值是本轮工程验收约定，不是论文的统计检验。以下为SR验收，不代表CE、图4/图5全部完成。

| 已完成实验 | 本次 SR | 论文 SR | 差值（百分点） | 结论 |
|---|---:|---:|---:|---|
| Pick DiT500 | 89.00% | 87.33% | +1.67 | 近似通过 |
| Pick STC500 | 64.67% | 65.67% | −1.00 | 近似通过；评估步数记录差异见下文链接 |
| Lift STC500 | 74.67% | 72.67% | +2.00 | SR近似通过；完整300k，legacy CE单列，见最新归档 |
| Poke STC500 | 90.00% | 91.67% | −1.67 | SR近似通过；legacy CE单列，见最新归档 |
| Poke IP500 / MAM | 92.00% | 87.67% | +4.33 | 超过目标，保留新数据与单卡协议差异 |
| Lift DP500 | 92.67% | 86.33% | +6.34 | 超过目标，保留新数据与协议差异 |
| Poke DP500 | 72.33% | 69.67% | +2.66 | 近似通过 |
| Pick IP500，修复复评 | 89.00% | 90.33% | −1.33 | 用户已接受；本次为300k单点，论文为Top-3 |
| Pick DP100，历史结果 | 69.58% | 69.33% | +0.25 | 用户已接受；500-demo版本现已完成，见上方更新 |

除明确标注外，本次SR均为训练期间最高三次评估的平均值。03:01 +08核查时，本机4070运行Pick DP500（约164k/300k）；takeshi GPU0运行Lift IP（约265k/300k，当前Top-3 100%，论文100%），GPU1运行Poke DiT（约117k/300k，当前Top-3 83.33%，论文93%）。后续DiT/STC、RePaint及42项单mask训练继续原队列。当前没有已完成且明显低于论文目标的实验，因此未重复启动已通过训练。

完整原始指标快照、判定依据、STC步数/最终保存修复，以及可直接运行的复现命令见 [本轮核查 README](artifacts/reproduction_check_20261104/README.md)。新入口 [reproduce_maniskill_protocol.py](scripts/reproduce_maniskill_protocol.py) 直接读取已保存的全部训练参数、默认只打印命令，执行时要求独立新输出目录。

ManiSkill 论文 baseline 的验证结果、完整参数与启动命令见 [BASELINE_REPRODUCTION.md](BASELINE_REPRODUCTION.md)。

Pick IP 已按用户决定作为近似恢复结果归档：修复STPM在线状态映射后，300k权重100回合成功率89%（论文Top-3为90.33%，口径不同）。复现命令见 [Pick IP README](scripts/ip_pick_md20261028/README.md)。三任务DiT/STC的参数、六项队列和监控见 [DiT/STC README](scripts/dit_stc_20261102/README.md)。 ManiSkill正文表1/图4/图5的缺项、42个单mask训练及完整排队清单见 [正文实验补全](scripts/maniskill_paper_suite_20261102/README.md)。

RoSE is a unified MAP/IP framework for ManiSkill, LIBERO/LeRobot, and Franka
workflows. The simulator and robot projects are external integrations; they
are not vendored into `third_party/`.

## One-command setup

Install `uv`, clone this repository, and run:

```bash
git clone https://github.com/hebu24/RoSE_xmd.git
cd RoSE_xmd
bash scripts/setup_env.sh
```

The command creates `.venv`, installs RoSE with the `all` dependency profile,
installs ManiSkill and LeRobot from the default sibling paths when they exist,
runs `uv pip check`, import checks, and the test suite. It is safe to run again;
`uv` reuses the environment and only updates what is needed.

The default profile uses Python 3.12 because the current LeRobot integration
requires Python >=3.12 and the ManiSkill `mplib` dependency currently has no
Python 3.13 wheel. A minimal environment for unit tests can
be created with:

```bash
bash scripts/setup_env.sh --profile core --no-external
```

Other profiles are `sim` (PyTorch, ManiSkill/LIBERO dependencies) and `real`
(PyTorch and Franka data dependencies). Use `--python 3.12` or
`--venv /path/to/venv` to select them explicitly. Add `--no-external` when the
external repositories are not available locally.

## External repositories

The setup command looks for:

```text
$HOME/code/mam/ManiSkill
$HOME/code/mam/lerobot_mam
```

Override these locations before setup if needed:

```bash
export ROSE_MANISKILL_ROOT=/path/to/ManiSkill
export ROSE_LEROBOT_ROOT=/path/to/lerobot_mam
export ROSE_MASKED_ACTION_ROOT=/path/to/Masked-Action-Model
bash scripts/setup_env.sh
```

`Masked-Action-Model` is a source-only integration and is checked by the
runtime when its commands are used. The setup script does not copy external
source into this repository.

## Running and diagnosing

After setup, activate the environment or let the scripts automatically use
`.venv`:

```bash
source .venv/bin/activate
bash scripts/eval_ip_maniskill.sh --dry-run
bash scripts/eval_ip_libero.sh --dry-run
bash scripts/infer_ip_franka.sh --dry-run
```

`setup_env.sh` fails on a dependency conflict (`uv pip check`), failed imports,
or failed tests. A missing NVIDIA driver is reported by the PyTorch check but
does not prevent CPU installation; GPU simulation still requires a working
driver and compatible CUDA runtime.

## Repository layout

- `src/rose/core`: contracts, interfaces, configuration, and shared types.
- `src/rose/data`: datasets, masks, MAP windows, normalization, and action spaces.
- `src/rose/envs`: environment adapters for ManiSkill, LIBERO, and Franka.
- `src/rose/integrations`: external repository discovery and command builders.
- `src/rose/models`: IP, diffusion, RePaint, and encoder modules.
- `src/rose/progress`: progress estimators and window construction.
- `src/rose/runtimes` and `src/rose/cli`: train/evaluate/infer/preprocess entry points.
- `configs`: shared, simulation, and real-robot YAML configurations.
- `scripts`: reproducible command wrappers.
