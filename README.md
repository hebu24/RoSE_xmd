# RoSE

## 自动巡检及 LIBERO 队列：2026-11-04

已设置本窗口每小时整点Codex巡检，首次真实投递测试成功；下一次11:00（上海时区）。本机需开机、用户服务和Codex登录可用；直到正文仿真实验验收与归档完成才停止。详情见 [定时维护](docs/codex/SIMULATION_AUTOMATION.md)。

LIBERO的500训练/100官方评估数据、独立环境、DP/DiT/STC/两阶段IP/RePaint配置及两条GPU队列已部署；正式训练等待ManiSkill队列完成和部署测试通过，当前不算已开训。参数、差异、运行命令见 [LIBERO队列README](scripts/libero_paper_suite_20261104/README.md)。本次新增清理约32.69 GiB，保留必要权重及后续依赖，见 [清理审计](artifacts/storage_cleanup_20261104/README.md)。

10:15 +08实测：Pick DP500完成，Top-3 **81%**（论文69.33%，超过目标并保留协议差异），4070已接DiT RePaint配对评估；Lift IP完成，Top-3 **100%**（论文100%，SR近似通过），GPU0已接Lift DiT；GPU1 Poke DiT评估到285k/300k，当前Top-3 **94%**，尚不能按最终结果验收。原始快照在 `artifacts/libero_deployment_20261104/{local,remote}_status_now.json`。

## ManiSkill 复现核查：2026-11-04

按论文表1的 `success_once` 对照：已完成实验与论文相差不超过 **3 个百分点**记为近似通过；明显超过目标的单列为“超过目标”，保留数据/协议差异；未完成训练只报告中途成绩，不据此重启。该阈值是本轮工程验收约定，不是论文的统计检验。以下为SR验收，不代表CE、图4/图5全部完成。

| 已完成实验 | 本次 SR | 论文 SR | 差值（百分点） | 结论 |
|---|---:|---:|---:|---|
| Pick DiT500 | 89.00% | 87.33% | +1.67 | 近似通过 |
| Pick STC500 | 64.67% | 65.67% | −1.00 | 近似通过；评估步数记录差异见下文链接 |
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
