# LIBERO-10 正文复现队列（2026-11-04）

2026-11-09 01:00：Poke修复dense.5完整100k已完成，Top3=92.08%（原81.25%，+10.83pp），6权重与20次评估审计通过；已自动接上.2约10k。4070 Pick约45k，GPU0 Lift.2约25k，均正常。Lift/Pick离线验证全部完成。新增Lift dense.5完整重跑排在其.2和7/15后，保证三任务修复协议齐全；LIBERO继续等待验收。 [证据](../../artifacts/reproduction_check_20261109/hourly_0100/README.md)。

2026-11-06 20:00实测：两service active、worker WAITING，远端READY=true、MANISKILL_COMPLETE=false。部署已全部验证，ManiSkill原队列正常推进，继续等待全部前置，无需重复smoke或提前训练。[本轮证据](../../artifacts/reproduction_check_20261106/hourly_2000/README.md)。

2026-11-05更新：DEPLOYMENT_READY已由 `validate_deployment.py` 在12项检查通过后生成，456份源码/配置已哈希归档；两条worker已重载最新代码，保持WAITING。包括STPM训练、DP/DiT/STC/IP真实batch更新、四种实际仿真与baseline/IP配对RePaint、short0覆盖和native两阶段resume。证据 [validation.json](../../artifacts/libero_deployment_20261104/validation.json)，环境锁定 [freeze](../../artifacts/libero_deployment_20261104/requirements.freeze.txt)，原仓库commit及隔离修改见 [SOURCE](../../artifacts/libero_deployment_20261104/SOURCE.json) / [patch](../../artifacts/libero_deployment_20261104/runtime.patch)。

额外修复：历史baseline `init_states=false` 在固定参考评估时会忽略给定初态，本队列统一显式true；重建评估处理器时应用与训练相同的ImageNet图像统计。固定初态下重新验证DP/DiT/IP plain+RePaint成功运行；0%两步smoke不作性能结论。评估动作/参考/mask保存NPZ供CE复核。每节点启动前等待足够空闲显存（STC12000MiB，STPM6000，其余8000），不会停止其他项目。

依据用户的[20261028说明](../../docs/codex/实验训练指令汇总_20261028.md)及[完整论文](https://arxiv.org/html/2610.23002v1)，只新增正文实验。附录中的实施细节用于解释正文设置，不新增附录专属消融。ManiSkill全部队列完成后才释放正式LIBERO训练；当前部署验证记录在 `artifacts/libero_deployment_20261104`，不能把smoke算论文结果。

## 参数与任务

| 方法 | updates | 全局batch | LR | 骨干 | 论文SR / CE(all) |
|---|---:|---:|---:|---|---|
| DP | 200k | 128 | 1e-4 | U-Net [512,1024,2048] | 60.00% / — |
| DiT | 200k | 128 | 1e-4 | hidden1408/layers9/heads8 | 59.67% / — |
| STC | 300k | 96 | 1e-4 | U-Net，全轨迹600×7展平条件 | 50.67% / .060 |
| IP阶段1 | 0→90k | 96 | 1e-4 | U-Net，random masks | — |
| IP阶段2 | 90→180k | 96 | 1e-4 | 同模型/优化器续训，四类refmix | 64.67% / .045 |
| baseline RePaint | 无新增训练 | — | — | DP/DiT各自配对推理 | 51.33% / .026，来源差异见下 |

共同：seed1000，obs/horizon/action=2/32/15，双128RGB、14Dstate，DDPM100步，轻量语言Transformer，Adam β=.95/.999、wd1e-6、clip10、warmup500+cosine，关闭图像增强。STPM每任务单独训练：768/8层/12头、obs6/gap2、冻结CLIP、seed42、split_seed0；重新训练10000步/batch32/LR1e-4。后者预算取当前代码默认值，历史预算和权重缺失，不声称严格相同。

`build_configs.py`从MD三个完整JSON直接提取并适配路径，所有字段差异保存为 `configs/*.changes.json`。单卡使用microbatch1累积，优化器每128/96样本更新一次；BatchNorm及随机数顺序与历史4卡每卡32/24不同。实际完整模型参数量DP282.40M、DiT283.66M、STC523.24M、IP289.76M，采用现有0.5.2实现，不把历史其他版本的参数量当作实测。

IP前90k使用180k总预算cosine调度，原第一阶段调度无法恢复；第二阶段完整继承优化器/调度器状态，不能误写成从零训练。STC按MD use_sc配置使用U-Net，论文实现描述中的DiT措辞有差异，保留记录。

## 数据与评估口径

远端独立环境 `.venv-libero`（Python3.12、torch2.8.0/torchvision0.23/torchcodec0.7），不改变ManiSkill环境。代码快照 `artifacts/libero_runtime_20261104/lerobot`（LeRobot0.5.2，历史0.5.1），原外部仓库不修改。

数据 `hebu2024/libero10_mam` 固定revision `77040d298d409d32a9c05b3fc27dcc5decf591ec`；assets `lerobot/libero-assets` revision `0b3ea86be5fe169d0fd036ae63d1070ec09e90f6`。本地目录 `data/libero_paper_20261104`，保留download_manifest和PREPARED/split_audit。500训练源每task50条；官方100评估源每task10条。绝对动作作为标签，训练前变换chunk-relative；CE用训练集绝对动作min/max归一化。

新预处理每个训练源固定一种mask，task内轮换2D flow、3D flow、20% 3D points、20% 7D poses；评估另含Mix0（denseXY加随机1个7D和3个XYZ点）。它对应历史500条refmix容器的一源一mask重建，**不是**已核实历史逐示范mask采样或正文一源多mask增强的完全相同实现。原始下载数据不改，新的parquet原子替换硬链接，images嵌在parquet中。

训练期间固定50回合（每task5、每mask1）依MD；DP/DiT/IP每5k、STC每2k评估。完整100条数据的保留checkpoint复评单列，不能和50回合混合或冒充全训练曲线。50源初始状态与训练集原始状态哈希无交集；哈希不能证明其他潜在近似重复。

每次评估记录SR、逐task/逐mask、CE(all)/CE(success)，以及论文最近点L2和旧除可见维数CE两种，名称区分；不为接近目标择口径。普通DP/DiT的CE仅诊断，不填论文无CE的格子。DP/DiT和IP每次评估另做同初态、同seed RePaint，生成真实训练曲线。STC没有新增RePaint变体。

正文说RePaint施加baseline DP/DiT，MD§3.4却使用MAM125k权重且修复后42%，51.33%来源未核实。因此baseline两组和IP125k诊断独立保存，不选择更接近目标者冒充唯一复现。short0修复：推理处理器产生31步覆盖窗口，网络仍用0维短窗条件；每次扩散及最终干净动作覆盖，不扩张模型。

保留普通/paired SR Top-3、最低CE Top-3、latest及IP125k；完整评估JSONL/配置/日志保留，其他checkpoint由明确保留规则清理。Top-3 SR和最低CE均值分开，未完成训练不判失败。与目标差≤3个百分点仅是本轮SR工程近似验收，不代表数据/CE完全复现。

## 排队与命令

GPU0：STPM任务0–4 → 等10个STPM完成 → DP → STC。GPU1：STPM任务5–9 → 等10个STPM完成 → DiT → IP90k → IP180k。各方法完成后，对全部保留checkpoint跑100回合审计。每节点有日志、done，worker用文件锁防重复，失败写FAILED并等待巡检debug，避免反复覆盖坏run。

```bash
# 远端（takeshi）
cd /home/hebu/code/RoSE_xmd
systemctl --user status rose-libero-gpu0.service rose-libero-gpu1.service
cat outputs/libero_paper_suite_20261104/lane{0,1}.status.json
# 配置重建（只生成，不启动训练）
.venv-libero/bin/python scripts/libero_paper_suite_20261104/build_configs.py
# worker的完整启动命令，通常由已安装systemd服务运行，不重复手动启动
.venv-libero/bin/python scripts/libero_paper_suite_20261104/worker.py --gpu 0
.venv-libero/bin/python scripts/libero_paper_suite_20261104/worker.py --gpu 1
```

本机 `rose-libero-barrier.timer` 每10分钟只读三项ManiSkill正文worker的状态，全为PIPELINE_DONE且`artifacts/simulation_monitor/maniskill_repairs.json`中的新增修复均resolved并附证据后写远端 `MANISKILL_COMPLETE.json`。还必须存在验证完成标记 `DEPLOYMENT_READY.json` 才能开训；**不能为了启动而跳过验证写标记**。两个远端服务目前已启用、等待。

每小时Codex继续本窗口的设置、手动检查/停止方法见 [自动巡检说明](../../docs/codex/SIMULATION_AUTOMATION.md)。全部仿真实验验收归档前不写COMPLETE。清理审计见 [11月4日清理](../../artifacts/storage_cleanup_20261104/README.md)。
