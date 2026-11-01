# Pick IP STPM 在线状态映射修复与复评

2026-11-01；沿用已完成的正式 STPM100k、IP300k，不改权重、训练数据或超参。

## 已定位原因

`ordered_obs.py` 将在线 agent/extra 按 key 递归排序，实际29维 state布局为 qpos9、qvel9、goal_pos3、is_grasped1、tcp_pose7。原 trainer 配置 STPM 映射时却读取未包装环境的 raw_obs，其 extra 顺序为 is_grasped、tcp_pose、goal_pos，导致对已排序 state 再次错误重排。

本目录 `source/train_mam.py` 在 `IP_FIXED_STPM_LAYOUT=1` 时，对配置映射用的 raw_obs 的 agent/extra 做同样排序；不改变相机顺序。`check_state_mapping.py` 在seed0/42/100实际环境中对照原始字段，旧映射最大绝对误差分别约0.973/0.986/1.005，修复后均0。证据：`outputs/ip_pick_debug_20261101/state_mapping_check.json`。在线与离线归一化另已对齐验证，排除此处数值误差。

这是在线评估路径错误，旧60次成功率不能再解释为训练后期退化。STPM验证MSE不受这个在线映射错误影响；原始资产完整保留。

## 已完成配对

同一300k EMA权重、seed1、4源示范×5mask=20回合、horizon160：

| 状态映射 | success_once | success_at_end | CE(all) |
|---|---:|---:|---:|
| 旧映射 latest_stpm20_v2 | 0% | 0% | 0.086700 |
| 修复 latest_fixed20 | 75% | 70% | 0.025264 |

修复后进度预测可从接近0推进至接近1，原先抓住后停在桌面附近的轨迹开始正常抬起。20回合仅是诊断，不替代论文目标90.33%的正式比较。

## 100回合复评已完成（2026-11-02核实）

队列2026-11-01 08:07:51 +08正常完成，四项均退出0。

| 权重步数 | success_once | success_at_end | CE(all) |
|---|---:|---:|---:|
| 300000 | 89% | 83% | 0.028189 |
| 10000 | 65% | 22% | 0.044795 |
| 15000 | 75% | 49% | 0.037635 |
| 20000 | 83% | 55% | 0.036514 |

最终权重比修复前0%恢复至89%。该单点与论文Top-3 90.33%口径不同，不能宣称严格复现或恢复完整Top-3。

### 复评协议

入口 `queue_eval.py` 依次复评 latest.pt(300k)、top_10000.pt、top_15000.pt、top_20000.pt；每个20源×5mask=100回合，沿用正式评估初态选择、seed1、160步、STPM预测进度和原模型。启动后独立于聊天窗口运行，失败即停止，状态含源码hash和逐项指标。

```bash
/tmp/rose_xmd_fresh.UrBvll/repo/.venv/bin/python scripts/ip_pick_debug_20261101/queue_eval.py
```

**当前已完成，不要重复执行。** 状态：`outputs/ip_pick_debug_20261101/fixed100_queue.status.json`；各run完整结果：`outputs/ip_pick_debug_20261101/runs/<tag>/eval_metrics.jsonl`；日志：`outputs/ip_pick_debug_20261101/<tag>.log`。

评估专用入口只加载一源的4个训练mask副本以节省内存，不运行训练；归一化仍读取原完整数据。显式载入保存的EMA权重，并重建EMA影子避免评估helper覆盖成初始化参数。`total_iters=1/eval_freq=1/save_freq=0`仅用于单次复评入口，不是训练超参变化。正式100回合不再保存重复checkpoint或单权重Top-3。

只有四个保留权重可复评，不能将它们的最高三项冒充修复后完整60次评估的Top-3。`mode=time`仅是未运行的时间进度诊断选项，不用于正式结果。首次 `latest_stpm20` 因诊断脚本名字遮蔽 evaluate 包而失败，已将入口改名run_eval.py；有效旧映射对照是 `latest_stpm20_v2`。

单卡global128、论文历史6卡global batch未知、重新训练STPM、新回放数据、全600源统计归一化等原协议差异，仍见 `../ip_pick_md20261028/README.md`。

## takeshi 已完成

新500-demo DP均完成300k；Lift Top-3=92.6667%，Poke=72.3333%，目标分别86.33%/69.67%，达到数值目标。末次分别93%/61%。使用新采集数据，不声称同数据严格复现。原始指标、状态、protocol、数据manifest已取回 `artifacts/baselines/results/md500_20261101/`；其他GPU任务未干预。
