# ManiSkill BiCE 评测

使用现有 checkpoint，固定 takeshi GPU1。三任务 × IP/STC/DiT-RePaint × 五种参考配置 × 每组50条，共2250条正式 rollout；不训练 policy。

```bash
.venv/bin/python -u scripts/rebuttal_bice_20261108/run_queue.py
.venv/bin/python scripts/rebuttal_bice_20261108/report.py
```

队列先做 PickCube 三方法各10条冒烟测试（不计正式结果），再逐任务评测。正式评测25环境并行，每种参考配置复用同一批50个源初态。完成批次可恢复；已完成方法跳过。输出位于 `outputs/rebuttal_bice_20261108/`。

- `manifest.json`：权重及脚本SHA256、初态、参考配置、归一化、评测协议。
- `batch_*/source_*.npz`：逐步动作、STPM progress、state、参考和mask。
- `batch_*/episodes.json`：每条轨迹及每个参考的匹配位置与误差。
- `summary.json`：每种配置与总体统计；置信区间按源初态分组重采样。
- `report.py`：验证每组50条、方法间参考与初态相同，从全部NPZ重算指标后输出 `RESULTS.md`、CSV及 `summary_all.json`。

BiCE 按 `docs/Rebuttal.md` 的双向匹配计算，空间项为统一参考归一化下的 RMS(diff/2)。STPM 在每个动作执行前根据因果观测历史计算；冻结CLIP特征缓存与原生STPM在第0/8步核验。无动作块进度插值。原 CE 同时保存论文L2和历史按可见维数归一化版本，默认表格使用论文L2。

IP沿用Problem1的固定权重。STC与DiT-RePaint使用已有 `best_eval_success_once.pt`，不根据本轮结果重新选择。STC仍为原有整轨迹flattened条件；RePaint是baseline DiT的推理变体（j=0,r=0），不是IP权重。BiCE基于预测progress，不是独立语义真值，也不保证全局顺序。
