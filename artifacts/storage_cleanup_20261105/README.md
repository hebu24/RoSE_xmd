# 2026-11-05 LIBERO续训测试产物清理

完整IP模型两阶段恢复测试已通过（阶段1更新1–2，阶段2从checkpoint继续3–4，优化器/调度器均恢复）。正式队列从正式IP90k权重续训，不依赖测试权重。

删除仅限远端 `outputs/libero_resume_smoke_20261104` 中6个模型/优化器safetensors路径；其中phase1和seed有硬链接，按4个唯一inode去重后为 **6,954,601,928 bytes，约6.48GiB**。不将硬链接副本重复计作释放空间。保留测试配置、归一化、训练指标、日志、验收记录，以及仍供评估debug使用的STPM smoke。

删除前确认验收标记、全部硬链接均在删除集合内、没有进程打开这些inode；逐项保存SHA256并再次检查大小/mtime。见 [删除明细](deleted.json)、[原计划](plan.json)和 [限定范围脚本](cleanup_resume_smoke.py)。训练任务、正式模型和数据集未删除。
