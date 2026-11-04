# 2026-11-03 存储清理记录

范围：本机 RTX 4070 Laptop 与 takeshi 两张 RTX 4090，共两台主机、三张卡。用户授权清理废弃输出。

| 主机 | 删除文件数 | 删除文件合计 | 核查时可用空间 |
| --- | ---: | ---: | ---: |
| 本机 | 23 | 10.13 GiB | 25.1 GiB |
| takeshi | 94 | 76.23 GiB | 786.2 GiB |

合计删除 86.36 GiB。文件大小按字节统计；磁盘可用空间同时受训练写入及其他进程影响，不把其他空间变化归因于此次清理。

## 删除范围

- 本机：已完成的 IP/STPM/DiT/STC smoke 权重、Pick 20 回合诊断评估产生的重复 checkpoint，以及旧 smoke checkpoint，共 23 个文件。
- takeshi：已完成的 Lift/Poke DP500 训练中，10000–290000 步的纯数字命名训练恢复快照，共 58 个；每个任务全部 20 个 eval 权重、两个 best 权重、300000.pt 最终恢复点均保留。
- takeshi：已完成/废弃的 DP、MAM、STPM、单 mask smoke 权重，共 36 个。

正式数据、STPM 权重、当前训练权重、DiT 后续 RePaint 所需模型、日志、配置和评估指标均保留。smoke checkpoint 已删除，后续查证 smoke 成功应读取 .done、日志、指标或 VALIDATED.json；需要重做 smoke 时重新运行脚本。

## 核验与审计

删除前检查目标为清单内普通文件、大小未变化且未被进程打开，逐个计算 SHA256 后删除；清理目录留有 CLEANED_20261103.json。

- [本机删除明细](local_deleted.jsonl)、[清理计划](local_plan.json)、[关键文件与进程核验](local_summary.json)
- [takeshi 删除明细](remote_deleted.jsonl)、[清理计划](remote_plan.json)、[空间统计](remote_summary.json)、[保留权重与进程核验](remote_verification.json)

核验时间：2026-11-03T05:12:32.670894+08:00。本机 Pick STC 训练 PID 3310012，takeshi Lift/Poke MAM 训练 PID 3210346/3203379 存活；三张卡继续运行。对应 supervisor、后续 DiT/STC 及正文补全等待 worker 均存活，本次未停止或重启训练。
