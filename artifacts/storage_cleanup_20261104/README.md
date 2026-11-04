# 2026-11-04 已归档冗余产物清理

本轮用户授权清理已验证归档实验的冗余output及不用数据，不影响活动训练和后续依赖。

| 主机 | 删除条目 | 文件字节合计 | 内容 |
|---|---:|---:|---|
| 本机4070 | 7（5文件、2内部符号链接） | 226,071,766（0.211 GiB） | 旧Pick预处理验证HDF5；正式图4worker会从原始数据生成自己的输入 |
| takeshi两张4090 | 36文件 | 34,873,411,423（32.478 GiB） | 完成Lift/Poke DP的34个非Top-3评估权重、已验证2-update STC smoke的2个权重 |

保留每个已归档DP的Top-3、300000最终恢复点及两个best；保留全部活动数据、STPM和DiT/RePaint等后续依赖。文件删除前检查大小/mtime、进程打开的inode，并记录SHA256；目录留下 `CLEANED_20261104.json`。本机内部symlink单独记录，未沿链接删除外部目标。

审计：[远端计划](remote_plan.json)、[远端删除明细](remote_deleted.jsonl)、[保留权重](retained_dp.json)、[远端空间变化](remote_summary.json)、[本机计划](local_plan.json)、[本机删除明细](local_deleted.jsonl)、[本机空间](local_summary.json)。这是本次新增清理量，与11月3日清理分开统计。并发下载/安装/训练会影响即时磁盘空闲值，字节合计不是独占空间变化保证。
