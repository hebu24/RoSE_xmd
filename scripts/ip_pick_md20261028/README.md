# PickCube IP：4070单卡复现（2026-10-29）

用户已确认本机为RTX4070 Laptop 8GB，并明确接受单卡适配、重新训练STPM、记录与历史设置的差异。参考 `docs/codex/实验训练指令汇总_20261028.md` 的IP/MAM-Aug，**不使用RePaint/inpainting**。

## 实际流程

工作目录 `outputs/ip_pick_md20261028/`。后台supervisor按顺序执行：

1. 从现有官方PickCube motion-planning原始轨迹回放640条，RGB128×128、pd_ee_pose、CPU物理；640/640成功。
2. 取前600条，stock split_seed=0按5:1分成500/100源轨迹。`one_demo_multi_mask`：训练500×4=2000条mask副本；评估可用100×5=500副本，正式策略固定选择20源轨迹×5=100回合。
3. STPM smoke：2步及验证；IP smoke：完整batch128训练2步、1源轨迹×5mask rollout。smoke权重只用于测试。
4. 从零训练正式STPM 100000更新。
5. 使用正式STPM最佳验证权重，从零训练IP 300000更新，每5000步评估100回合。

已验证完整2000条mask样本的数据读取：共享500组相同观测，动作/MAS/mask分别保留；抽样与HDF5逐元素完全一致，加载峰值内存约1.97GiB。共享内存与观测转换缓存不改变batch、采样权重或标签。

## IP参数

seed1；有效batch128，单进程；lr5e-5；AdamW betas0.95/0.999、wd1e-6；500-step warmup+cosine；EMA power0.75；DDPM100。Transformer hidden512/6blocks/FFN2048，timestep embed64；obs/act/pred=2/8/16；long backward0/forward32、short0、2DConv输出128；average loss、mask area weight0；INPAINTING=false。

训练mask：points@1、3D_points@1、3D_points@0.2、pose_motion_planning@0.2，各25%。评估另加mix0@1，五槽位各20%。Pick上限160步；num_eval_envs=1；num_dataload_workers=0；不录视频、不联网记录。

正式启动解析参数写入 `PickCube_ip500_single128_md300k_protocol.json`，包含源码SHA256、环境和包版本。预处理manifest包含原始数据hash、split source IDs和seeds。STPM解析后的完整配置在 `stpm/config.yaml`。

## 必须区分的历史差异

- 原脚本6卡；本次1卡global batch128。原始分布式训练器缺失，历史batch128的全局/每卡含义未证实，不宣称两者更新等价。
- 缺少原STPM_pickcube：使用之前本机验证过的配置重新训练，d768/layers8/heads12/dropout0.1、obs6/frame_gap2、batch64、lr5e-5、wd0.005、AdamW betas0.9/0.95、warmup1000、100k更新、grad_clip1、seed1。这不是声称恢复论文STPM配置。
- STPM只使用政策训练集500源轨迹的单份原始观测，内部90%/10%按episode划分训练/验证，不使用四种mask副本作独立episode，避免相同原始episode跨训练/验证。
- 数据从官方原始motion-planning示范重新回放，不是原服务器 `demos/Stack` 的相同文件。
- **按本地原预处理实现，action/state min-max在600条源轨迹上拟合后再划分，包含评估源轨迹；不是train-only归一化。** 原服务器实现未获得，不能声称已验证与其完全一致。
- 视觉编码器为原代码的PlainConv全局池化；保留先前在线状态排序、STPM字段映射、Gymnasium评估统计兼容修复。归一化state及其min/max一起排列到sorted schema。
- 每5k保存latest恢复状态，并保留最佳和Top-3策略权重；不同于原脚本仅保留best并删除其他权重。仅影响存储。
- 视频关闭时仍有capture_video_freq整除校验；设为1以支持smoke的5回合，不改变正式100回合评估。

因此应报告为**已知参数下的单卡适配复现**，不能称为逐项严格恢复原实验。

## 启动与查看

当前队列已运行，勿重复启动。首次启动需先完成独立replay；pipeline接收本机replay PID，结束后验证源文件并继续。已完成阶段有`.done`标记，未完成的IP run拒绝覆盖。

```bash
/tmp/rose_xmd_fresh.UrBvll/repo/.venv/bin/python scripts/ip_pick_md20261028/pipeline.py --replay-pid <PID>
cat outputs/ip_pick_md20261028/status.json
tail -n 5 outputs/ip_pick_md20261028/stpm_train.log
tail -n 5 outputs/ip_pick_md20261028/PickCube_ip500_single128_md300k.log
```

训练数据/历史权重未覆盖。`stpm_smoke/`和`runs/ip_smoke/`不能用于正式结果。正式成功率读取 `runs/PickCube_ip500_single128_md300k/eval_metrics.jsonl`；Top-3权重记录 `top3.json`。按success_once的Top-3均值对照旧记录Pick IP 90.33%，另列最佳、最终、分mask和CE(all)；CE(success)不得混用。尚无正式策略成功率。

本轮启动核实：supervisor PID2861546；正式STPM PID2861904，已观察到40次以上真实GPU更新（约1.37s/update，按当前速度100k约38小时，另加验证/保存时间）。IP完整batch128 smoke显存约5.4GB，无需梯度累积。实时状态以status.json为准，PID和速度仅作启动时记录。
