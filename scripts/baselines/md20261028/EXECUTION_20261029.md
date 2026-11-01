# 执行记录：2026-10-29

用户已授权本机＋takeshi两卡，并允许新采集数据。

- 本机成功采集 Lift640、Poke640，start_seed=290000；只保存成功solver轨迹，Poke/Lift无tail trim。输出在 `outputs/baselines/md20261028/local_collection/<task>/<task>/motionplanning/trajectory.{h5,json}`。
- 原始HDF5、JSON传至takeshi后逐文件SHA256一致。
- takeshi已通过两任务新模型smoke：batch128，48.83M U-Net，训练2步、各2回合评估、checkpoint落盘、退出码0。smoke用旧数据测试执行能力，不用于成功率对比。
- split真实文件测试通过：与源数据逐元素比较actions、success、qpos、RGB完全一致，训练/评估seed无交集。
- 正式流水线独立后台运行：Lift GPU0，Poke GPU1。当前阶段需实时检查，不能把启动记录当成训练完成。

远端项目根 `/home/hebu/code/RoSE_xmd`：

```bash
.venv/bin/python scripts/baselines/md20261028/status.py \
  outputs/baselines/md20261028/fresh640_seed290000_20261029
.venv/bin/python scripts/baselines/md20261028/summarize.py \
  outputs/baselines/md20261028/fresh640_seed290000_20261029
```

每任务目录含 status.json、replay/split/smoke/dp500_md300k.log、stage.done、data/manifest.json、dp500_md300k_protocol.json、runs/dp500_md300k/。只在全部阶段成功后状态为PIPELINE_DONE。新数据至少600条成功回放才会启动训练，少于600会明确失败。

新代码不覆盖旧训练/数据；未修改全局Python环境。远端solver在NumPy2/mplib0.1.1组合下段错误，采集已切换到本机既有NumPy1兼容环境。后续采集使用README中的本机命令。

最后核查：两个远端流水线均为 RUNNING/replay，未报告异常；尚未进入正式训练。额外用本机新采集数据分别抽样2条，Lift和Poke均2/2成功转换为RGB/pd_ee_pose，并通过1/1划分校验。该抽样仅验证数据链路，不能代表策略成功率。
