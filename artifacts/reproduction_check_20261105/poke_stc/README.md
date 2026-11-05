# PokeCube STC500：SR近似通过（2026-11-05）

训练正常完成300000更新，退出码0；60次完整评估覆盖5k到300k。Top-3 success_once为 **90.00%**，论文91.67%，差−1.67个百分点，按本轮≤3个百分点标准记为SR近似通过，不重训。Top3为120k/155k/175k，均90%；最高值有多个并列点，保留训练器选定的三个。最终300k success_once/success_at_end均87%，单点与Top3分开。

已用CPU读取全部六个保留checkpoint并计算SHA256；latest真实iteration=300000，包含模型、EMA、optimizer和scheduler，不存在旧Pick STC最后更新未保存的问题。见 [checkpoint审计](checkpoint_audit.json)。Top3、两个best及latest均保留；DiT权重/共享数据仍有RePaint、图4依赖，本轮不删除。

协议：500训练源×4mask联合训练，单卡global128，lr5e-5，seed1，300k，评估20源×5mask=100回合、horizon160，每5k评估。使用新solver数据、原预处理全600源统计（含eval）、本地视觉编码器及STC实现；历史多卡trainer/global batch未核实，保留已有协议差异，不宣称逐项严格复现。这里的逐mask曲线来自同一个joint模型，不能替代42项独立mask训练。

最终legacy CE(all)=0.01978721，最低三次legacy CE均值0.01798466。原训练器记录的是除可见维数的legacy CE；本轮只验收SR，不能用这些值直接宣布论文L2 CE通过。原始逐mask、成功/失败CE全部保留，不择口径或换算。

完整 [指标JSONL](eval_metrics.jsonl)、[CSV](metrics.csv)、[结论JSON](result.json)、[Top3](top3.json)、[完整参数](resolved_args.json)、[protocol](stc_500_md300k_protocol.json)、[退出记录](stc_500_md300k.done)、[源码快照](train_stc.py)。曲线为全部60个真实评估点，无插值补缺：[PNG](curves.png)、[PDF](curves.pdf)，生成脚本 [plot_metrics.py](plot_metrics.py)。

## 复现命令

在takeshi项目根运行，默认只校验输入路径并打印完整命令；本轮该dry-run退出0，见 [dry-run记录](reproduce_dryrun.txt)。已经通过，不需重复启动；确需独立重跑时选择不存在的新输出目录并加`--execute`。

```bash
cd /home/hebu/code/RoSE_xmd
.venv/bin/python scripts/reproduce_maniskill_protocol.py \
  --protocol outputs/dit_stc_20261102/PokeCube-v1/stc_500_md300k_protocol.json \
  --trainer scripts/dit_stc_20261102/source/train_stc.py \
  --output outputs/reproduction_verified/PokeCube_STC --gpu 1
```

原训练14:29 +08结束，后续正文worker自动开始DiT保留权重plain/RePaint配对，15:00实测已进入top225k的RePaint。只有这组全部保留点完成后才总结RePaint，不以单点代替全训练曲线。后续图4/分mask及LIBERO队列照原依赖继续。
