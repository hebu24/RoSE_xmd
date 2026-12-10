# 高密度mask差距诊断

只用于Poke已完成3D_points@0.5的保留最佳EMA检查点配对评估，保持原100-demo归一化、STPM、80固定评估源、seed及horizon。依次显式传入num_eval_envs=1/4，不训练、不调用optimizer.step、不写检查点；结果在新的runs/pair_env1/4下。扩散随机数分组会不同，因此这是并行评估敏感性检查，不是逐位相同随机轨迹。

入口（takeshi项目根目录）：`.venv/bin/python scripts/dense_mask_debug_20261108/run_pair.py`。输出根目录必须不存在，默认GPU1；拒绝覆盖。当前已由`rose-dense-mask-debug-v2-20261108.service`启动，不要重复执行。状态：`outputs/dense_mask_debug_20261108/PokeCube-v1_pair_v2/status.json`。只有两项exit0并完整80回合后才比较SR/CE，当前不能写诊断通过。

`eval_only.py`来自当前train_single.py的独立副本，仅在训练入口前加载EMA、禁止EMA覆盖/权重写入，执行原evaluate_and_save_best后退出。py_compile通过。原正式训练源码未改。

第一次启动PokeCube-v1目录时发现副本相对路径不会读取原runtime_performance.json，ROSE_EVAL_ENVS不能生效；停止该诊断，保留日志，在pair_v2新目录显式传num_eval_envs修复。未停止任何正式训练。旧目录结果不得作配对证据。

结束后检查单/四环境实际episode数、同权重/初态、SR/CE差异及原训练最佳点；若差距不由并行评估解释，继续查STPM进度窗口与新数据差异，再决定独立修复训练。不是为达到目标而挑选评估方式。

## 16:00配对结论与下一诊断

pair_v2两项均exit0、固定80初态一致，env1/env4 SR均81.25%，at-end80%/78.75%，L2 CE .121960/.124130。该检查未支持并行评估SR下降；不代表所有模型无差异。原始证据见artifacts/reproduction_check_20261108/hourly_1600/pair/。

新增run_trace.py由rose-dense-mask-progress-20261108.service启动，输出outputs/dense_mask_debug_20261108/PokeCube-v1_progress_trace/。同45k EMA/80源/4环境，先记录原STPM进度、参考索引与动作，再用时间/示范长度进度作干预对照。trace.jsonl中进度/参考索引为批量，state和first_action只记录批次首环境，不能当全部episode轨迹。时间进度不是ground truth，结果只诊断、不计论文成绩。正式训练代码与原结果不改；等待完整两项退出后再归因。

## 17:00进度干预结果

同45k EMA/80初态，STPM SR81.25%、time SR100%，L2 CE .124130→.042657。两项exit0/初态一致，trace和comparison见artifacts/reproduction_check_20261108/hourly_1700/progress_trace/。只改变进度规则即可改变结果，提示进度/窗口对齐是优先排查方向，但不能证明STPM实现错误；time结果不是论文成绩。

下一诊断run_stpm_final.py使用同策略/80初态/4环境，将reward_best.pt换为reward_final.pt，仍用STPM预测，不用time规则。输出outputs/dense_mask_debug_20261108/PokeCube-v1_stpm_final_audit/，服务rose-dense-mask-stpm-final-20261108.service。任务只评估；不要把评估源上较好的STPM自动替换为正式模型，需训练验证集与协议依据。Poke原14项独立mask已训练完成，GPU1用于该诊断，LIBERO仍待全部前置。

## 18:00 best/final与离线进度诊断

best/final同策略80初态SR均81.25%，L2 CE .124130/.102950；没有解决SR差距。核验见artifacts/reproduction_check_20261108/hourly_1800/stpm_final/comparison.json。

新增offline_progress.py复用原离线评估器，重建原90/10验证划分，按best/final评估10条验证轨迹，再评估全部80条独立测试专家轨迹，保存逐帧预测/曲线/MSE/SHA。测试结果只诊断，不用于模型选择。已启动rose-dense-mask-offline-20261108.service，状态outputs/dense_mask_debug_20261108/PokeCube-v1_offline_progress/status.json；拒绝覆盖已有目录，勿重复启动。复现命令和后续核查见本轮README。

## 19:00 RGB缩放问题与独立修复

四项离线诊断DONE。探针确认原float32 RGB0..255搭配do_rescale=False得到CLIP输入最大974.128，正确/255后2.1459，与手动缩放完全相同。原路径及缓存一致存在此问题。

独立rescaled/STPM仅改编码器默认do_rescale=True及缓存签名，源SHA与补丁见hourly_1900。run_rescaled_stpm.py先两步训练+finite/step检查，再按原100k/batch64/lr5e-5/seed1/90-10从头训练。已启动rose-stpm-rescaled-20261108.service，输出PokeCube-v1_rescaled_stpm，勿重复。smoke权重无依赖已审计删除，正式100k源/缓存/权重均独立。下一步必须用修正版STPMEncoder配修正权重做同策略配对，不能直接用旧encoder。SR恢复未验证，不替换旧结果。LIBERO新增修复依赖见artifacts/simulation_monitor/maniskill_repairs.json。完整命令/原始证据/差异见artifacts/reproduction_check_20261108/hourly_1900/README.md。

## 20:00修正版STPM完成与验证链

修正版100k完成，best由原验证集选定step5640/val MSE .0326151655，3权重CPU/SHA/finite通过。run_rescaled_eval.py已由rose-stpm-rescaled-eval-20261108.service启动：同45k策略/80初态/4环境，eval_rescaled.py显式断言导入修正版编码器与do_rescale=True。不是正式Top-3，等待完整SR/CE。

offline_rescaled.py已由rose-stpm-rescaled-offline-20261108.service启动，WAITING_ROLLOUT；前项DONE后对修正版best跑原10条验证及80条专家测试，不按测试集挑权重。两入口拒绝覆盖，勿重复启动。命令、状态路径、原始证据、后续对照见artifacts/reproduction_check_20261108/hourly_2000/README.md。修复依赖仍未解除。

## 21:00配对完成及完整重跑

修正Poke同45k策略80初态SR91.25%，旧81.25%；at-end90%与78.75%，L2 .114761与.124130。离线原验证MSE复核误差7.24e-9，专家80条均完成。仍为单点诊断。

run_rescaled_policy.py已启动独立Poke dense.5完整100k重跑（原参数，20次80回合评估），train_policy_rescaled.py断言正确编码器并运行原trainer；不得替换旧结果。run_rescaled_stpm.py新增--task，Lift修复已smoke通过并正式训练。run_pick_after_lift.py队列等待Lift完成后自动跑Pick修复；本机Pick数据/归一化及CLIP资产已SHA验证传输，只有配置路径映射。三个服务、状态路径、复现命令、dry-run及删除Lift smoke审计均见artifacts/reproduction_check_20261108/hourly_2100/README.md。勿重复启动；LIBERO修复依赖仍未解除。

## 22:00跨任务配对队列

run_cross_task_pair.py已部署为rose-cross-task-rescaled-pair-20261108.service，状态outputs/dense_mask_debug_20261108/CrossTask_rescaled_pair/status.json。依次Lift90k/Pick20k保留策略，旧/修正STPM按同80初态/4环境评估；只推理，仍为单点诊断。等待原Lift队列完成、对应修正STPM完成、GPU0空闲≥12000MiB，失败即停止。Pick旧masked HDF5/metadata/STPM best已传输并SHA一致，策略复用archive。首次传输未完时启动失败已修复并保留日志，新增所有原输入预检查，现WAITING正常。当前已部署勿重复；完整命令/阶段/预检查与原始证据见artifacts/reproduction_check_20261108/hourly_2200/README.md。

## 23:00原队列完成与本机Pick接续

原42mask已训练完成；Lift配对旧/修正均87.5%，不能把Poke改善外推。Lift STPM100k及三权重核验完成，Pick STPM自动接续约66k，GPU0配对等待Pick。Poke完整修复重跑约50k。

新增run_local_pick_policy_queue.py由本机rose-local-pick-rescaled-policy-20261108.service运行，等待远端Pick STPM DONE后传回best/config/status并核SHA，映射路径后启动4070完整Pick dense.5重跑。run_rescaled_policy.py新增--task和--gpu，默认Poke/1兼容；本机队列传PickCube-v1/0。不同机器完成快照与实际进程需区分，见transfer_audit。当前WAITING不是已开训；不要重复启动。完整命令、原队列归档、图4差距与后续清单见artifacts/reproduction_check_20261108/hourly_2300/README.md。


## 11月9日00:00：跨任务结果与6项补跑

原42项独立mask训练均已结束，但图4差距尚未验收。4070已自动接上Pick修复重跑，约20k；takeshi GPU1 Poke约83.5k，GPU0新启动Lift 3D_points.2约2.9k。三卡正常。已排好三任务各.2→7/15共6项修复，Pick/Poke先等当前.5完成。配对诊断Lift旧/新SR均87.5%，Pick70%→66.25%，不能宣称修复普遍有效；LIBERO继续等待。

新增run_targeted_repairs.py串行.2→7/15，--wait-default等待既有.5完成；run_rescaled_policy.py新增--run，预算/数据不变。run_remaining_offline.py按Lift→Pick调用offline_rescaled.py --task，原val和heldout分开。运行入口、服务、限制和证据见[本轮归档](../../artifacts/reproduction_check_20261109/hourly_0000/README.md)。


## 11月9日01:00：Poke完整修复结果

Poke修复dense.5完整100k已完成，Top3=92.08%（原81.25%，+10.83pp），6权重与20次评估审计通过；已自动接上.2约10k。4070 Pick约45k，GPU0 Lift.2约25k，均正常。Lift/Pick离线验证全部完成。新增Lift dense.5完整重跑排在其.2和7/15后，保证三任务修复协议齐全；LIBERO继续等待验收。

run_lift_dense_after_targeted.py已部署，等待当前Lift .2和7/15结束后补全dense.5；不要重复启动。完整参数、权重审计、原验证复算、评估RNG协议差异见[本轮记录](../../artifacts/reproduction_check_20261109/hourly_0100/README.md)。
