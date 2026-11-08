"""Audit all 2250 recorded rollouts, recompute BiCE, and export tables."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
from metrics import score, summarize

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'outputs/rebuttal_bice_20261108'
tasks=['PickCube-v1','LiftPegUpright-v1','PokeCube-v1']
methods=['ip','stc','repaint']
mask_labels={'3D_points#0':'3D轨迹（100%）','3D_points#1':'3D点（20%）',
             'mix0#0':'Mix0','points#0':'2D轨迹（100%）','pose_motion_planning#0':'7D姿态（20%）'}
rows=[]
details=[]
manifests={}
all_summaries={}
for task in tasks:
    expected=None
    expected_stpm=None
    reference_checks={}
    expected_scales=None
    for method in methods:
        directory=OUT/f'{task}_{method}'
        data=json.loads((directory/'summary.json').read_text())
        manifest=data['manifest']
        assert manifest['sources_per_mask']==50 and manifest['total']==250 and manifest['gpu']=='1'
        if expected is None:
            expected=manifest['selected']
            expected_stpm=manifest['stpm_sha256']
            expected_scales=(manifest['action_min'],manifest['action_max'])
        assert expected==manifest['selected'] and expected_stpm==manifest['stpm_sha256']
        assert expected_scales==(manifest['action_min'],manifest['action_max'])
        assert {p['step'] for p in data['parity_checks']}=={0,8}
        assert all(p['max_abs_error']<1e-4 for p in data['parity_checks'])
        episodes=[]
        for path in sorted(directory.glob('batch_*/episodes.json')):
            batch=json.loads(path.read_text())
            for ep in batch:
                with np.load(path.parent/f'source_{ep["source_id"]}.npz') as arrays:
                    assert len(arrays['actions'])==ep['steps']==manifest['max_episode_steps']
                    key=(ep['source_id'],ep['slot'])
                    if method=='ip':
                        reference_checks[key]=(arrays['reference'].copy(),arrays['mask'].copy(),ep['reset_seed'])
                    else:
                        ref,mask,seed=reference_checks[key]
                        assert np.array_equal(ref,arrays['reference']) and np.array_equal(mask,arrays['mask'])
                        assert seed==ep['reset_seed']
                    calculated=score(arrays['actions_norm'],arrays['progress'],arrays['reference'],arrays['mask'])
                    for key in ('bice','progress_error','spatial_error','ce_l2','ce_legacy'):
                        assert abs(calculated[key]-ep[key])<1e-10, (task,method,key)
                episodes.append(ep)
        assert len(episodes)==250
        assert len({(e['source_id'],e['slot']) for e in episodes})==250
        overall=summarize(episodes)
        row=dict(task=task,method=method,**overall)
        rows.append(row)
        slots={}
        for slot in manifest['mask_slots']:
            selected=[e for e in episodes if e['slot']==slot]
            assert len(selected)==50 and len({e['source_id'] for e in selected})==50
            slots[slot]=summarize(selected)
            details.append(dict(task=task,method=method,slot=slot,**slots[slot]))
        manifests[f'{task}/{method}']=manifest
        all_summaries[f'{task}/{method}']=dict(overall=overall,by_mask=slots)

fields=['task','method','episodes','success_count','success_once','ce_l2','ce_legacy','progress_error','spatial_error','bice']
for name,records,columns in [('aggregate.csv',rows,fields),('by_mask.csv',details,['task','method','slot']+fields[2:])]:
    with (OUT/name).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore')
        writer.writeheader();writer.writerows(records)
(OUT/'summary_all.json').write_text(json.dumps(dict(total_rollouts=2250,results=all_summaries,manifests=manifests),indent=2))
def table(records, masks=False):
    header='| 任务 | 方法 | '+('参考配置 | ' if masks else '')+'条数 | SR | CE（L2） | progress误差 | 空间误差 | BiCE |'
    lines=[header,'|'+'---|'*(9 if masks else 8)]
    for row in records:
        lines.append('| '+row['task']+' | '+row['method'].upper()+' | '+(mask_labels[row['slot']]+' | ' if masks else '')+
                     str(row['episodes'])+f' | {100*row["success_once"]:.2f}% | '+
                     ' | '.join(f'{row[k]:.5f}' for k in ['ce_l2','progress_error','spatial_error','bice'])+' |')
    return '\n'.join(lines)
text='''# ManiSkill 三任务 BiCE 评测

takeshi GPU1；3任务 × 3方法 × 5参考配置 × 50条 = **2250条正式rollout**，冒烟测试不计入结果。每个任务的三方法使用同一批50个源初态及5份参考副本；各配置50条，任务/方法汇总250条。

BiCE = 空间最近点的progress误差 + progress最近点的归一化空间误差；所有方法共用参考训练集的归一化与每任务同一个STPM。每个动作对应执行前观测的逐步progress；不使用动作块插值。CE（L2）遵循论文公式，历史按已知维数再除一次的CE另存CSV。失败回合包含在所有平均值中。

'''+table(rows)+'''

## 每种参考配置

'''+table(details,True)+'''

## 协议与限制

- SR为success_once；Pick/Poke 160步，Lift 220步。每种配置50条；5种配置共享源初态，不是250个独立初态。
- IP沿用Problem1 checkpoint；STC与DiT-RePaint使用已有best_eval_success_once权重，未按本轮结果挑选。RePaint是baseline DiT的推理变体（jump_length=0，num_resample=0），不是IP权重。
- STC保留已有整轨迹flattened conditioning，与IP的显式mask和progress窗口不同；本次是已有实现的评测，不是消除所有条件表示差异的消融。
- STPM每步从当前及历史观测估计progress；冻结CLIP特征缓存与原始推理在第0/8步核验。预测progress不是独立语义真值，BiCE也不保证全局顺序。
- 95%区间见summary_all.json，按50个源初态重采样；跨mask副本作为同组，避免当成250个独立样本。
- 每条rollout的动作、progress、state、参考与mask在batch_*/source_*.npz；匹配点与两项误差在episodes.json；已从所有NPZ独立重算并核对结果。

## 固定 checkpoint

| 任务/方法 | 更新步数 | checkpoint |
|---|---:|---|
'''
for name,m in manifests.items():
    text+=f'| {name} | {m["iteration"]} | `{m["checkpoint"]}` |\n'
(OUT/'RESULTS.md').write_text(text)
print(table(rows))
print('AUDIT PASSED: 2250 unique (task,method,source,mask) rollouts, 45 groups of 50; BiCE recomputed from saved arrays.')
