"""Require all 1,500 formal rollouts before emitting the requested SR table."""
import json
from pathlib import Path
from common import ROOT, TASKS

def main():
    out=ROOT/'outputs/rebuttal_progress_20261108'
    conditions=['clean']+[f'{kind}:{sigma}' for kind in ['reference','stpm'] for sigma in ['.02','.05','.1','.2']]+['astra']
    results={}
    for task in TASKS:
        found={}
        for p in (out/task).rglob('*.json'):
            d=json.loads(p.read_text())
            if 'success_rate' not in d:continue
            assert d['task']==task and d['episodes']==50 and len(d['per_episode'])==50
            assert d['success_count']==sum(x['success'] for x in d['per_episode'])
            assert abs(d['success_rate']-d['success_count']/50)<1e-10
            assert d['condition'] not in found,(task,d['condition'])
            found[d['condition']]=d
        assert set(found)==set(conditions),(task,'missing',set(conditions)-set(found))
        baseline=[(x['source_id'],x['reset_seed']) for x in found['clean']['per_episode']]
        assert len(set(baseline))==50
        assert all([(x['source_id'],x['reset_seed']) for x in d['per_episode']]==baseline for d in found.values())
        assert len({d['checkpoint'] for d in found.values()})==1
        results[task]=found
    summary=dict(total_rollouts=1500,episodes_per_condition=50,reference_type='3D_points@0.2',results=results)
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    lines=['每个任务、每个条件 **50 回合**，固定同一批50个初态、checkpoint及配套STPM；统一 `3D_points@0.2`（20%时间位置，仅XYZ），不启用RePaint。takeshi两张4090，每卡25个CPU仿真环境并行、GPU批量推理。',
           '', 'Checkpoint：Pick 300k `latest.pt`；Lift 130k `top_130000.pt`；Poke 300k `latest.pt`。表中为 `success_once`，括号为成功回合数。',
           '', '| 方案 | 高斯噪声标准差 σ | PickCube | LiftPegUpright | PokeCube |',
           '|---|---:|---:|---:|---:|']
    for condition in conditions:
        mode,_,sigma=condition.partition(':')
        label={'clean':'无额外噪声（两组共享基线）','reference':'参考progress标注加噪','stpm':'STPM预测progress加噪','astra':'Astra生成3D keypoint＋progress'}[mode]
        level='0' if mode=='clean' else ('—' if mode=='astra' else f'{float(sigma):.2f}')
        cells=[f'{results[t][condition]["success_rate"]*100:.0f}%（{results[t][condition]["success_count"]}/50）' for t in TASKS]
        lines.append('| '+' | '.join([label,level,*cells])+' |')
    lines += ['', '说明：', '',
              '- 参考标注噪声：每回合每个关键点采样一次、执行时固定；对加噪后的时间标签排序并处理重合值，空间值与关键点顺序不变。σ为排序／边界处理前的高斯标准差，实际扰动保存在原始记录中。',
              '- STPM噪声：每次动作块推理，在模型预测progress上叠加零均值高斯噪声并截断至[0,1]；参考不变。均值为STPM预测值，不使用oracle进度。',
              '- Astra：由实际 `gpt-6-astra` Agent预先设计固定几何／阶段规则，从初始仿真物体、目标和机器人几何信息批量生成150条参考；同样20%点预算。未读取测试示范动作或根据rollout调参。此设置使用特权初态几何，不是逐回合视觉模型推理，也未额外叠加合成高斯噪声。',
              '- 共1500个正式rollout，另有10回合测速不计入表格。',
              '', '[原始成功率与逐回合结果](../outputs/rebuttal_progress_20261108/summary.json)；[Astra生成审计](../outputs/rebuttal_progress_20261108/astra_audit.json)。']
    (out/'result_table.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))

if __name__=='__main__':main()
