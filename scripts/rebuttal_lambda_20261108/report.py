"""Validate all paired rollouts, then export tables, figures and uncertainty."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

TASKS=['PickCube-v1','LiftPegUpright-v1','PokeCube-v1']
LAMBDAS=[0,.25,.5,.75,1]
CONDITIONS=['clean','reference:.1']
LABELS=['Clean reference','Progress noise: sigma=0.10']
COLORS=['#2563eb','#ea580c']


def interval(values):
    values=np.asarray(values,dtype=float)
    rng=np.random.default_rng(20261108)
    samples=values[rng.integers(0,len(values),(5000,len(values)))].mean(axis=1)
    return np.quantile(samples,[.025,.975]).tolist()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2]/'outputs/rebuttal_lambda_20261108')
    a=parser.parse_args(); root=a.root
    rows=[]; lookup={}; audit=[]; comparisons=[]
    historical_path=root.parent/'rebuttal_progress_20261108/summary.json'
    historical=json.loads(historical_path.read_text())['results'] if historical_path.exists() else {}
    for task in TASKS:
        ids=None; ckpt=None
        for condition in CONDITIONS:
            reference_cache={}
            for strength in LAMBDAS:
                name=condition.replace(':','_')+f'_lambda_{strength:.2f}'
                path=root/task/(name+'.json')
                data=json.loads(path.read_text())
                episodes=sorted(data['per_episode'],key=lambda x:x['source_episode_id'])
                keys=[(x['source_episode_id'],x['reset_seed']) for x in episodes]
                assert len(episodes)==50 and len(set(keys))==50
                if ids is None:
                    ids=keys;ckpt=data['checkpoint_sha256']
                assert ids==keys and ckpt==data['checkpoint_sha256']
                assert data['strength']==strength and data['condition']==condition and data['task']==task
                if strength in (0,1):
                    assert data['sampler_audit']['endpoint_max_abs_error'] <= 1e-6
                # Independent CE calculation from the saved physical action commands.
                max_error=0.
                for e in episodes:
                    with np.load(root/task/name/f'source_{e["source_episode_id"]}.npz') as trace:
                        actions=trace['actions'].astype(np.float32).copy()
                        lo,hi=trace['action_min'],trace['action_max']
                        for d in range(len(lo)):
                            span=float(hi[d]-lo[d])
                            actions[:,d]=0 if abs(span)<1e-8 else 2*(actions[:,d]-lo[d])/span-1
                        ref,mask=trace['reference'],trace['mask']
                        source=e['source_episode_id']
                        if strength==0:
                            reference_cache[source]=(ref.copy(),mask.copy())
                        else:
                            base_ref,base_mask=reference_cache[source]
                            assert np.array_equal(ref,base_ref) and np.array_equal(mask,base_mask)
                        visible=np.flatnonzero(mask[:,:7].any(axis=1))
                        assert len(visible)>0 and np.all(mask[visible,:3]==1) and not mask[:,3:7].any()
                        distances=np.linalg.norm(actions[:,None,:3]-ref[None,visible,:3],axis=2)
                        ce=float(distances.min(axis=0).mean())
                        max_error=max(max_error,abs(ce-e['point_error_raw_mean']))
                assert max_error < 1e-6
                sr=np.mean([e['success_once'] for e in episodes])
                ce=np.mean([e['point_error_raw_mean'] for e in episodes])
                assert abs(sr-data['success_rate'])<1e-12 and abs(ce-data['ce_l2'])<1e-12
                row=dict(task=task,condition=condition,strength=strength,episodes=50,
                         successes=int(round(sr*50)),sr=float(sr),ce=float(ce),
                         ce_legacy=float(data['ce_legacy']),seconds=data['elapsed_seconds'],
                         sr_ci95=interval([e['success_once'] for e in episodes]),
                         ce_ci95=interval([e['point_error_raw_mean'] for e in episodes]))
                rows.append(row);lookup[(task,condition,strength)]=(row,episodes)
                audit.append(dict(task=task,condition=condition,strength=strength,
                                  independent_ce_max_abs_error=max_error,**data['sampler_audit']))
                if strength==0 and task in historical:
                    old=historical[task][condition]
                    old_by_id={e['source_id']:e for e in old['per_episode']}
                    differences=[e['source_episode_id'] for e in episodes if e['success_once'] != old_by_id[e['source_episode_id']]['success']]
                    comparisons.append(dict(task=task,condition=condition,old_sr=old['success_rate'],new_sr=sr,
                                            different_source_ids=differences))
                if condition=='reference:.1':
                    prior_files=list((root.parent/'rebuttal_progress_20261108'/task).rglob('reference_.1_noise.json'))
                    if prior_files:
                        old_noise=json.loads(prior_files[0].read_text())['reference']
                        new_noise=json.loads((root/task/(name+'_noise.json')).read_text())['reference']
                        assert old_noise==new_noise
        for condition in CONDITIONS:
            _,baseline=lookup[(task,condition,0)]
            for strength in LAMBDAS:
                row,episodes=lookup[(task,condition,strength)]
                ds=np.asarray([int(e['success_once'])-int(b['success_once']) for e,b in zip(episodes,baseline)])
                dc=np.asarray([e['point_error_raw_mean']-b['point_error_raw_mean'] for e,b in zip(episodes,baseline)])
                row['paired_sr_change_ci95']=interval(ds)
                row['paired_ce_change_ci95']=interval(dc)
                row['ip_success_variant_failed']=sum(b['success_once'] and not e['success_once'] for e,b in zip(episodes,baseline))
                row['variant_success_ip_failed']=sum(e['success_once'] and not b['success_once'] for e,b in zip(episodes,baseline))
                row['lower_ce_but_lost_success']=sum(b['success_once'] and not e['success_once'] and
                    e['point_error_raw_mean']<b['point_error_raw_mean'] for e,b in zip(episodes,baseline))
    summary=dict(total_rollouts=1500,episodes_per_group=50,lambdas=LAMBDAS,rows=rows,
                 ce='Mean nearest-point L2 in training-normalized XYZ; all episodes; not meters; legacy CE = CE/3',
                 bootstrap='5000 source-level paired resamples within each task; pointwise 95% percentile intervals',
                 audit=audit,problem1_baseline_comparison=comparisons)
    native=json.loads((root/'native_audit_poke/reference_.1_lambda_0.00.json').read_text())
    assert native['sampler_audit']['audited_chunks']==40
    assert native['sampler_audit']['all_chunks_max_abs_error']<=1e-6
    formal_by_id={e['source_episode_id']:e for e in lookup[('PokeCube-v1','reference:.1',0)][1]}
    summary['native_full_rollout_audit']=dict(audit=native['sampler_audit'],success_count=native['success_count'],
        formal_success_differences=[e['source_episode_id'] for e in native['per_episode']
            if e['success_once']!=formal_by_id[e['source_episode_id']]['success_once']])
    (root/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    with (root/'results.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    lines=['每个任务、每个 λ、每种参考条件 **50 回合**，共 **1500 回合**。同一任务固定 IP checkpoint、STPM、初态与 `3D_points@0.2` 参考；λ=0 为纯 IP，λ=1 为同一 IP 上的 RePaint 硬覆盖，不使用循环重采样。',
           '', 'CE 使用论文的最近点 L2 定义，基于执行动作指令，在训练集固定归一化的 XYZ 空间计算，越低越好；统计全部回合。它不是实际末端位姿误差，且不衡量时间对齐。旧脚本 CE 为此值除以3，另存于 CSV。SR 为 `success_once`。', '']
    for condition,label in zip(CONDITIONS,['无额外噪声','参考 progress 噪声 σ=0.10']):
        lines += [f'**{label}**','',
            '| λ | PickCube SR | CE | LiftPegUpright SR | CE | PokeCube SR | CE | 三任务平均 SR | 平均 CE |',
            '|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for strength in LAMBDAS:
            cells=[f'{strength:g}'];group=[]
            for task in TASKS:
                r,_=lookup[(task,condition,strength)];group.append(r)
                cells += [f'{100*r["sr"]:.0f}%（{r["successes"]}/50）',f'{r["ce"]:.5f}']
            cells += [f'{100*np.mean([r["sr"] for r in group]):.2f}%',f'{np.mean([r["ce"] for r in group]):.5f}']
            lines.append('| '+' | '.join(cells)+' |')
        lines += ['']
    lines += ['**配对端点比较（λ=1 相对 λ=0）**','',
              '| 条件 | 任务 | SR 变化（百分点） | CE 相对变化 | IP 成功→失败 | 其中 CE 更低 |',
              '|---|---|---:|---:|---:|---:|']
    for condition,label in zip(CONDITIONS,['无噪声','σ=0.10']):
        for task in TASKS:
            b,_=lookup[(task,condition,0)];r,_=lookup[(task,condition,1)]
            lines.append(f'| {label} | {task.removesuffix("-v1")} | {100*(r["sr"]-b["sr"]):+.0f} | {100*(r["ce"]/b["ce"]-1):+.1f}% | {r["ip_success_variant_failed"]} | {r["lower_ce_but_lost_success"]} |')
    lines += ['', '曲线阴影为逐任务、逐点的95% bootstrap区间；50回合不足以据小幅差异认定某个 λ 最优。硬覆盖只保证采样动作块的已知条目，实际执行的是局部动作块，因此全参考 CE 不必为0。', '',
              f'验证：已从1500条动作记录独立重算 CE，并核对跨 λ 的参考、mask、初态与 checkpoint；带噪参考与 Problem1 保存记录逐值一致。12组端点检查通过；另对 PokeCube 带噪 λ=0 的完整40个动作块核对原生 IP，最大误差为 {native["sampler_audit"]["all_chunks_max_abs_error"]:.2g}。', '']
    for comparison in comparisons:
        if comparison['different_source_ids']:
            lines += [f'历史复现差异：{comparison["task"]} / {comparison["condition"]} 的 λ=0 本轮 SR 为 {comparison["new_sr"]:.0%}，Problem1 为 {comparison["old_sr"]:.0%}，有 {len(comparison["different_source_ids"])} 个回合的成功状态不同。主表统一使用本轮基线；差异记录保留于 summary.json。', '']
    lines += [
              '![SR 与 CE 随 λ 变化](lambda_curves.png)', '', '![SR–CE 权衡](sr_ce_tradeoff.png)', '',
              '[逐组数据](results.csv)；[统计、配对比较与验证记录](summary.json)。']
    (root/'result_table.md').write_text('\n'.join(lines)+'\n')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.grid':True,'grid.alpha':.18,'pdf.fonttype':42})
    fig,axs=plt.subplots(2,3,figsize=(13,7),layout='constrained')
    for col,task in enumerate(TASKS):
        for condition,label,color in zip(CONDITIONS,LABELS,COLORS):
            rs=[lookup[(task,condition,l)][0] for l in LAMBDAS]
            for row,(key,scale,title) in enumerate([('sr',100,'Task success (%)'),('ce',1,'CE (normalized L2)')]):
                ax=axs[row,col];y=np.array([r[key] for r in rs])*scale
                ci=np.array([r[key+'_ci95'] for r in rs])*scale
                ax.plot(LAMBDAS,y,'o-',color=color,label=label,lw=2,ms=6)
                ax.fill_between(LAMBDAS,ci[:,0],ci[:,1],color=color,alpha=.10)
                ax.set_xticks(LAMBDAS);ax.set_xlabel(r'$\lambda$ (0: IP, 1: RePaint)')
                if col==0:ax.set_ylabel(title)
                if row==0:ax.set_ylim(0,104);ax.set_title(task.removesuffix('-v1'),fontweight='bold')
        ce_top=max(lookup[(task,c,l)][0]['ce_ci95'][1] for c in CONDITIONS for l in LAMBDAS)
        axs[1,col].set_ylim(0,ce_top*1.08)
        axs[0,col].legend(fontsize=9,loc='lower left')
    fig.suptitle('Reference injection strength: success and control error\n50 paired episodes per point; shaded: pointwise 95% bootstrap CI',fontsize=14)
    for ext in ['png','pdf']:fig.savefig(root/f'lambda_curves.{ext}',dpi=220)
    plt.close(fig)
    fig,axs=plt.subplots(1,4,figsize=(16,4.6),layout='constrained')
    for col,task in enumerate(TASKS+['Macro average']):
        ax=axs[col]
        for condition,label,color in zip(CONDITIONS,LABELS,COLORS):
            selected=TASKS if col==3 else [task]
            xs=[np.mean([lookup[(t,condition,l)][0]['ce'] for t in selected]) for l in LAMBDAS]
            ys=[100*np.mean([lookup[(t,condition,l)][0]['sr'] for t in selected]) for l in LAMBDAS]
            ax.plot(xs,ys,'o-',color=color,label=label,lw=1.7,ms=6)
            ax.scatter([xs[0]],[ys[0]],marker='s',s=85,color=color,zorder=4)
            ax.scatter([xs[-1]],[ys[-1]],marker='*',s=150,color=color,zorder=4)
            for x,y,l in zip(xs,ys,LAMBDAS):
                ax.annotate(f'{l:g}',(x,y),xytext=(4,7 if condition=='clean' else -13),textcoords='offset points',fontsize=9,color=color)
        ax.set_title(task.removesuffix('-v1'),fontweight='bold');ax.set_xlabel('CE (lower is better)')
        ax.set_ylim(0,105)
        if col==0:ax.set_ylabel('Task success (%)')
    axs[-1].legend(fontsize=9,loc='lower left')
    fig.suptitle('Success–control error tradeoff\nNumbers denote lambda; square: IP; star: RePaint; preferred direction: upper left',fontsize=14)
    for ext in ['png','pdf']:fig.savefig(root/f'sr_ce_tradeoff.{ext}',dpi=220)
    plt.close(fig)
    print(json.dumps(dict(total_rollouts=1500,groups=len(rows),endpoint_checks=len([x for x in audit if x['endpoint_max_abs_error'] is not None]),
                          baseline_mismatches=sum(len(x['different_source_ids']) for x in comparisons))))


if __name__=='__main__':
    main()
