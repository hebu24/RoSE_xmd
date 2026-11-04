"""Extract historical configurations verbatim, then record every deployment adaptation."""
import argparse, copy, json, re
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]

def build(root):
    source=ROOT/'docs/codex/实验训练指令汇总_20261028.md'
    history=[json.loads(s) for s in re.findall(r'```json\s*\n(.*?)\n```',source.read_text(),re.S)]
    output=HERE/'configs';output.mkdir(exist_ok=True)
    data=root/'data/libero_paper_20261104';runs=root/'outputs/libero_paper_suite_20261104'
    specs=[('dp',0,200000,128,5000),('dit',1,200000,128,5000),('stc',2,300000,96,2000),('ip_random',2,180000,96,5000),('ip_refmix',2,180000,96,5000)]
    for name,index,steps,batch,freq in specs:
        old=history[index];cfg=copy.deepcopy(old)
        cfg.pop('checkpoint_path',None)
        cfg.update(output_dir=str(runs/name),job_name='libero_paper_'+name,resume=False,steps=steps,batch_size=batch,
                   num_workers=4,prefetch_factor=2,eval_freq=freq,save_freq=freq,keep_all_checkpoints_after_step=None)
        cfg['dataset'].update(root=str(data/('source/libero10_500_train' if name=='ip_random' else 'refmix_train')),
                              repo_id='local/libero10_500_train' if name=='ip_random' else 'local/libero10_500_refmix_train')
        cfg['policy'].update(device='cuda',pretrained_path=None,language_tokenizer_name='/home/hebu/code/ManiSkill/pretrained/clip-vit-base-patch32')
        cfg['env'].update(task_ids=list(range(10)),max_parallel_tasks=1,init_states=True,init_state_ids=None,init_state_ids_by_task=None,init_state_values=None,init_state_values_by_task=None)
        cfg['eval'].update(n_episodes=50,batch_size=1,start_seed=100000,dataset_repo_id=None,dataset_root=None,dataset_episodes=None)
        if index==2:
            cfg['policy'].update(mam_eval_dataset_repo_id='local/libero10_100first50_refmix_eval',mam_eval_dataset_root=str(data/'refmix_eval'),
                                  mam_eval_episodes=list(range(50)),allow_independent_eval_source=True,use_sc=name=='stc',sc_max_episode_steps=600,
                                  stpm_paths={f'libero_10/{i}':str(runs/f'stpm_task{i}') for i in range(10)})
        (output/(name+'.json')).write_text(json.dumps(cfg,indent=2))
        changes={}
        def diff(a,b,p=''):
            if isinstance(a,dict) and isinstance(b,dict):
                for k in sorted(a.keys()|b.keys()):diff(a.get(k),b.get(k),p+'.'+k if p else k)
            elif a!=b:changes[p]={'historical':a,'reproduction':b}
        diff(old,cfg)
        (output/(name+'.changes.json')).write_text(json.dumps(changes,indent=2))
    catalog={'scope':'Main paper only; supplementary implementation details inform main-paper protocols, no extra ablations',
             'root':str(root),'targets':{'dp':{'sr':60},'dit':{'sr':59.67},'stc':{'sr':50.67,'ce':.060},'ip_refmix':{'sr':64.67,'ce':.045},'baseline_repaint':{'sr':51.33,'ce':.026}},
             'lanes':{'0':[f'stpm_task{i}' for i in range(5)]+['dp','stc'],
                      '1':[f'stpm_task{i}' for i in range(5,10)]+['dit','ip_random','ip_refmix']},
             'evaluations':'Fixed50 every checkpoint; paired baseline RePaint every checkpoint; retainedTop3/latest all100 supplementary protocol audit; IP125k RePaint historical diagnostic',
             'differences':['LeRobot0.5.2 snapshot vs historical0.5.1','Single GPU microbatch with global128/96; BatchNorm differs from4GPU per-rank32/24',
                            'Historical data unavailable; downloaded immutable v3 revision and new deterministic per-source masks',
                            'STPM newly trained d768/l8/h12/obs6/gap2 seed42;10000steps batch32 LR1e-4 are current defaults, historical budget unverified',
                            'IP90k random stage uses180k cosine schedule; historical first-stage scheduler not recoverable',
                            'Fixed50 follows MD; full100 audit is separately reported, never pooled',
                            'Synchronous evaluation and Top3+latest retention replace external evaluation/all-checkpoint storage',
                            'Paper baseline RePaint and MD MAM-RePaint remain separate; do not select whichever is closer']}
    (HERE/'catalog.json').write_text(json.dumps(catalog,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/home/hebu/code/RoSE_xmd'));build(p.parse_args().root)
