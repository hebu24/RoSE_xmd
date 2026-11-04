"""Two updates with the formal STPM architecture, isolated from formal weights."""
import json,sys,runpy
from pathlib import Path
import pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parents[2]
data=ROOT/'data/libero_paper_20261104/refmix_train'
rows=[r for p in (data/'meta/episodes').rglob('*.parquet') for r in pq.read_table(p).to_pylist()]
ids=sorted(int(r['episode_index']) for r in rows if int(r['libero/task_id'])==0)
sys.argv=['lerobot_train_stpm','--dataset.repo_id','local/libero10_500_refmix_train','--dataset.root',str(data),'--episodes',json.dumps(ids),
 '--output_dir',str(ROOT/'outputs/libero_deployment_smoke_20261104/stpm_task0'),'--n_obs_steps','6','--frame_gap','2','--d_model','768','--n_layers','8','--n_heads','12',
 '--steps','2','--batch_size','2','--num_workers','0','--clip_encode_batch_size','8','--vision_ckpt','/home/hebu/code/ManiSkill/pretrained/clip-vit-base-patch32','--require_cuda']
runpy.run_module('lerobot.scripts.lerobot_train_stpm',run_name='__main__')
