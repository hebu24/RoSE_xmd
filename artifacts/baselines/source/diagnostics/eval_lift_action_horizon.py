"""Paired horizon evaluation: count success at 160/220 within the same rollout."""
import argparse,json,os,sys
from pathlib import Path
import numpy as np,torch
import gymnasium as gym
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'baseline_round2/source_horizon'))
from train_dp import Agent,Args
from ordered_obs import FlattenRGBDObservationWrapper
from utils.make_env import make_eval_envs
from eval_dp import _reset_with_kwargs_batch
from mani_skill.utils import common
from mani_skill.utils.geometry import rotation_conversions

class LiftDiagnostics(gym.Wrapper):
 def step(self, action):
  obs,reward,terminated,truncated,info=self.env.step(action)
  base=self.unwrapped
  matrix=rotation_conversions.quaternion_to_matrix(base.peg.pose.q)
  euler=rotation_conversions.matrix_to_euler_angles(matrix,'XYZ')
  info['diag_grasped']=base.agent.is_grasping(base.peg)
  info['diag_upright']=(torch.abs(torch.abs(euler[:,2])-np.pi/2)<0.08)
  info['diag_height_ok']=torch.abs(base.peg.pose.p[:,2]-base.peg_half_length)<0.005
  info['diag_physical_vertical']=torch.abs(matrix[:,2,0])>np.cos(0.08)
  return obs,reward,terminated,truncated,info

def main():
 p=argparse.ArgumentParser();p.add_argument('task');p.add_argument('checkpoint');p.add_argument('--spatial',action='store_true');p.add_argument('--horizons',type=int,nargs='+',default=[160,220]);p.add_argument('--seeds',type=int,nargs='+',default=[17]);p.add_argument('--episodes',type=int,default=80);p.add_argument('--output',required=True);p.add_argument('--act-horizon',type=int,default=4);a=p.parse_args()
 os.environ['DP_SPATIAL_ENCODER']='1' if a.spatial else '0'
 torch.set_num_threads(4);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
 nenv=4;assert a.episodes%nenv==0
 ck=torch.load(a.checkpoint,map_location='cuda',weights_only=False)
 env=make_eval_envs(a.task,nenv,'physx_cpu',dict(obs_mode='rgb',control_mode='pd_ee_pose',reward_mode='sparse',max_episode_steps=max(a.horizons),render_mode='rgb_array'),dict(obs_horizon=2),wrappers=[LiftDiagnostics,FlattenRGBDObservationWrapper])
 agent=Agent(env,Args(env_id=a.task,action_dim=7,obs_mode='rgb',noise_model='Unet',act_horizon=a.act_horizon)).cuda();sd=ck['ema_agent'];agent.set_action_denormalizer(sd['action_denorm_min'],sd['action_denorm_max'],'cuda');agent.load_state_dict(sd);agent.eval()
 episodes=json.loads((root/'debug/data'/a.task/'eval.json').read_text())['episodes'][:a.episodes]
 result={'task':a.task,'checkpoint':str(a.checkpoint),'checkpoint_iteration':ck.get('iteration'),'spatial':a.spatial,'episodes':a.episodes,'horizons':a.horizons,'act_horizon':a.act_horizon,'seeds':[]}
 out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
 for seed in a.seeds:
  first_all=[];end_by_h={h:[] for h in a.horizons};diagnostics={str(h):[] for h in a.horizons}
  for start in range(0,a.episodes,nenv):
   torch.manual_seed(seed+start);np.random.seed(seed+start)
   obs,_=_reset_with_kwargs_batch(env,[e['reset_kwargs'] for e in episodes[start:start+nenv]])
   first=np.full(nenv,-1,dtype=int);step=0
   seen={k:np.zeros(nenv,dtype=bool) for k in ['grasped','upright','height_ok','physical_vertical']}
   while step<max(a.horizons):
    with torch.no_grad():actions=agent.get_action(common.to_tensor(obs,'cuda')).cpu().numpy()
    for k in range(actions.shape[1]):
     obs,_,_,trunc,info=env.step(actions[:,k]);step+=1
     success=np.asarray(info['success'],dtype=bool).reshape(-1);assert len(success)==nenv
     first[(first<0)&success]=step
     current={k:np.asarray(info['diag_'+k],dtype=bool).reshape(-1) for k in seen}
     for k in seen:seen[k]|=current[k]
     if step in end_by_h:
      end_by_h[step].extend(success.tolist())
      diagnostics[str(step)].extend([{**{k+'_ever':bool(v[i]) for k,v in seen.items()},**{k+'_end':bool(v[i]) for k,v in current.items()}} for i in range(nenv)])
     if np.any(trunc):
      assert step==max(a.horizons) and np.all(trunc)
      break
   first_all.extend(first.tolist());print('EVAL',a.task,seed,start+nenv,'/',a.episodes,flush=True)
  arr=np.asarray(first_all)
  row={'policy_seed':seed,'first_success_step':first_all,'by_horizon':{str(h):{'success_once':float(np.mean((arr>0)&(arr<=h))),'success_at_end':float(np.mean(end_by_h[h]))} for h in a.horizons}}
  row['diagnostics']=diagnostics
  result['seeds'].append(row);out.write_text(json.dumps(result,indent=2));print('RESULT',row['by_horizon'],flush=True)
 env.close()
if __name__=='__main__':main()
