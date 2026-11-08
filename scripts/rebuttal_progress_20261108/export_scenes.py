"""Export initial simulator geometry only; never reads demonstration actions."""
import json
import argparse
from pathlib import Path
import numpy as np
import gymnasium as gym
import mani_skill.envs
from common import ROOT, TASKS, selected_episodes, seed_of

def array(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value).reshape(-1).astype(float).tolist()

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    scenes = []
    for task in TASKS:
        env = gym.make(task, obs_mode='state_dict', control_mode='pd_ee_pose',
                       sim_backend='physx_cpu', reconfiguration_freq=1)
        for episode in selected_episodes(task):
            env.reset(seed=seed_of(episode))
            e = env.unwrapped
            length = int(episode['elapsed_steps'])
            geometry = {'table_z': 0.0}
            for field in ['cube_half_size', 'peg_half_width', 'peg_half_length', 'goal_radius']:
                if hasattr(e, field):
                    value = array(getattr(e, field))
                    geometry[field] = value[0] if len(value) == 1 else value
            objects = {name: array(getattr(e, name).pose.raw_pose)
                       for name in ['cube', 'peg'] if hasattr(e, name)}
            if task == 'PokeCube-v1':
                goal = array(e.goal_region.pose.p)
            elif task == 'PickCube-v1':
                goal = array(e.goal_site.pose.p)
            else:
                goal = None
            scene = dict(env_id=task, source_id=int(episode['source_episode_id']),
                         reset_seed=seed_of(episode), traj_len=length,
                         keypoint_budget=int(.2*length),
                         robot_base_pose=array(e.agent.robot.pose.raw_pose),
                         tcp_pose=array(e.agent.tcp.pose.raw_pose),
                         object_poses=objects, goal_pos=goal, geometry=geometry,
                         controller=dict(control_mode='pd_ee_pose', use_delta=False,
                                         normalize_action=False, ee_link='panda_hand_tcp',
                                         position_frame='root_translation'))
            scenes.append(scene)
        env.close()
        print('EXPORTED', task, len(scenes), flush=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(dict(schema_version=1, provenance='Simulator initial state only; privileged geometric input, not image perception. Length budgets from metadata only.', scenes=scenes), indent=2))

if __name__ == '__main__':
    main()
