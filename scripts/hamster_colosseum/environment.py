import os
from pathlib import Path
import numpy as np
from PIL import Image
from geometry import pose_action

ROOT = Path(__file__).resolve().parents[2]
TASKS = ['close_box', 'open_drawer', 'close_laptop_lid', 'slide_block_to_target', 'basketball_in_hoop', 'reach_and_drag']


def make_env(task, seed, perturbation='none'):
    from omegaconf import OmegaConf
    from rlbench.action_modes.action_mode import MoveArmThenGripper
    from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaIK, EndEffectorPoseViaPlanning
    from rlbench.action_modes.gripper_action_modes import Discrete
    from rlbench.observation_config import ObservationConfig
    from colosseum import ASSETS_CONFIGS_FOLDER, TASKS_TTM_FOLDER
    from colosseum.rlbench.extensions.environment import EnvironmentExt
    from colosseum.rlbench.utils import name_to_class
    np.random.seed(seed)
    if not OmegaConf.has_resolver('eval'):
        # Official task configs use only integer seed + 1 expressions.
        def seed_expression(expression):
            import ast
            node=ast.parse(expression,mode='eval').body
            if isinstance(node,ast.BinOp) and isinstance(node.op,ast.Add) and isinstance(node.left,ast.Constant) and isinstance(node.right,ast.Constant):
                return int(node.left.value)+int(node.right.value)
            raise ValueError(f'Unsupported seed expression: {expression}')
        OmegaConf.register_new_resolver('eval',seed_expression)
    cfg = OmegaConf.load(Path(ASSETS_CONFIGS_FOLDER) / f'{task}.yaml')
    cfg.env.seed = seed
    matched = perturbation == 'none'
    for factor in cfg.env.scene.factors:
        factor.enabled = factor.get('name', factor.variation) == perturbation
        matched |= factor.enabled
    if not matched:
        raise ValueError(f'Unknown perturbation {perturbation} for {task}')
    obs = ObservationConfig(); obs.set_all(False); obs.set_all_low_dim(True)
    obs.front_camera.rgb = obs.front_camera.depth = True
    obs.front_camera.depth_in_meters = True
    obs.front_camera.image_size = (256, 256)
    obs.wrist_camera.rgb = True; obs.wrist_camera.image_size = (128, 128)
    controller = EndEffectorPoseViaPlanning(collision_checking=False) if os.environ.get('ROSE_COLOSSEUM_ARM','planning')=='planning' else EndEffectorPoseViaIK()
    env = EnvironmentExt(MoveArmThenGripper(controller, Discrete()), obs_config=obs,
                         headless=True, path_task_ttms=TASKS_TTM_FOLDER, env_config=cfg.env)
    env.launch()
    task_env = env.get_task(name_to_class(task)); task_env.set_variation(0)
    return env, task_env


def pack_observation(obs):
    action = pose_action(obs.gripper_pose, obs.gripper_open)
    state = np.r_[action, obs.joint_positions].astype(np.float32)
    rgb = np.concatenate([np.asarray(Image.fromarray(obs.front_rgb).resize((128, 128))), obs.wrist_rgb], axis=-1)
    return rgb, state, action


def snapshot(path, obs, instructions, seed):
    np.savez_compressed(path, rgb=obs.front_rgb, depth=obs.front_depth.astype(np.float32),
                        intrinsic=obs.misc['front_camera_intrinsics'], extrinsic=obs.misc['front_camera_extrinsics'],
                        instruction=instructions[0], seed=seed,renderer=os.environ.get('ROSE_RENDERER','unrecorded'))
