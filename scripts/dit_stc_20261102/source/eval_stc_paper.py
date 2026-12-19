from collections import defaultdict
from typing import Any, Optional

import numpy as np
import torch
from tqdm import tqdm

from mani_skill.utils import common


def _normalize_reset_kwargs(reset_kwargs: Optional[dict[str, Any]]) -> dict[str, Any]:
    out = dict(reset_kwargs or {})
    seed = out.get("seed", None)
    if isinstance(seed, list):
        seed = seed[0] if len(seed) > 0 else None
    if seed is not None:
        out["seed"] = int(seed)
    if out.get("options", None) is None:
        out.pop("options", None)
    return out


def _reset_with_kwargs_batch(eval_envs, reset_kwargs_batch: list[dict[str, Any]]):
    reset_kwargs_batch = [
        _normalize_reset_kwargs(reset_kwargs) for reset_kwargs in reset_kwargs_batch
    ]
    if len(reset_kwargs_batch) == 1:
        return eval_envs.reset(**reset_kwargs_batch[0])

    reset_keys = set()
    for reset_kwargs in reset_kwargs_batch:
        reset_keys.update(reset_kwargs.keys())
    non_seed_keys = sorted(reset_keys - {"seed"})

    batched_kwargs: dict[str, Any] = {}
    for key in non_seed_keys:
        value = reset_kwargs_batch[0].get(key, None)
        if any(reset_kwargs.get(key, None) != value for reset_kwargs in reset_kwargs_batch):
            raise ValueError(
                "Batched eval reset only supports identical non-seed reset kwargs. "
                "Set --num-eval-envs 1 for per-demo options."
            )
        if value is not None:
            batched_kwargs[key] = value

    seeds = [reset_kwargs.get("seed", None) for reset_kwargs in reset_kwargs_batch]
    if any(seed is not None for seed in seeds):
        if any(seed is None for seed in seeds):
            raise ValueError("Batched eval reset requires every demo to have a seed.")
        batched_kwargs["seed"] = [int(seed) for seed in seeds]
    return eval_envs.reset(**batched_kwargs)


def evaluate(
    n: int,
    agent,
    eval_envs,
    device,
    sim_backend: str,
    progress_bar: bool = True,
    reset_kwargs_list: Optional[list[dict[str, Any]]] = None,
    eval_subgoal_data=None, ce_demo_path=None, ce_indices=None, action_min=None, action_max=None,
):
    assert eval_envs.num_envs == 1, "STC CE recorder currently requires one evaluation environment"
    from utils.load_train_data_utils import load_demo_dataset
    from utils.control_error_utils import normalize_rollout_actions, compute_control_error_for_traj
    from utils.load_eval_data_utils import load_traj_mask_type_slots
    ce_data = load_demo_dataset(ce_demo_path, keys=["mas", "mask"], concat=False, traj_indices=ce_indices)
    all_slots = load_traj_mask_type_slots(ce_demo_path, num_traj=None)
    slots = [all_slots[i] for i in ce_indices]
    subgoals = eval_subgoal_data["subgoal_flat"]
    assert len(subgoals) == n == len(ce_indices) == len(reset_kwargs_list)
    executed = []
    agent.eval()
    if progress_bar:
        pbar = tqdm(total=n)
    with torch.no_grad():
        eval_metrics = defaultdict(list)
        use_demo_resets = reset_kwargs_list is not None and len(reset_kwargs_list) > 0

        def reset_eval_envs(ep_start_idx: int):
            if not use_demo_resets:
                return eval_envs.reset()
            reset_kwargs_batch = [
                reset_kwargs_list[(ep_start_idx + i) % len(reset_kwargs_list)]
                for i in range(eval_envs.num_envs)
            ]
            return _reset_with_kwargs_batch(eval_envs, reset_kwargs_batch)

        if use_demo_resets:
            print(
                f"[eval-split] evaluating with {len(reset_kwargs_list)} reset kwargs "
                "loaded from eval demo path"
            )

        obs, info = reset_eval_envs(0)
        eps_count = 0
        episode_step = 0
        prefix_success = np.zeros(eval_envs.num_envs, dtype=bool)
        while eps_count < n:
            obs = common.to_tensor(obs, device)
            condition = torch.as_tensor(subgoals[eps_count], device=device, dtype=obs['state'].dtype)
            obs['subgoal'] = condition[None, None, :].repeat(1, obs['state'].shape[1], 1)
            action_seq = agent.get_action(obs)
            if sim_backend == "physx_cpu":
                action_seq = action_seq.cpu().numpy()
            for i in range(action_seq.shape[1]):
                executed.append(np.asarray(action_seq[0, i], dtype=np.float32).copy())
                obs, rew, terminated, truncated, info = eval_envs.step(action_seq[:, i])
                episode_step += 1
                prefix_success |= np.asarray(info['success'], dtype=bool).reshape(-1)
                if episode_step == 160:
                    eval_metrics['success_once_160'].extend(prefix_success.tolist())
                if truncated.any():
                    break

            if truncated.any():
                assert truncated.all() == truncated.any(), "all episodes should truncate at the same time for fair evaluation with other algorithms"
                from evaluate.evaluate_mam import _extract_final_episode_records
                records = _extract_final_episode_records(info, eval_envs.num_envs)
                if 'final_info' not in info and len(records) == 1 and eval_envs.num_envs > 1:
                    episode = records[0]
                    records = [{k: np.asarray(v)[i] for k,v in episode.items() if not k.startswith('_')}
                               for i in range(eval_envs.num_envs)]
                for record in records:
                    for k,v in record.items():
                        if k.startswith('_'): continue
                        if torch.is_tensor(v): v = v.detach().cpu().numpy()
                        eval_metrics[k].append(np.asarray(v).reshape(-1)[0])
                ce_detail = compute_control_error_for_traj(
                    rollout_actions_norm=normalize_rollout_actions(np.stack(executed), action_min, action_max),
                    mas_t=ce_data['mas'][eps_count], mask_t=ce_data['mask'][eps_count])
                ce = ce_detail['ce_traj']
                eval_metrics['ce_all_l2'].append(ce_detail['point_error_raw_mean'])
                success = bool(eval_metrics['success_once'][-1])
                eval_metrics['ce_all'].append(ce)
                eval_metrics['ce_success' if success else 'ce_failed'].append(ce)
                eval_metrics['success_once_' + slots[eps_count]].append(float(success))
                eval_metrics['ce_' + slots[eps_count]].append(ce)
                executed = []
                eps_count += eval_envs.num_envs
                episode_step = 0
                prefix_success = np.zeros(eval_envs.num_envs, dtype=bool)
                if progress_bar:
                    pbar.update(eval_envs.num_envs)
                if use_demo_resets and eps_count < n:
                    obs, info = reset_eval_envs(eps_count)
    assert len(eval_metrics["success_once"]) == n, (len(eval_metrics["success_once"]), n)
    agent.train()
    for k in eval_metrics.keys():
        eval_metrics[k] = np.stack(eval_metrics[k])
    return eval_metrics
