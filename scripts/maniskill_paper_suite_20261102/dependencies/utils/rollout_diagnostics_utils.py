from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from utils.control_error_utils import normalize_rollout_actions


ACTION_LABELS = ["x", "y", "z", "roll", "pitch", "yaw", "gripper"]


def _to_numpy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def denormalize_action_curve(
    actions_norm: np.ndarray,
    action_min: np.ndarray,
    action_max: np.ndarray,
) -> np.ndarray:
    actions_norm = np.asarray(actions_norm, dtype=np.float32)
    action_min = np.asarray(action_min, dtype=np.float32)
    action_max = np.asarray(action_max, dtype=np.float32)
    actions_denorm = actions_norm.copy()
    d = min(int(action_min.shape[0]), actions_denorm.shape[-1])
    actions_denorm[..., :d] = (
        action_min[:d] + 0.5 * (actions_norm[..., :d] + 1.0) * (action_max[:d] - action_min[:d])
    )
    return actions_denorm.astype(np.float32)


def quaternion_angle_rad(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    q1 = np.asarray(q1, dtype=np.float32)
    q2 = np.asarray(q2, dtype=np.float32)
    q1 = q1 / np.maximum(np.linalg.norm(q1, axis=-1, keepdims=True), 1e-8)
    q2 = q2 / np.maximum(np.linalg.norm(q2, axis=-1, keepdims=True), 1e-8)
    dot = np.abs(np.sum(q1 * q2, axis=-1))
    return (2.0 * np.arccos(np.clip(dot, -1.0, 1.0))).astype(np.float32)


def _finite_or_none(value):
    value = float(value)
    return value if np.isfinite(value) else None


def _first_step_over(values: np.ndarray, threshold: float):
    finite = np.asarray(values, dtype=np.float32)
    indices = np.flatnonzero(np.isfinite(finite) & (finite > float(threshold)))
    return int(indices[0]) if indices.size > 0 else None


def _safe_take_by_indices(array: np.ndarray, indices: np.ndarray) -> np.ndarray:
    if array.shape[0] == 0:
        return np.zeros((0,) + array.shape[1:], dtype=np.float32)
    indices = np.clip(np.asarray(indices, dtype=np.int64), 0, array.shape[0] - 1)
    return np.asarray(array[indices], dtype=np.float32)


def _local_pos_by_demo(eval_data: dict) -> dict[int, int]:
    demo_local_indices = eval_data.get("demo_local_indices")
    if demo_local_indices is None:
        demo_local_indices = list(range(len(eval_data["mas"])))
    return {int(demo_idx): pos for pos, demo_idx in enumerate(demo_local_indices)}


def compute_rollout_diagnostic_curves(
    eval_data: dict,
    rollout_record: dict,
    action_min: np.ndarray,
    action_max: np.ndarray,
) -> dict:
    local_pos = _local_pos_by_demo(eval_data)[int(rollout_record["demo_local_idx"])]
    executed_actions_denorm = np.asarray(
        rollout_record["executed_actions_denorm"], dtype=np.float32
    )
    executed_actions_norm = normalize_rollout_actions(
        executed_actions_denorm,
        action_min=action_min,
        action_max=action_max,
    )
    action_dim = int(executed_actions_norm.shape[1])
    matched_indices = np.asarray(
        rollout_record.get("matched_mas_indices", []), dtype=np.int64
    )
    if matched_indices.shape[0] != executed_actions_norm.shape[0]:
        matched_indices = np.arange(executed_actions_norm.shape[0], dtype=np.int64)

    expert_actions_norm = np.asarray(eval_data["expert_actions_norm"][local_pos], dtype=np.float32)
    expert_actions_norm_matched = _safe_take_by_indices(
        expert_actions_norm[:, :action_dim], matched_indices
    )
    expert_actions_denorm_matched = denormalize_action_curve(
        expert_actions_norm_matched,
        action_min=action_min,
        action_max=action_max,
    )

    mas_t = _to_numpy(eval_data["mas"][local_pos]).astype(np.float32)
    mask_t = _to_numpy(eval_data["mas_mask"][local_pos]).astype(np.float32)
    step_ce_raw = np.full((executed_actions_norm.shape[0],), np.nan, dtype=np.float32)
    step_ce_normalized = np.full_like(step_ce_raw, np.nan)
    step_known_dim_count = np.zeros_like(step_ce_raw, dtype=np.int32)
    for step_idx, mas_idx in enumerate(np.clip(matched_indices, 0, mas_t.shape[0] - 1)):
        dims_idx = np.where(mask_t[mas_idx, :action_dim] > 0.5)[0]
        if dims_idx.size == 0:
            continue
        target_vec = mas_t[mas_idx, dims_idx]
        error = float(np.linalg.norm(executed_actions_norm[step_idx, dims_idx] - target_vec))
        step_ce_raw[step_idx] = error
        step_ce_normalized[step_idx] = error / float(dims_idx.size)
        step_known_dim_count[step_idx] = int(dims_idx.size)

    rollout_tcp_pose = np.asarray(rollout_record.get("rollout_tcp_pose", []), dtype=np.float32)
    expert_tcp_pose = np.asarray(eval_data["expert_tcp_pose"][local_pos], dtype=np.float32)
    state_match_indices = np.clip(matched_indices + 1, 0, max(0, expert_tcp_pose.shape[0] - 1))
    expert_tcp_after_matched = _safe_take_by_indices(expert_tcp_pose, state_match_indices)
    rollout_tcp_after_action = rollout_tcp_pose[1 : 1 + executed_actions_norm.shape[0]]
    n_tcp = min(rollout_tcp_after_action.shape[0], expert_tcp_after_matched.shape[0])
    rollout_tcp_after_action = rollout_tcp_after_action[:n_tcp]
    expert_tcp_after_matched = expert_tcp_after_matched[:n_tcp]
    tcp_pos_deviation = np.linalg.norm(
        rollout_tcp_after_action[:, :3] - expert_tcp_after_matched[:, :3],
        axis=1,
    ).astype(np.float32)
    tcp_rot_deviation_rad = quaternion_angle_rad(
        rollout_tcp_after_action[:, 3:7],
        expert_tcp_after_matched[:, 3:7],
    )

    action_l2_all_dims = np.linalg.norm(
        executed_actions_norm - expert_actions_norm_matched,
        axis=1,
    ).astype(np.float32)
    action_mae_all_dims = np.mean(
        np.abs(executed_actions_norm - expert_actions_norm_matched),
        axis=1,
    ).astype(np.float32)

    return dict(
        demo_local_idx=int(rollout_record["demo_local_idx"]),
        source_episode_id=int(rollout_record["source_episode_id"]),
        success_once=bool(rollout_record["success_once"]),
        success_at_end=bool(rollout_record["success_at_end"]),
        episode_len=int(rollout_record["episode_len"]),
        executed_actions_denorm=executed_actions_denorm,
        executed_actions_norm=executed_actions_norm,
        expert_actions_denorm_matched=expert_actions_denorm_matched,
        expert_actions_norm_matched=expert_actions_norm_matched,
        matched_mas_indices=matched_indices.astype(np.int64),
        matched_mas_progress=np.asarray(
            rollout_record.get("matched_mas_progress", []), dtype=np.float32
        ),
        stpm_progress=np.asarray(
            rollout_record.get("stpm_progress", []), dtype=np.float32
        ),
        chunk_anchor_mas_indices=np.asarray(
            rollout_record.get("chunk_anchor_mas_indices", []), dtype=np.int64
        ),
        chunk_action_indices=np.asarray(
            rollout_record.get("chunk_action_indices", []), dtype=np.int64
        ),
        step_ce_raw=step_ce_raw,
        step_ce_normalized=step_ce_normalized,
        step_known_dim_count=step_known_dim_count,
        action_l2_all_dims=action_l2_all_dims,
        action_mae_all_dims=action_mae_all_dims,
        rollout_tcp_pose=rollout_tcp_pose,
        expert_tcp_pose=expert_tcp_pose,
        rollout_tcp_after_action=rollout_tcp_after_action,
        expert_tcp_after_matched=expert_tcp_after_matched,
        tcp_pos_deviation=tcp_pos_deviation,
        tcp_rot_deviation_rad=tcp_rot_deviation_rad,
        tcp_rot_deviation_deg=np.degrees(tcp_rot_deviation_rad).astype(np.float32),
    )


def _plot_tcp(curves: dict, path: Path) -> None:
    steps = np.arange(curves["rollout_tcp_after_action"].shape[0])
    fig, axes = plt.subplots(5, 1, figsize=(11, 12), sharex=True)
    labels = ["tcp_x", "tcp_y", "tcp_z"]
    for dim, label in enumerate(labels):
        axes[dim].plot(steps, curves["rollout_tcp_after_action"][:, dim], label="rollout")
        axes[dim].plot(steps, curves["expert_tcp_after_matched"][:, dim], label="expert_matched")
        axes[dim].set_ylabel(label)
        axes[dim].grid(True, alpha=0.3)
    axes[3].plot(steps, curves["tcp_pos_deviation"], color="tab:red")
    axes[3].set_ylabel("pos_dev_m")
    axes[3].grid(True, alpha=0.3)
    axes[4].plot(steps, curves["tcp_rot_deviation_deg"], color="tab:purple")
    axes[4].set_ylabel("rot_dev_deg")
    axes[4].set_xlabel("rollout step")
    axes[4].grid(True, alpha=0.3)
    axes[0].legend(loc="best")
    fig.suptitle(f"demo {curves['demo_local_idx']} TCP rollout vs matched expert")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_action(curves: dict, path: Path) -> None:
    rollout = curves["executed_actions_denorm"]
    expert = curves["expert_actions_denorm_matched"]
    steps = np.arange(rollout.shape[0])
    n_dim = rollout.shape[1]
    fig, axes = plt.subplots(n_dim, 1, figsize=(11, max(8, 1.8 * n_dim)), sharex=True)
    if n_dim == 1:
        axes = [axes]
    for dim in range(n_dim):
        label = ACTION_LABELS[dim] if dim < len(ACTION_LABELS) else f"a{dim}"
        axes[dim].plot(steps, rollout[:, dim], label="rollout")
        axes[dim].plot(steps, expert[:, dim], label="expert_matched")
        axes[dim].set_ylabel(label)
        axes[dim].grid(True, alpha=0.3)
    axes[-1].set_xlabel("rollout step")
    axes[0].legend(loc="best")
    fig.suptitle(f"demo {curves['demo_local_idx']} denorm action")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_ce_progress(curves: dict, path: Path) -> None:
    steps = np.arange(curves["executed_actions_denorm"].shape[0])
    fig, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
    axes[0].plot(steps, curves["step_ce_normalized"], label="masked_step_ce")
    axes[0].plot(steps, curves["action_mae_all_dims"], label="all_dim_action_mae", alpha=0.8)
    axes[0].set_ylabel("action error")
    axes[0].legend(loc="best")
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(steps, curves["stpm_progress"], label="stpm_progress")
    axes[1].plot(steps, curves["matched_mas_progress"], label="matched_mas_progress")
    axes[1].set_ylabel("progress")
    axes[1].legend(loc="best")
    axes[1].grid(True, alpha=0.3)
    axes[2].plot(steps, curves["matched_mas_indices"], label="matched_mas_index")
    axes[2].plot(steps, curves["chunk_anchor_mas_indices"], label="chunk_anchor_index", alpha=0.75)
    axes[2].set_ylabel("MAS index")
    axes[2].legend(loc="best")
    axes[2].grid(True, alpha=0.3)
    axes[3].plot(steps, curves["step_known_dim_count"], label="known dims")
    axes[3].plot(steps, curves["chunk_action_indices"], label="chunk action idx", alpha=0.75)
    axes[3].set_ylabel("count / idx")
    axes[3].set_xlabel("rollout step")
    axes[3].legend(loc="best")
    axes[3].grid(True, alpha=0.3)
    fig.suptitle(f"demo {curves['demo_local_idx']} CE / progress")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _summary_from_curves(curves: dict, ce_result: dict | None, video_path: str | None) -> dict:
    pos_dev = np.asarray(curves["tcp_pos_deviation"], dtype=np.float32)
    rot_dev_deg = np.asarray(curves["tcp_rot_deviation_deg"], dtype=np.float32)
    step_ce = np.asarray(curves["step_ce_normalized"], dtype=np.float32)
    action_mae = np.asarray(curves["action_mae_all_dims"], dtype=np.float32)
    matched_indices = np.asarray(curves["matched_mas_indices"], dtype=np.int64)
    return dict(
        demo_local_idx=int(curves["demo_local_idx"]),
        source_episode_id=int(curves["source_episode_id"]),
        success_once=bool(curves["success_once"]),
        success_at_end=bool(curves["success_at_end"]),
        episode_len=int(curves["episode_len"]),
        ce_traj=None if ce_result is None else _finite_or_none(ce_result.get("ce_traj", np.nan)),
        mean_step_ce=_finite_or_none(np.nanmean(step_ce)) if step_ce.size else None,
        max_step_ce=_finite_or_none(np.nanmax(step_ce)) if step_ce.size else None,
        mean_action_mae_all_dims=_finite_or_none(np.nanmean(action_mae)) if action_mae.size else None,
        max_tcp_pos_dev_m=_finite_or_none(np.nanmax(pos_dev)) if pos_dev.size else None,
        final_tcp_pos_dev_m=_finite_or_none(pos_dev[-1]) if pos_dev.size else None,
        max_tcp_rot_dev_deg=_finite_or_none(np.nanmax(rot_dev_deg)) if rot_dev_deg.size else None,
        final_tcp_rot_dev_deg=_finite_or_none(rot_dev_deg[-1]) if rot_dev_deg.size else None,
        first_pos_dev_gt_1cm_step=_first_step_over(pos_dev, 0.01),
        first_pos_dev_gt_2cm_step=_first_step_over(pos_dev, 0.02),
        first_rot_dev_gt_10deg_step=_first_step_over(rot_dev_deg, 10.0),
        final_matched_mas_index=int(matched_indices[-1]) if matched_indices.size else None,
        video_path=video_path,
    )


def save_rollout_diagnostics(
    eval_data: dict,
    rollout_records: list[dict],
    per_traj_results: list[dict],
    action_min: np.ndarray,
    action_max: np.ndarray,
    output_dir: str | Path,
    create_plots: bool = True,
) -> dict:
    output_dir = Path(output_dir)
    npz_dir = output_dir / "npz"
    plot_dir = output_dir / "plots"
    npz_dir.mkdir(parents=True, exist_ok=True)
    if create_plots:
        plot_dir.mkdir(parents=True, exist_ok=True)

    ce_by_demo = {int(item["demo_local_idx"]): item for item in per_traj_results}
    summaries = []
    for record in sorted(rollout_records, key=lambda item: int(item["demo_local_idx"])):
        curves = compute_rollout_diagnostic_curves(
            eval_data=eval_data,
            rollout_record=record,
            action_min=action_min,
            action_max=action_max,
        )
        demo_idx = int(curves["demo_local_idx"])
        npz_path = npz_dir / f"demo_{demo_idx:04d}_diagnostics.npz"
        np.savez_compressed(npz_path, **curves)
        if create_plots:
            _plot_tcp(curves, plot_dir / f"demo_{demo_idx:04d}_tcp.png")
            _plot_action(curves, plot_dir / f"demo_{demo_idx:04d}_action_denorm.png")
            _plot_ce_progress(curves, plot_dir / f"demo_{demo_idx:04d}_ce_progress.png")
        summaries.append(
            _summary_from_curves(
                curves=curves,
                ce_result=ce_by_demo.get(demo_idx),
                video_path=record.get("video_path"),
            )
        )

    summary = {
        "output_dir": str(output_dir.resolve()),
        "num_rollouts": len(summaries),
        "per_demo": summaries,
    }
    summary_path = output_dir / "diagnostic_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    annotation_path = output_dir / "failure_annotation_template.csv"
    fieldnames = [
        "demo_local_idx",
        "source_episode_id",
        "success_once",
        "success_at_end",
        "ce_traj",
        "max_tcp_pos_dev_m",
        "max_tcp_rot_dev_deg",
        "first_pos_dev_gt_1cm_step",
        "first_pos_dev_gt_2cm_step",
        "first_rot_dev_gt_10deg_step",
        "failure_stage",
        "failure_type",
        "notes",
        "video_path",
    ]
    with annotation_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for item in summaries:
            row = {key: item.get(key, "") for key in fieldnames}
            row["failure_stage"] = "" if not item["success_once"] else "success"
            row["failure_type"] = "" if not item["success_once"] else "success"
            row["notes"] = ""
            writer.writerow(row)

    md_path = output_dir / "diagnostic_summary.md"
    with md_path.open("w", encoding="utf-8") as f:
        f.write("# P5 Rollout Diagnostics\n\n")
        f.write(f"- npz: `{npz_dir}`\n")
        if create_plots:
            f.write(f"- plots: `{plot_dir}`\n")
        f.write(f"- annotation: `{annotation_path}`\n\n")
        f.write("| demo | success | ce | max_pos_dev_m | max_rot_dev_deg | video |\n")
        f.write("|---:|:---:|---:|---:|---:|---|\n")
        for item in summaries:
            f.write(
                f"| {item['demo_local_idx']} | {item['success_once']} | "
                f"{item['ce_traj']} | {item['max_tcp_pos_dev_m']} | "
                f"{item['max_tcp_rot_dev_deg']} | {item.get('video_path') or ''} |\n"
            )

    return {
        "diagnostics_dir": str(output_dir.resolve()),
        "summary_path": str(summary_path.resolve()),
        "annotation_path": str(annotation_path.resolve()),
        "markdown_path": str(md_path.resolve()),
    }
