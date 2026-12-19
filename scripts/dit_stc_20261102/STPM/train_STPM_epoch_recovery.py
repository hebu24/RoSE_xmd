import os
import argparse
import random
import numpy as np
import json
from pathlib import Path
from omegaconf import OmegaConf
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingLR

from tqdm import tqdm
import wandb

from maniskill_dataset import (
    FrameManiskillDataset,
    infer_camera_info_from_h5,
    infer_state_dim_from_h5,
    infer_state_paths_from_h5,
    infer_state_schema_from_h5,
    resolve_camera_names,
    resolve_state_paths,
)
from utils.data_utils import get_valid_episodes, split_train_eval_episodes, adapt_maniskill_batch_rewind
from utils.generate_state_norm_json import compute_state_stats
from utils.train_utils import set_seed, save_ckpt, get_normalizer_from_calculated
from models.rewind_reward_model import RewardTransformer
from models.clip_encoder import FrozenCLIPEncoder
from frozen_feature_cache import FrozenFeatureDataset, load_or_build_cache

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["WANDB_IGNORE_GLOBS"] = "**/rollout/**"


def _select_clip_rgb(images: torch.Tensor) -> torch.Tensor:
    if images.shape[2] < 3:
        raise ValueError(f"Expected at least 3 channels for CLIP input, got shape {tuple(images.shape)}")
    return images[:, :, :3, :, :]


def _adapt_batch(batch, camera_names):
    if "image_embeddings" in batch:
        batch["lengths"] = batch["lengths"].squeeze(-1)
        return batch
    return adapt_maniskill_batch_rewind(batch, camera_names=camera_names)


def _encode_batch(batch, camera_names, encoder, device):
    if "image_embeddings" in batch:
        return (batch["image_embeddings"].to(device, non_blocking=True),
                batch["text_embeddings"].to(device, non_blocking=True))
    B, T = batch["image_frames"][camera_names[0]].shape[:2]
    images = [_select_clip_rgb(batch["image_frames"][key]).flatten(0, 1)
              for key in camera_names]
    # The original processor runs on CPU; avoid an unnecessary GPU round trip.
    embedded = encoder.encode_image(torch.cat(images))
    return (embedded.view(len(images), B, T, -1).permute(1, 0, 2, 3),
            encoder.encode_text(batch["tasks"]))


def _resolve_repo_path(path_str: str) -> Path:
    path = Path(str(path_str)).expanduser()
    if path.is_absolute():
        return path
    return Path.cwd() / path


def _ensure_state_norm_json(cfg) -> None:
    norm_path = _resolve_repo_path(cfg.general.state_norm_path)
    expected_dim = int(cfg.model.state_dim)
    state_paths = list(cfg.general.state_paths)

    if norm_path.exists():
        with open(norm_path, "r", encoding="utf-8") as f:
            norm_data = json.load(f)
        stats = norm_data["norm_stats"]["state"]
        actual_dim = len(stats["mean"])
        if actual_dim < expected_dim:
            raise ValueError(
                f"STPM state normalizer has {actual_dim} dims, "
                f"but model.state_dim={expected_dim}: {norm_path}"
            )
        meta = norm_data.get("meta", {})
        meta_state_paths = meta.get("state_paths")
        if meta_state_paths is not None and list(meta_state_paths) != state_paths:
            raise ValueError(
                "STPM state normalizer state_paths do not match config: "
                f"norm={meta_state_paths}, config={state_paths}"
            )
        if meta_state_paths is None:
            raise ValueError(
                "STPM state normalizer has no meta.state_paths, so semantic state "
                "alignment cannot be verified. Regenerate it with "
                "STPM/utils/generate_state_norm_json.py --config ... --overwrite."
            )
        return

    stats, state_dim, num_state_frames = compute_state_stats(
        Path(cfg.general.repo_id),
        state_paths=state_paths,
    )
    if state_dim != expected_dim:
        raise ValueError(
            f"Generated state normalizer dim={state_dim}, expected model.state_dim={expected_dim}"
        )
    output = {
        "norm_stats": {"state": stats},
        "meta": {
            "source_h5": str(cfg.general.repo_id),
            "state_paths": state_paths,
            "state_schema": OmegaConf.to_container(cfg.general.state_schema, resolve=True),
            "state_dim": state_dim,
            "num_state_frames": num_state_frames,
            "camera_names": list(cfg.general.camera_names),
            "camera_info": OmegaConf.to_container(cfg.general.camera_info, resolve=True),
        },
    }
    norm_path.parent.mkdir(parents=True, exist_ok=True)
    with open(norm_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"[Init] Generated STPM state_norm JSON: {norm_path}")


class ReWiNDWorkspace:
    def __init__(self, cfg):
        self.cfg = cfg
        self.device = torch.device(cfg.general.device if torch.cuda.is_available() else "cpu")
        print(f"[Init] Using device: {self.device}")
        set_seed(cfg.general.seed)
        configured_camera_names = getattr(cfg.general, "camera_names", "auto")
        self.camera_names = resolve_camera_names(cfg.general.repo_id, configured_camera_names)
        cfg.general.camera_names = self.camera_names
        cfg.general.camera_info = infer_camera_info_from_h5(cfg.general.repo_id)
        camera_poses = getattr(cfg.general, "camera_poses", None)
        self.camera_poses = (
            OmegaConf.to_container(camera_poses, resolve=True)
            if camera_poses is not None
            else {}
        )
        configured_state_paths = list(getattr(cfg.general, "state_paths", []) or [])
        cfg.general.state_paths = (
            resolve_state_paths(configured_state_paths)
            if configured_state_paths
            else infer_state_paths_from_h5(cfg.general.repo_id)
        )
        cfg.general.state_schema = infer_state_schema_from_h5(
            cfg.general.repo_id,
            state_paths=list(cfg.general.state_paths),
        )
        inferred_state_dim = infer_state_dim_from_h5(
            cfg.general.repo_id,
            state_paths=cfg.general.state_paths,
        )
        configured_state_dim = int(getattr(cfg.model, "state_dim", inferred_state_dim))
        if configured_state_dim != inferred_state_dim:
            print(
                f"[Init] Override STPM state_dim from config {configured_state_dim} "
                f"to H5-inferred {inferred_state_dim}."
            )
        cfg.model.state_dim = inferred_state_dim
        print(f"[Init] STPM cameras: {self.camera_names}")
        if self.camera_poses:
            print(f"[Init] STPM camera_poses: {self.camera_poses}")
        print(f"[Init] STPM state_paths: {list(cfg.general.state_paths)}")
        print(f"[Init] STPM state_schema: {OmegaConf.to_container(cfg.general.state_schema, resolve=True)}")
        print(f"[Init] STPM state_dim: {cfg.model.state_dim}")
        _ensure_state_norm_json(cfg)
        self.task_description = str(
            getattr(cfg.general, "task_description", cfg.general.task_name)
        )
        self.save_dir = Path(
            getattr(cfg.general, "output_dir", "")
            or f"{cfg.general.project_name}/{cfg.general.task_name}"
        )
        self.save_dir.mkdir(parents=True, exist_ok=True)
        print(f"[Init] Logging & ckpts to: {self.save_dir}")

    def train(self):
        cfg = self.cfg
        OmegaConf.save(cfg, self.save_dir / "config.yaml")
        wandb_mode = os.environ.get("WANDB_MODE", "disabled")
        # --- wandb ---
        wandb.init(
            project=f'{cfg.general.project_name}-{cfg.general.task_name}',
            name=f'{datetime.now().strftime("%Y.%m.%d-%H.%M.%S")}',
            config=OmegaConf.to_container(cfg, resolve=True),
            mode=wandb_mode,
        )

        # --- data ---
        valid_episodes = get_valid_episodes(cfg.general.repo_id)
        train_eps, val_eps = split_train_eval_episodes(valid_episodes, 1 - cfg.train.val_portion, seed=cfg.general.seed)

        dataset_train = FrameManiskillDataset(
            repo_id=cfg.general.repo_id,
            episodes=train_eps,
            n_obs_steps=cfg.model.n_obs_steps,
            frame_gap=cfg.model.frame_gap,
            image_names=self.camera_names,
            task_description=self.task_description,
            state_paths=cfg.general.state_paths,
        )

        dataset_val = FrameManiskillDataset(
            repo_id=cfg.general.repo_id,
            episodes=val_eps,
            n_obs_steps=cfg.model.n_obs_steps,
            frame_gap=cfg.model.frame_gap,
            image_names=self.camera_names,
            task_description=self.task_description,
            state_paths=cfg.general.state_paths,
        )

        state_normalizer = get_normalizer_from_calculated(
            cfg.general.state_norm_path,
            self.device,
            state_dim=cfg.model.state_dim,
        )

        # CLIP encoder
        clip_encoder = FrozenCLIPEncoder(cfg.encoders.vision_ckpt, self.device)
        if bool(getattr(cfg.train, "cache_frozen_features", True)):
            all_frames = FrameManiskillDataset(
                repo_id=cfg.general.repo_id, episodes=sorted(train_eps + val_eps),
                n_obs_steps=cfg.model.n_obs_steps, frame_gap=cfg.model.frame_gap,
                image_names=self.camera_names, task_description=self.task_description,
                state_paths=cfg.general.state_paths,
            )
            cache = load_or_build_cache(
                all_frames, clip_encoder,
                getattr(cfg.train, "feature_cache_path", self.save_dir / "frozen_clip_features.pt"),
                batch_size=int(getattr(cfg.train, "feature_cache_batch_size", 128)),
            )
            dataset_train = FrozenFeatureDataset(dataset_train, cache)
            dataset_val = FrozenFeatureDataset(dataset_val, cache)
            # All training inputs now reside in RAM. Multiprocess IPC costs more
            # than these small indexed gathers; keep the original batch/shuffle.
            for loader_cfg in (cfg.dataloader, cfg.val_dataloader):
                loader_cfg.num_workers = 0
                loader_cfg.persistent_workers = False
                if "prefetch_factor" in loader_cfg:
                    del loader_cfg.prefetch_factor
            del clip_encoder
            clip_encoder = None
            torch.cuda.empty_cache()
        cfg.train.cache_frozen_features = clip_encoder is None
        if cfg.train.cache_frozen_features and not hasattr(cfg.train, "max_steps"):
            # With cached features, 1k updates take seconds rather than minutes.
            # Avoid saturating disk writeback with ~680MiB native checkpoints.
            cfg.train.save_every = int(getattr(cfg.train, "cached_save_every", 5000))
        OmegaConf.save(cfg, self.save_dir / "config.yaml")
        dataloader_train = torch.utils.data.DataLoader(dataset_train, **cfg.dataloader)
        dataloader_val = torch.utils.data.DataLoader(dataset_val, **cfg.val_dataloader)
        vis_dim = 512
        txt_dim = 512

        # --- reward_model ---
        reward_model = RewardTransformer(d_model=cfg.model.d_model, 
                                  vis_emb_dim=vis_dim, 
                                  text_emb_dim=txt_dim,
                                  state_dim=cfg.model.state_dim,
                                  n_layers=cfg.model.n_layers,
                                  n_heads=cfg.model.n_heads,
                                  dropout=cfg.model.dropout,
                                  num_cameras=len(self.camera_names),
                                  ).to(self.device)
        
        if cfg.model.resume_training:
            reward_model_path = Path(cfg.model.model_path)
            reward_ckpt = torch.load(reward_model_path, map_location=self.device)
            reward_model.load_state_dict(reward_ckpt["model"])
            reward_model.to(self.device)
            reward_model.train()

        # Optimizer
        reward_optimizer = torch.optim.AdamW(
            reward_model.parameters(),
            lr=cfg.optim.lr,
            betas=tuple(cfg.optim.betas),
            eps=cfg.optim.eps,
            weight_decay=cfg.optim.weight_decay,
        )
        
        # Schedulers
        reward_warmup_scheduler = LinearLR(
            reward_optimizer,
            start_factor=1e-6 / cfg.optim.lr,  
            end_factor=1.0,
            total_iters=cfg.optim.warmup_steps
        )
        reward_cosine_scheduler = CosineAnnealingLR(
            reward_optimizer,
            T_max=cfg.optim.total_steps - cfg.optim.warmup_steps,  
            eta_min=0.0
        )
        reward_scheduler = SequentialLR(
            reward_optimizer,
            schedulers=[reward_warmup_scheduler, reward_cosine_scheduler],
            milestones=[cfg.optim.warmup_steps]
        )

        # ==================== training loop ==================================
        best_val = float("inf")
        val_loss = float("inf")
        step = 0
        start_epoch = 1
        resume_file = Path(getattr(cfg.train, "resume_from", self.save_dir / "checkpoints/reward_latest.pt"))
        if resume_file.exists() and (not hasattr(cfg.train, "max_steps") or hasattr(cfg.train, "resume_from")):
            checkpoint = torch.load(resume_file, map_location="cpu", weights_only=False)
            reward_model.load_state_dict(checkpoint["model"])
            reward_optimizer.load_state_dict(checkpoint["optimizer"])
            reward_scheduler.load_state_dict(checkpoint["scheduler"])
            step = checkpoint["step"]
            assert checkpoint["complete_epoch"] and cfg.dataloader.num_workers == 0
            assert step == checkpoint["epoch"] * len(dataloader_train)
            start_epoch = checkpoint["epoch"] + 1
            torch.set_rng_state(checkpoint["cpu_rng"].cpu())
            torch.cuda.set_rng_state(checkpoint["gpu_rng"].cpu())
            random.setstate(checkpoint["py_rng"])
            np.random.set_state(checkpoint["np_rng"])
            val_loss = checkpoint["val_loss"]
            best_path = resume_file.with_name("reward_best.pt")
            best_tmp = best_path.with_suffix(".restore")
            if checkpoint["best"] is not None:
                torch.save(checkpoint["best"], best_tmp)
                best_tmp.replace(best_path)
            else:
                assert checkpoint["best_val"] == float("inf")
            best_val = checkpoint.get("best_val", float("inf"))
            del checkpoint
            print(f"RESUME step={step} epoch={start_epoch}", flush=True)
        def save_ckpt(model, opt, ep, save_dir, input_name=None):
            folder = Path(save_dir) / "checkpoints"
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{input_name}.pt"
            temporary = path.with_suffix(".tmp")
            payload = dict(model=model.state_dict(), optimizer=opt.state_dict(),
                scheduler=reward_scheduler.state_dict(), epoch=ep, step=step,
                best_val=best_val)
            if input_name == "reward_latest":
                assert step == ep * len(dataloader_train) and cfg.dataloader.num_workers == 0
                payload.update(complete_epoch=True, cpu_rng=torch.get_rng_state(), gpu_rng=torch.cuda.get_rng_state(),
                    py_rng=random.getstate(), np_rng=np.random.get_state(), val_loss=val_loss,
                    best=(torch.load(folder/"reward_best.pt", map_location="cpu", weights_only=False)
                          if best_val < float("inf") else None))
            torch.save(payload, temporary)
            temporary.replace(path)
        for epoch in range(start_epoch, cfg.train.num_epochs + 1):
            reward_model.train()
            with tqdm(dataloader_train, desc=f"Epoch {epoch}") as pbar:
                for batch in pbar:
                    if step >= int(getattr(cfg.train, "max_steps", cfg.optim.total_steps)):
                        break
                    batch = _adapt_batch(batch, self.camera_names)
                    trg = batch["targets"].to(self.device)
                    lens = batch["lengths"].to(self.device)
                    state = batch["state"].to(self.device)
                    
                    with torch.no_grad():
                        state = state_normalizer.normalize(state)
                        img_emb, lang_emb = _encode_batch(batch, self.camera_names, clip_encoder, self.device)

                    if cfg.model.no_state:
                        state = torch.zeros_like(state, device=self.device)
                    reward_pred = reward_model(img_emb, lang_emb, state, lens)
                    reward_loss = F.mse_loss(reward_pred, trg, reduction="mean")

                    reward_optimizer.zero_grad()
                    reward_loss.backward()
                    reward_unclipped = nn.utils.clip_grad_norm_(reward_model.parameters(), float("inf")).item()
                    _ = nn.utils.clip_grad_norm_(reward_model.parameters(), cfg.train.grad_clip)
                    reward_optimizer.step()
                    reward_scheduler.step()
                    
                    if step % cfg.train.log_every == 0:
                        wandb.log({
                            "train/total_loss": reward_loss.item(),
                            "train/lr": reward_scheduler.get_last_lr()[0],
                            "train/reward_grad_norm": reward_unclipped,
                            "epoch": epoch,
                        }, step=step)
                    
                    pbar.set_postfix(loss=f"{(reward_loss.item()):.4f}")

                    step += 1

                    if step % cfg.train.log_every == 0:
                        print(f"TRAIN step={step} loss={reward_loss.item():.8f}", flush=True)

            # --- validation ---
            if epoch % cfg.train.eval_every == 0:
                reward_model.eval()
                total_loss, num = 0.0, 0
                print("running validation...")
                with torch.no_grad():
                    for batch in dataloader_val:
                        batch = _adapt_batch(batch, self.camera_names)
                        trg = batch["targets"].to(self.device)
                        lens = batch["lengths"].to(self.device)
                        state = batch["state"].to(self.device)
                        state = state_normalizer.normalize(state)

                        img_emb, lang_emb = _encode_batch(batch, self.camera_names, clip_encoder, self.device)

                        if cfg.model.no_state:
                            state = torch.zeros_like(state, device=self.device)
                        reward_pred = reward_model(img_emb, lang_emb, state, lens)
                        reward_loss = F.mse_loss(reward_pred, trg, reduction="mean")
                        total_loss += reward_loss.item()
                        num += 1

                val_loss = total_loss / num 
                print(f"[Eval] Epoch {epoch} Val L1: {val_loss:.6f}")
                wandb.log({"val/loss": val_loss}, step=step)

            torch.cuda.empty_cache()

            # --- save checkpoints ---
            # Keep temporary reproduction runs from rewriting a ~700MB checkpoint every epoch.

            if epoch == cfg.train.num_epochs or step >= int(getattr(cfg.train, "max_steps", cfg.optim.total_steps)):
                save_ckpt(reward_model, reward_optimizer, epoch, self.save_dir, input_name="reward_final")
            
            if val_loss < best_val:
                best_val = val_loss
                save_ckpt(reward_model, reward_optimizer, epoch, self.save_dir, input_name="reward_best")
            complete_epoch = step == epoch * len(dataloader_train)
            if complete_epoch and step < cfg.optim.total_steps and (
                epoch % 2 == 0 or epoch % cfg.train.eval_every == 0
            ):
                save_ckpt(reward_model, reward_optimizer, epoch, self.save_dir, input_name="reward_latest")

            if step >= int(getattr(cfg.train, "max_steps", cfg.optim.total_steps)):
                break

        print(f"Training done. Best val_loss MSE = {best_val}")
        wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parent / "config" / "rewind_maniskill.yaml",
        help="Path to STPM config yaml.",
    )
    args = parser.parse_args()
    config_path = args.config
    workspace = ReWiNDWorkspace(cfg=OmegaConf.load(config_path))
    workspace.train()
