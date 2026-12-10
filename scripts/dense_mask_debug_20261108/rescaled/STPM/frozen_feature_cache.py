"""Cache deterministic frozen CLIP outputs; keep STPM samples and targets unchanged."""
import hashlib
import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import transformers


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_or_build_cache(dataset, encoder, path, batch_size=128):
    """Encode each observation once with the original CPU image processor, in FP32."""
    path = Path(path)
    model_hash = hashlib.sha256()
    for name, tensor in encoder.model.state_dict().items():
        model_hash.update(name.encode())
        model_hash.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    metadata = {
        "data_sha256": file_sha256(dataset.path),
        "model_sha256": model_hash.hexdigest(),
        "processor": encoder.processor.image_processor.to_dict(),
        "transformers": transformers.__version__,
        "implementation_sha256": file_sha256(__file__),
        "encoder_sha256": file_sha256(Path(__file__).parent / "models/clip_encoder.py"),
        "cameras": dataset.image_names,
        "state_paths": dataset.state_paths,
        "episodes": sorted(dataset.episode_lengths),
        "task": dataset.task_description,
        "encoding_batch_size": batch_size,
        "do_rescale": True,
    }
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=False)
        if saved["metadata"] == metadata:
            print(f"[FeatureCache] loaded {path}", flush=True)
            return saved
        raise ValueError(f"Feature cache identity mismatch: {path}; use a new cache path")
    started = time.monotonic()
    saved = {"metadata": metadata, "episodes": {}}
    with torch.no_grad(), h5py.File(dataset.path, "r") as source:
        saved["text"] = encoder.encode_text([dataset.task_description]).cpu()[0]
        for episode in sorted(dataset.episode_lengths):
            group = source[f"traj_{episode}"]
            count = dataset.episode_lengths[episode]
            cameras = []
            for camera in dataset.image_names:
                rgb = group[f"obs/sensor_data/{camera}/rgb"]
                chunks = []
                for offset in range(0, count, batch_size):
                    # Raw float32 0..255 RGB requires the pretrained CLIP /255 rescale.
                    images = torch.from_numpy(rgb[offset:offset + batch_size].astype(np.float32))
                    images = images.permute(0, 3, 1, 2)[:, :3]
                    chunks.append(encoder.encode_image(images).cpu())
                cameras.append(torch.cat(chunks))
            states = []
            for state_path in dataset.state_paths:
                values = group[state_path][()].astype(np.float32).reshape(count, -1)
                states.append(values)
            saved["episodes"][episode] = {
                "images": torch.stack(cameras),
                "state": torch.from_numpy(np.concatenate(states, axis=-1)),
            }
            print(f"[FeatureCache] episode={episode} frames={count} elapsed={time.monotonic()-started:.1f}s", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(saved, temporary)
    temporary.replace(path)
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2))
    return saved


class FrozenFeatureDataset(torch.utils.data.Dataset):
    def __init__(self, dataset, cache):
        self.dataset = dataset
        self.cache = cache

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        source = self.dataset
        episode, anchor = source.sample_lookup[index]
        count = source.episode_lengths[episode]
        indices = source._get_sample_indices(count, anchor)
        data = self.cache["episodes"][episode]
        return {
            "image_embeddings": data["images"][:, indices],
            "text_embeddings": self.cache["text"],
            "state": data["state"][indices],
            "targets": torch.from_numpy(indices.astype(np.float32) / float(max(count - 1, 1))),
            "lengths": torch.tensor([source.sequence_length], dtype=torch.long),
            "frame_relative_indices": torch.from_numpy(source.frame_relative_indices.copy()),
            "task": source.task_description,
            "episode_index": episode,
            "anchor_index": anchor,
        }
