import os

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import TensorDataset

from .config import Config


def _to_tensor(X, scale=False):
    """Convert (N, H, W, C) uint8-like array to a float32 tensor in [0, 1] or [-1, 1]."""
    X = np.asarray(X, dtype=np.float32)
    if scale:
        X = (X - 127.5) / 127.5
    else:
        X = X / 255.0
    X = np.transpose(X, (0, 3, 1, 2))
    return torch.tensor(X, dtype=torch.float32)


def load_real_samples(scale=False, path="face_dataset_64x64.npy", force_grayscale=False):
    """Notebook-compatible loader for the FFHQ 64x64 .npy dataset (with synthetic fallback)."""
    if not os.path.exists(path):
        print(f"Dataset {path} not found. Using synthetic random dataset for demonstration.")
        X = np.random.randint(0, 256, (100, 64, 64, 3), dtype=np.uint8)
    else:
        X = np.load(path)
    if force_grayscale and X.ndim == 4 and X.shape[-1] == 3:
        X = X.mean(axis=-1, keepdims=True).astype(np.uint8)
    return _to_tensor(X, scale=scale)


def _synthetic_array(cfg):
    channels = 1 if cfg.force_grayscale else 3
    return np.random.randint(
        0, 256, (cfg.synthetic_samples, cfg.image_size, cfg.image_size, channels), dtype=np.uint8
    )


def _load_hf_subset(cfg):
    """Download a single parquet shard (single stream, resumable, cached) and load it locally.

    Used whenever max_samples is set (prototyping): avoids streaming's parallel
    shard reads, which collapse on slow or rate-limited connections.
    """
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download, list_repo_files

    shards = sorted(
        f for f in list_repo_files(cfg.hf_dataset, repo_type="dataset")
        if f.endswith(".parquet") and f.rsplit("/", 1)[-1].startswith(f"{cfg.hf_split}-")
    )
    if not shards:
        raise ValueError(f"No parquet shards for split '{cfg.hf_split}' in {cfg.hf_dataset}")
    local_path = hf_hub_download(cfg.hf_dataset, repo_type="dataset", filename=shards[0], cache_dir=str(cfg.data_cache_dir))
    return load_dataset("parquet", data_files=local_path, split="train", cache_dir=str(cfg.data_cache_dir))


def load_hf_images(cfg):
    """Download images from a Hugging Face dataset, resize/center-crop to cfg.image_size.

    With max_samples set, only the first parquet shard of the split is
    downloaded and a shuffled subset is drawn from it; full runs load the
    complete split with the standard datasets loader.
    """
    from datasets import load_dataset

    if cfg.max_samples is not None:
        ds = _load_hf_subset(cfg)
    else:
        ds = load_dataset(cfg.hf_dataset, cfg.hf_config_name, split=cfg.hf_split, cache_dir=str(cfg.data_cache_dir))
    column = cfg.image_column
    if not column:
        for name, feat in ds.features.items():
            if feat.__class__.__name__ == "Image":
                column = name
                break
        if not column:
            raise ValueError(f"No image column found in dataset {cfg.hf_dataset}")
    if cfg.max_samples is not None:
        ds = ds.shuffle(seed=cfg.seed).select(range(min(cfg.max_samples, len(ds))))
    mode = "L" if cfg.force_grayscale else "RGB"
    size = (cfg.image_size, cfg.image_size)
    images = []
    for example in ds:
        img = example[column]
        if not isinstance(img, Image.Image):
            img = Image.fromarray(img)
        img = ImageOps.fit(img.convert(mode), size, Image.Resampling.LANCZOS)
        images.append(np.asarray(img, dtype=np.uint8))
    return np.stack(images)


def load_raw(cfg):
    """Return raw images as a (N, H, W, C) uint8 array for the configured data source."""
    if cfg.data_source == "hf":
        return load_hf_images(cfg)
    if cfg.data_source == "npy":
        if os.path.exists(cfg.npy_path):
            X = np.load(cfg.npy_path)
        else:
            print(f"Dataset {cfg.npy_path} not found. Using synthetic random dataset for demonstration.")
            X = _synthetic_array(cfg)
        if cfg.force_grayscale and X.ndim == 4 and X.shape[-1] == 3:
            X = X.mean(axis=-1, keepdims=True).astype(np.uint8)
        return X
    return _synthetic_array(cfg)


def load_data(cfg):
    """Load the configured dataset and split it into train/val tensors in [0, 1].

    Returns (train_x, val_x), each shaped (N, C, H, W). The GAN needs the [-1, 1]
    range; for uint8-derived data `x * 2 - 1` is exactly the notebook's
    (x - 127.5) / 127.5 scaling, so it is applied on demand in training.
    """
    X = load_raw(cfg)
    data = _to_tensor(X, scale=False)
    if len(data) < 2:
        return data, data
    g = torch.Generator().manual_seed(cfg.seed)
    perm = torch.randperm(len(data), generator=g)
    n_val = max(1, int(len(data) * cfg.val_fraction))
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    return data[train_idx], data[val_idx]
