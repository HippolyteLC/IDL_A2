import os

import numpy as np
import torch
from PIL import Image, ImageOps

from .config import Config

IMAGE_SIZE = 64
SYNTHETIC_SAMPLES = 128
HF_SPLIT = "train"


def _to_tensor(X, scale=False):
    """Convert (N, H, W, C) uint8-like array to a float32 tensor in [0, 1] or [-1, 1]."""
    X = np.asarray(X, dtype=np.float32)
    if scale:
        X = (X - 127.5) / 127.5
    else:
        X = X / 255.0
    X = np.transpose(X, (0, 3, 1, 2))
    return torch.from_numpy(np.ascontiguousarray(X))


def _synthetic_array(cfg):
    channels = 1 if cfg.force_grayscale else 3
    return np.random.randint(
        0, 256, (SYNTHETIC_SAMPLES, IMAGE_SIZE, IMAGE_SIZE, channels), dtype=np.uint8
    )


def _cached_array(path, produce):
    """Return np.load(path) if it exists, else produce() the array, save it to path and return it."""
    if path.exists():
        return np.load(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    array = produce()
    np.save(path, array)
    return array


def _hf_cache_path(cfg):
    """Cache file for the processed uint8 images (keyed by dataset, grayscale, subset size)."""
    name = cfg.hf_dataset.replace("/", "_")
    gray = "_gray" if cfg.force_grayscale else ""
    subset = "" if cfg.max_samples is None else f"_{cfg.max_samples}"
    return cfg.data_cache_dir / f"{name}_{HF_SPLIT}_{IMAGE_SIZE}{gray}{subset}.npy"


def _load_hf_subset(cfg):
    """Download a single parquet shard (single stream, resumable, cached) and load it locally.

    Used whenever max_samples is set (prototyping): avoids streaming's parallel
    shard reads, which collapse on slow or rate-limited connections.
    """
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download, list_repo_files

    shards = sorted(
        f for f in list_repo_files(cfg.hf_dataset, repo_type="dataset")
        if f.endswith(".parquet") and f.rsplit("/", 1)[-1].startswith(f"{HF_SPLIT}-")
    )
    if not shards:
        raise ValueError(f"No parquet shards for split '{HF_SPLIT}' in {cfg.hf_dataset}")
    local_path = hf_hub_download(cfg.hf_dataset, repo_type="dataset", filename=shards[0], cache_dir=str(cfg.data_cache_dir))
    return load_dataset("parquet", data_files=local_path, split=HF_SPLIT, cache_dir=str(cfg.data_cache_dir))


def _image_column(ds, dataset_name):
    for name, feat in ds.features.items():
        if feat.__class__.__name__ == "Image":
            return name
    raise ValueError(f"No image column found in dataset {dataset_name}")


def load_hf_images(cfg):
    """Download images from a Hugging Face dataset, resize/center-crop to 64x64.

    With max_samples set, only the first parquet shard of the split is
    downloaded and a shuffled subset is drawn from it; full runs load the
    complete split with the standard datasets loader. The processed uint8
    array is cached in cfg.data_cache_dir, so later runs skip the
    download+resize work entirely.
    """
    from datasets import load_dataset

    def download_and_resize():
        if cfg.max_samples is not None:
            ds = _load_hf_subset(cfg)
        else:
            ds = load_dataset(cfg.hf_dataset, split=HF_SPLIT, cache_dir=str(cfg.data_cache_dir))
        column = _image_column(ds, cfg.hf_dataset)
        if cfg.max_samples is not None:
            ds = ds.shuffle(seed=cfg.seed).select(range(min(cfg.max_samples, len(ds))))
        mode = "L" if cfg.force_grayscale else "RGB"
        size = (IMAGE_SIZE, IMAGE_SIZE)
        images = []
        for example in ds:
            img = example[column]
            if not isinstance(img, Image.Image):
                img = Image.fromarray(img)
            img = ImageOps.fit(img.convert(mode), size, Image.Resampling.LANCZOS)
            images.append(np.asarray(img, dtype=np.uint8))
        return np.stack(images)

    return _cached_array(_hf_cache_path(cfg), download_and_resize)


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
