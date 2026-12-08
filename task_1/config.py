from dataclasses import dataclass
from pathlib import Path

from .utils import TASK_DIR


@dataclass
class Config:
    data_source: str = "hf"  # "hf" | "npy" | "synthetic"
    # Other candidates to swap in: "cifar10", "mnist", "huggan/anime-faces"
    hf_dataset: str = "bitmind/ffhq-256"
    hf_config_name: str | None = None
    hf_split: str = "train"
    image_column: str = "image"  # empty string = auto-detect the first image column
    force_grayscale: bool = False
    image_size: int = 64
    npy_path: str = "face_dataset_64x64.npy"
    max_samples: int | None = None
    val_fraction: float = 0.1
    synthetic_samples: int = 128
    data_cache_dir: Path = TASK_DIR / "data"

    cae_latent_dim: int = 512
    vae_latent_dim: int = 64
    gan_latent_dim: int = 256
    num_filters: int = 128
    vae_filters: int = 64
    n_downsampling_layers: int = 4

    batch_size_cae: int = 64
    batch_size_vae: int = 8
    batch_size_gan: int = 64
    lr_cae: float = 1e-3
    lr_vae: float = 1e-3
    lr_gan: float = 2e-4
    beta_1: float = 0.5
    epochs_cae: int = 20
    epochs_vae: int = 20
    epochs_gan: int = 20
    sample_every: int = 5
    amp: bool = False
    compile: bool = False

    seed: int = 42
    models: tuple[str, ...] = ("cae", "vae", "gan")  # which models experiment 1 trains
    checkpoint_dir: Path = TASK_DIR / "checkpoints"
    results_dir: Path = TASK_DIR / "results"
    sample_grid_n: int = 3

    @property
    def in_channels(self):
        return 1 if self.force_grayscale else 3

    def apply_quick(self):
        self.epochs_cae = 2
        self.epochs_vae = 2
        self.epochs_gan = 2
        self.max_samples = 512
        self.sample_every = 1
