from dataclasses import dataclass
from pathlib import Path

from .utils import TASK_DIR


@dataclass
class Config:
    data_source: str = "hf"  # "hf" | "npy" | "synthetic"
    # Other candidates to swap in: "cifar10", "mnist", "huggan/anime-faces"
    hf_dataset: str = "bitmind/ffhq-256"
    npy_path: str = "face_dataset_64x64.npy"
    max_samples: int | None = None
    val_fraction: float = 0.1
    force_grayscale: bool = False
    data_cache_dir: Path = TASK_DIR / "data"

    cae_latent_dim: int = 512
    vae_latent_dim: int = 64
    gan_latent_dim: int = 256
    num_filters: int = 128

    epochs: int = 20
    batch_size: int = 64
    lr: float = 1e-3
    gan_lr: float = 2e-4  # DCGAN learning rate; GANs need the smaller step
    sample_every: int = 5
    compile: bool = False

    seed: int = 42
    checkpoint_dir: Path = TASK_DIR / "checkpoints"
    results_dir: Path = TASK_DIR / "results"
    sample_grid_n: int = 3

    @property
    def in_channels(self):
        return 1 if self.force_grayscale else 3

    def apply_quick(self):
        self.epochs = 2
        self.max_samples = 512
        self.sample_every = 1
