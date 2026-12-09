from dataclasses import dataclass, field
from pathlib import Path

from .utils import TASK_DIR


@dataclass
class Config:
    highest_integer: int = 99
    operands: tuple = ("+", "-")
    embedding: str = "both"  # "onehot" | "binary" | "both" (text2text variants; img2text always one-hot)
    n_bits: int = 8
    hidden_size: int = 256
    lstm_depth: int = 1
    feature_extr: str = "linear"  # img2text feature extractor: "linear" | "cnn"
    epochs: int = 10
    batch_size: int = 0  # 0 = auto (512 on cuda, 128 on cpu)
    lr: float = 1e-3
    splits: tuple = (0.5, 0.25, 0.9)  # train fractions (test gets the rest)
    depths: tuple = (1, 2, 4, 8)
    depth_sweep_split: float = 0.9  # split whose checkpoints feed the depth comparisons (exp b/c)
    pca_inputs: int = 100
    text2img_samples: int = 5
    failure_examples: int = 3
    seed: int = 42
    data_dir: Path = TASK_DIR / "data"
    checkpoint_dir: Path = TASK_DIR / "checkpoints"
    results_dir: Path = TASK_DIR / "results"

    def apply_quick(self):
        self.highest_integer = 9
        self.epochs = 2
        self.hidden_size = 128
        self.pca_inputs = 12
        self.text2img_samples = 5
        self.failure_examples = 2

    @property
    def max_query_length(self):
        return len(str(self.highest_integer)) * 2 + 1

    @property
    def max_answer_length(self):
        return 3

    def resolved_batch_size(self, device):
        if self.batch_size:
            return self.batch_size
        return 512 if device.type == "cuda" else 128
