import random
from pathlib import Path

import numpy as np
import torch

TASK_DIR = Path(__file__).resolve().parent


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def enable_fast_gpu(device):
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_checkpoint(path, payload):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def unwrap_model(model):
    """Return the raw module under a torch.compile wrapper (no-op otherwise)."""
    return getattr(model, "_orig_mod", model)


def load_checkpoint(path, map_location="cpu"):
    return torch.load(path, map_location=map_location, weights_only=False)
