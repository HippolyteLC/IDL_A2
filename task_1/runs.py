import dataclasses
import hashlib
import json
import platform
import subprocess
from datetime import datetime
from pathlib import Path

import torch

from .config import Config
from .utils import TASK_DIR


def _config_payload(cfg):
    """Resolved config as a JSON-safe dict (Paths as strings, tuples as lists)."""
    payload = {}
    for field in dataclasses.fields(Config):
        value = getattr(cfg, field.name)
        payload[field.name] = str(value) if isinstance(value, Path) else value
    return payload


def _runtime_payload(device):
    runtime = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device": str(device),
    }
    try:
        runtime["git_rev"] = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            cwd=str(TASK_DIR),
            check=True,
        ).stdout.strip()
    except Exception:
        runtime["git_rev"] = None
    return runtime


def config_hash(cfg):
    """Stable 6-char hash of the resolved config (hash is computed before output dirs are repointed)."""
    blob = json.dumps(_config_payload(cfg), sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:6]


def _prepare_run_dir(run_dir):
    run_dir = Path(run_dir)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run_dir / "results").mkdir(parents=True, exist_ok=True)
    return run_dir


def write_config_json(cfg, device, run_dir):
    payload = {"config": _config_payload(cfg), "runtime": _runtime_payload(device)}
    path = Path(run_dir) / "config.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return path


def create_run_dir(cfg, device, runs_root=None):
    """Create task_1/runs/<timestamp>_<config-hash>/, repoint cfg's output dirs into it and log the HPs."""
    runs_root = Path(runs_root) if runs_root is not None else TASK_DIR / "runs"
    digest = config_hash(cfg)
    run_dir = _prepare_run_dir(runs_root / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{digest}")
    counter = 1
    while (run_dir / "config.json").exists():
        counter += 1
        run_dir = _prepare_run_dir(runs_root / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{digest}_{counter}")
    cfg.checkpoint_dir = run_dir / "checkpoints"
    cfg.results_dir = run_dir / "results"
    write_config_json(cfg, device, run_dir)
    return run_dir


def attach_run_dir(cfg, run_dir, device):
    """Reuse an existing run directory for checkpoints/results; config.json is only written if absent."""
    run_dir = _prepare_run_dir(run_dir)
    cfg.checkpoint_dir = run_dir / "checkpoints"
    cfg.results_dir = run_dir / "results"
    if not (run_dir / "config.json").exists():
        write_config_json(cfg, device, run_dir)
    return run_dir
