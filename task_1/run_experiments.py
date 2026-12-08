import argparse

import matplotlib

matplotlib.use("Agg")

from . import experiments
from .config import Config
from .data import load_data
from .runs import attach_run_dir, create_run_dir
from .utils import enable_fast_gpu, get_device, set_seed


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run task 1 generative-model experiments")
    parser.add_argument("--quick", action="store_true", help="tiny subset + few epochs for prototyping")
    parser.add_argument("--source", choices=["hf", "npy", "synthetic"], default=None)
    parser.add_argument("--dataset", default=None, help="Hugging Face dataset id, e.g. cifar10")
    parser.add_argument("--force-grayscale", action="store_true")
    parser.add_argument("--npy-path", default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--sample-every", type=int, default=None, help="save sample grids every k epochs")
    parser.add_argument("--skip-training", action="store_true", help="load checkpoints instead of training")
    parser.add_argument(
        "--run-dir",
        default=None,
        help="reuse an existing run directory (checkpoints/results/config.json) instead of creating one",
    )
    parser.add_argument("--compile", action="store_true", help="torch.compile the models (GPU only)")
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args(argv)


def apply_overrides(cfg, args):
    overrides = {
        "data_source": args.source,
        "hf_dataset": args.dataset,
        "npy_path": args.npy_path,
        "max_samples": args.max_samples,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "sample_every": args.sample_every,
        "seed": args.seed,
    }
    if args.force_grayscale:
        cfg.force_grayscale = True
    if args.compile:
        cfg.compile = True
    for key, value in overrides.items():
        if value is not None:
            setattr(cfg, key, value)
    return cfg


def main(argv=None):
    args = parse_args(argv)
    cfg = Config()
    if args.quick:
        cfg.apply_quick()
    cfg = apply_overrides(cfg, args)

    set_seed(cfg.seed)
    device = get_device()
    enable_fast_gpu(device)
    print(f"Using device: {device}")
    if args.run_dir:
        run_dir = attach_run_dir(cfg, args.run_dir, device)
        print(f"Reusing run directory: {run_dir}")
    else:
        run_dir = create_run_dir(cfg, device)
        print(f"Run directory: {run_dir}")
    print(f"Data source: {cfg.data_source} ({cfg.hf_dataset if cfg.data_source == 'hf' else cfg.npy_path if cfg.data_source == 'npy' else 'random noise'})")

    train_x, val_x = load_data(cfg)
    print(f"Train samples: {len(train_x)} - val samples: {len(val_x)} - shape: {tuple(train_x.shape[1:])}")

    models = experiments.experiment_1_training_stability(
        cfg, device, train_x, val_x, skip_training=args.skip_training
    )
    experiments.experiment_2_random_latents(cfg, device, models, val_x)
    experiments.experiment_3_interpolation(cfg, device, models)
    print("Done. Outputs are in", cfg.results_dir)


if __name__ == "__main__":
    main()
