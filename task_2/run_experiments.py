import argparse

import matplotlib

matplotlib.use("Agg")

from . import experiments
from .config import Config
from .data import create_data
from .runs import attach_run_dir, create_run_dir
from .utils import enable_fast_gpu, get_device, set_seed


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run task 2 RNN arithmetic experiments")
    parser.add_argument("--quick", action="store_true", help="tiny dataset + few epochs for prototyping")
    parser.add_argument("--experiments", default="a,b,c", help="comma separated subset of a,b,c")
    parser.add_argument("--splits", default=None, help="comma separated train fractions, e.g. 0.5,0.25,0.9")
    parser.add_argument("--depths", default=None, help="comma separated LSTM depths, e.g. 1,2,4,8")
    parser.add_argument("--embedding", choices=["onehot", "binary", "both"], default=None)
    parser.add_argument("--feature-extr", choices=["linear", "cnn"], default=None)
    parser.add_argument("--highest-integer", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--hidden-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--skip-training", action="store_true", help="load checkpoints instead of training")
    parser.add_argument("--run-dir", default=None, help="reuse an existing run directory")
    return parser.parse_args(argv)


def apply_overrides(cfg, args):
    overrides = {
        "embedding": args.embedding,
        "feature_extr": args.feature_extr,
        "highest_integer": args.highest_integer,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "hidden_size": args.hidden_size,
        "seed": args.seed,
    }
    for key, value in overrides.items():
        if value is not None:
            setattr(cfg, key, value)
    if args.splits:
        cfg.splits = tuple(float(s) for s in args.splits.split(","))
    if args.depths:
        cfg.depths = tuple(int(s) for s in args.depths.split(","))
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

    which = tuple(s.strip() for s in args.experiments.split(",") if s.strip())
    raw = create_data(cfg.highest_integer, operands=cfg.operands, seed=cfg.seed, data_dir=cfg.data_dir)
    print(f"Dataset: {len(raw['X_text'])} queries (highest_integer={cfg.highest_integer}, operands={cfg.operands})")
    experiments.run(cfg, device, which=which, skip_training=args.skip_training, raw=raw)


if __name__ == "__main__":
    main()
