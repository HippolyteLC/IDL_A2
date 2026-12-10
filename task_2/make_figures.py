"""Post-processing figures built directly from a run's results CSVs (no checkpoints needed).

Usage: python -m task_2.make_figures <run_dir> [--formats png pdf]

Produces, in <run_dir>/results:
- exp_a_failure_heatmap_depths.{png,pdf}  per-category seq accuracy, split 90/10, all depths
- exp_a_failure_heatmap_splits.{png,pdf}  per-category seq accuracy, depth 1, all training splits
- exp_d_depth_curves.{png,pdf}            test seq accuracy vs depth per model + t2i test MSE vs depth

Heatmaps carry a bottom "example" row with one logged failure example per category.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from .data import CATEGORY_ORDER

MODELS = ("t2t_onehot", "t2t_binary", "img2t")

# Okabe-Ito colorblind-safe palette
OI_BLACK = "#000000"
OI_ORANGE = "#E69F00"
OI_SKY_BLUE = "#56B4E9"
OI_GREEN = "#009E73"
OI_BLUE = "#0072B2"
OI_VERMILION = "#D55E00"
SPLIT_COLORS = {"25/75": OI_ORANGE, "50/50": OI_SKY_BLUE, "90/10": OI_GREEN}


def _save(fig, path, formats):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        fig.savefig(str(path.with_suffix(f".{fmt}")), dpi=150, bbox_inches="tight")
    plt.close(fig)


def _split_key(split):
    return int(str(split).split("/")[0])


def _splits_present(df):
    return sorted(df["split"].unique(), key=_split_key)


def _example_texts(examples_df):
    """One logged example per category (90/10, depth 1), preferring failing predictions."""
    out = {}
    if examples_df is None or examples_df.empty:
        return out
    pool = examples_df[(examples_df["split"] == "90/10") & (examples_df["depth"] == 1)]
    for category in CATEGORY_ORDER:
        cat = pool[pool["category"] == category]
        if cat.empty:
            continue
        for model in MODELS:
            rows = cat[cat["model"] == model]
            if rows.empty:
                continue
            failures = rows[~rows["ok"].astype(bool)]
            chosen = failures.iloc[0] if len(failures) else rows.iloc[0]
            pred = str(chosen["pred"]).strip() or "\u2205"
            true = str(chosen["true"]).strip() or "\u2205"
            out[category] = f"{str(chosen['query']).strip()} = {pred}\n(true {true})"
            break
    return out


def _heatmap_figure(cats_df, example_texts, row_labels, row_slices, base_color, title, path, formats):
    """row_slices: list of (label, dataframe-of-that-row) with index=category, values=seq_acc."""
    categories = [c for c in CATEGORY_ORDER if c in set(cats_df["category"])]
    grid = np.full((len(row_labels) + 1, len(categories)), np.nan)
    for r, sub in enumerate(row_slices):
        series = sub.set_index("category")["seq_acc"]
        for j, category in enumerate(categories):
            if category in series.index:
                grid[r, j] = float(series[category])
    example_row = len(row_labels)

    cmap = LinearSegmentedColormap.from_list("okabe_ito_seq", ["#ffffff", base_color]).with_extremes(bad="#e9e9e9")
    fig, ax = plt.subplots(figsize=(max(10, 0.95 * len(categories) + 2), 0.5 * len(row_labels) + 1.6))
    im = ax.imshow(np.ma.masked_invalid(grid), cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")

    for i in range(len(row_labels)):
        for j in range(len(categories)):
            value = grid[i, j]
            if np.isnan(value):
                ax.text(j, i, "\u2013", ha="center", va="center", fontsize=7, color="#666666")
            else:
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7.5,
                        color="white" if value > 0.55 else "black")
    for j, category in enumerate(categories):
        ax.add_patch(plt.Rectangle((j - 0.5, example_row - 0.5), 1, 1, facecolor="white", edgecolor="#d9d9d9"))
        text = example_texts.get(category)
        if text:
            ax.text(j, example_row, text, ha="center", va="center", fontsize=6.5,
                    linespacing=1.3, color="black")

    ax.set_xticks(np.arange(len(categories)))
    ax.set_xticklabels(categories, rotation=45, ha="right", fontsize=8)
    ax.set_xticks(np.arange(-0.5, len(categories)), minor=True)
    ax.set_yticks(np.arange(len(row_labels) + 1))
    ax.set_yticklabels(row_labels + ["example"], fontsize=8)
    ax.grid(which="minor", color="white", linewidth=1.0)
    ax.tick_params(which="minor", length=0)
    ax.set_title(title, fontsize=11)
    fig.colorbar(im, ax=ax, shrink=0.75, label="test seq accuracy")
    fig.tight_layout()
    _save(fig, path, formats)


def _heatmap_rows(cats_df, by_depth):
    """Build (row_labels, row_slices) for one of the two heatmaps."""
    labels, slices = [], []
    if by_depth:
        pool = cats_df[cats_df["split"] == "90/10"]
        for model in MODELS:
            for depth in sorted(pool[pool["model"] == model]["depth"].unique()):
                labels.append(f"{model} \u00b7 d{depth}")
                slices.append(pool[(pool["model"] == model) & (pool["depth"] == depth)])
    else:
        pool = cats_df[cats_df["depth"] == 1]
        for model in MODELS:
            for split in _splits_present(pool):
                labels.append(f"{model} \u00b7 {split}")
                slices.append(pool[(pool["model"] == model) & (pool["split"] == split)])
    return labels, slices


def _depth_curves_figure(metrics_df, path, formats):
    depths = sorted(metrics_df["depth"].unique())
    x = np.arange(len(depths))
    splits = _splits_present(metrics_df)
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6), sharey=False)
    for ax, model in zip(axes[:3], MODELS):
        sub = metrics_df[metrics_df["model"] == model]
        for split in splits:
            rows = sub[sub["split"] == split].sort_values("depth")
            if rows.empty:
                continue
            ax.plot(x, rows["seq_acc"].to_numpy(dtype=float), marker="o",
                    color=SPLIT_COLORS.get(split, OI_BLACK), label=f"split {split}")
        ax.set_xticks(x, [str(d) for d in depths])
        ax.set_ylim(0, 1.05)
        ax.axhline(1.0, color="grey", linewidth=0.5, linestyle="--")
        ax.set_title(model, fontsize=10)
        ax.set_xlabel("lstm depth")
    axes[0].set_ylabel("test seq accuracy")
    sub = metrics_df[metrics_df["model"] == "t2i"]
    for split in splits:
        rows = sub[sub["split"] == split].sort_values("depth")
        if rows.empty:
            continue
        axes[3].plot(x, rows["mse"].to_numpy(dtype=float), marker="o",
                     color=SPLIT_COLORS.get(split, OI_BLACK), label=f"split {split}")
    axes[3].set_xticks(x, [str(d) for d in depths])
    axes[3].set_title("t2i", fontsize=10)
    axes[3].set_xlabel("lstm depth")
    axes[3].set_ylabel("test mse")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(splits), bbox_to_anchor=(0.5, 1.06), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    _save(fig, path, formats)


def make_figures(run_dir, formats=("png", "pdf")):
    results = Path(run_dir) / "results"
    cats_df = pd.read_csv(results / "failure_categories.csv")
    examples_df = pd.read_csv(results / "failure_examples.csv")
    metrics_df = pd.read_csv(results / "metrics.csv")
    examples = _example_texts(examples_df)

    labels, slices = _heatmap_rows(cats_df, by_depth=True)
    _heatmap_figure(
        cats_df, examples, labels, slices, OI_BLUE,
        "Failure-mode accuracy (split 90/10)", results / "exp_a_failure_heatmap_depths", formats,
    )
    labels, slices = _heatmap_rows(cats_df, by_depth=False)
    _heatmap_figure(
        cats_df, examples, labels, slices, OI_VERMILION,
        "Failure-mode accuracy (depth 1)", results / "exp_a_failure_heatmap_splits", formats,
    )
    _depth_curves_figure(metrics_df, results / "exp_d_depth_curves", formats)
    print(f"Wrote heatmaps + depth curves to {results}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build heatmap/curve figures from a run's results CSVs")
    parser.add_argument("run_dir", help="run directory containing results/*.csv")
    parser.add_argument("--formats", nargs="+", default=["png", "pdf"], choices=["png", "pdf"])
    args = parser.parse_args(argv)
    make_figures(args.run_dir, formats=tuple(args.formats))


if __name__ == "__main__":
    main()
