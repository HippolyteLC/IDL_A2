from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA


def _save(fig, out_path):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), bbox_inches="tight", dpi=150)
    plt.close(fig)


def plot_training_curves(history, out_path, title=""):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    axes[0].plot(epochs, history["train_loss"], label="train")
    axes[0].plot(epochs, history["val_loss"], label="val")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].legend()
    axes[0].set_title("loss")
    for key, ax, name in (
        ("val_char_acc", axes[1], "val char accuracy"),
        ("val_seq_acc", None, "val sequence accuracy"),
    ):
        if key in history:
            if ax is None:
                ax = axes[1].twinx()
            ax.plot(epochs, history[key], label=name)
            ax.set_ylabel(name)
            ax.legend(loc="lower right")
    axes[1].set_xlabel("epoch")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    _save(fig, out_path)


def plot_failure_bars(series, out_path, title="", figsize=(14, 5)):
    """series: list of (label, {category: seq_acc}); one grouped bar per category."""
    fig, ax = _failure_bars_axes(series, figsize)
    if title:
        ax.set_title(title)
    fig.tight_layout()
    _save(fig, out_path)


def plot_failure_bars_grid(panels, out_path, title="", ncols=1, figsize=(14, 4.6)):
    """panels: list of (panel_title, series); one grouped-bar subplot per panel."""
    n = len(panels)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(figsize[0], figsize[1] * nrows), squeeze=False)
    for i, (panel_title, series) in enumerate(panels):
        ax = axes[i // ncols][i % ncols]
        _failure_bars_draw(series, ax)
        ax.set_title(panel_title, fontsize=10)
    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")
    if title:
        fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97) if title else None)
    _save(fig, out_path)


def _failure_bars_axes(series, figsize):
    fig, ax = plt.subplots(figsize=figsize)
    _failure_bars_draw(series, ax)
    return fig, ax


def _failure_bars_draw(series, ax):
    categories = sorted({c for _, accs in series for c in accs})
    n_groups = len(series)
    width = 0.8 / max(1, n_groups)
    for g, (label, accs) in enumerate(series):
        xs = np.arange(len(categories)) + (g - (n_groups - 1) / 2) * width
        ys = [accs.get(c, np.nan) for c in categories]
        ax.bar(xs, ys, width=width, label=label)
    ax.set_xticks(np.arange(len(categories)))
    ax.set_xticklabels(categories, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("sequence accuracy (test)")
    ax.set_ylim(0, 1.05)
    ax.axhline(1.0, color="grey", linewidth=0.5, linestyle="--")
    ax.legend(fontsize=8)


def plot_failure_examples(rows, out_path, title="", examples_per_row=3):
    """rows: list of (category, [(query, pred, true), ...]) rendered as a text table."""
    fig_height = 0.35 + 0.42 * len(rows)
    fig, ax = plt.subplots(figsize=(11, max(1.5, fig_height)))
    ax.axis("off")
    y = 1.0
    dy = 1.0 / max(1, len(rows) + 1)
    for category, examples in rows:
        shown = examples[:examples_per_row]
        text = "   ".join(f"{q} -> {p} (true {t})" for q, p, t in shown)
        ax.text(0.0, y, category, fontsize=9, fontweight="bold", va="top", family="monospace")
        ax.text(0.22, y, text, fontsize=8.5, va="top", family="monospace")
        y -= dy
    if title:
        ax.set_title(title, fontsize=11)
    fig.tight_layout()
    _save(fig, out_path)


def plot_text2img_samples(samples, out_path, title=""):
    """samples: list of (query, true_answer, gt (3,28,28), gen (3,28,28))."""
    n = len(samples)
    fig, axes = plt.subplots(n, 2, figsize=(4.2, 1.7 * n), squeeze=False)
    for r, (query, answer, gt, gen) in enumerate(samples):
        gt = np.asarray(gt)
        gen = np.asarray(gen)
        if gt.ndim == 3:
            gt = gt[..., None]
            gen = gen[..., None]
        for c, img, label in ((0, gt, "target"), (1, gen, "generated")):
            ax = axes[r][c]
            ax.imshow(np.hstack([img[k][..., 0] for k in range(img.shape[0])]), cmap="gray")
            ax.axis("off")
            if r == 0:
                ax.set_title(label, fontsize=9)
        axes[r][0].set_ylabel(f"{query.strip()} = {answer.strip()}", rotation=0, ha="right", va="center", fontsize=8)
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    _save(fig, out_path)


def plot_pca_scatter(points_by_label, out_path, title=""):
    """points_by_label: label -> (n, hidden) array; all labels projected with one PCA fit."""
    labels = list(points_by_label)
    matrix = np.concatenate([points_by_label[k] for k in labels], axis=0)
    pca = PCA(n_components=2)
    proj = pca.fit_transform(matrix)
    fig, ax = plt.subplots(figsize=(7, 6))
    offsets = np.cumsum([0] + [len(points_by_label[k]) for k in labels])
    for i, label in enumerate(labels):
        sl = slice(offsets[i], offsets[i + 1])
        ax.scatter(proj[sl, 0], proj[sl, 1], s=18, alpha=0.75, label=label)
    var = pca.explained_variance_ratio_
    ax.set_xlabel(f"PC1 ({var[0] * 100:.1f}%)")
    ax.set_ylabel(f"PC2 ({var[1] * 100:.1f}%)")
    ax.legend(fontsize=8, title="LSTM depth")
    if title:
        ax.set_title(title)
    fig.tight_layout()
    _save(fig, out_path)


def plot_ood_probe(rows, out_path, title=""):
    """rows: list of (query, true_value, {model: prediction})."""
    models = list(rows[0][2])
    fig, ax = plt.subplots(figsize=(7, 0.5 + 0.4 * len(rows)))
    ax.axis("off")
    columns = ["query", "true"] + models
    table = ax.table(
        cellText=[[q, t] + [preds.get(m, "") for m in models] for q, t, preds in rows],
        colLabels=columns,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.4)
    if title:
        ax.set_title(title, fontsize=11)
    _save(fig, out_path)
