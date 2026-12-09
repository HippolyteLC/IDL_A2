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
        bars = ax.bar(xs, ys, width=width, label=label)
        for bar, y in zip(bars, ys):
            if np.isnan(y):
                continue
            ax.annotate(f"{y:.2f}", (bar.get_x() + bar.get_width() / 2, y),
                        xytext=(0, 1), textcoords="offset points",
                        ha="center", va="bottom", fontsize=6, rotation=90)
    ax.set_xticks(np.arange(len(categories)))
    ax.set_xticklabels(categories, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("sequence accuracy (test)")
    ax.set_ylim(0, 1.05)
    ax.axhline(1.0, color="grey", linewidth=0.5, linestyle="--")
    ax.legend(fontsize=8)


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


def plot_text2img_depth_comparison(rows, out_path, title=""):
    """rows: list of (query, true_answer, gt (3,28,28), {depth: gen (3,28,28)}).

    Each generated answer is drawn as its own 3-frame strip at the same scale as the target.
    """
    depths = sorted(rows[0][3])
    n = len(rows)
    fig, axes = plt.subplots(n, 1 + len(depths), figsize=(1.15 * (1 + len(depths)), 1.7 * n), squeeze=False)
    for r, (query, answer, gt, gens) in enumerate(rows):
        cols = [("target", np.asarray(gt))] + [(f"depth {d}", np.asarray(gens[d])) for d in depths]
        for c, (label, img) in enumerate(cols):
            ax = axes[r][c]
            if img.ndim == 3:
                img = img[..., None]
            ax.imshow(np.hstack([img[k][..., 0] for k in range(img.shape[0])]), cmap="gray")
            ax.axis("off")
            if r == 0:
                ax.set_title(label, fontsize=8)
        axes[r][0].set_ylabel(f"{query.strip()} = {answer.strip()}", rotation=0, ha="right", va="center", fontsize=8)
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    _save(fig, out_path)


def plot_latent_scatter_combined(series, out_path, title=""):
    """series: list of (modality, {depth_label: (n, hidden) latents}).

    One PCA over all points so every modality/depth shares the same axes. Color families
    per modality (green/blue/red), dark -> light with increasing depth.
    """
    families = {"t2t_onehot": "Greens", "t2t_binary": "Blues", "img2t": "Reds"}
    matrix = np.concatenate([pts for _, depths in series for pts in depths.values()], axis=0)
    pca = PCA(n_components=2)
    proj = pca.fit_transform(matrix)
    fig, ax = plt.subplots(figsize=(8.5, 7))
    offset = 0
    for modality, depths in series:
        cmap = plt.get_cmap(families.get(modality, "viridis"))
        ordered = sorted(depths.items(), key=lambda kv: float(kv[0].split()[-1]) if str(kv[0]).split()[-1].replace(".", "").isdigit() else np.inf)
        n_depths = len(ordered)
        for i, (depth_label, pts) in enumerate(ordered):
            color = cmap(0.8 - 0.5 * (i / max(1, n_depths - 1)))
            sl = slice(offset, offset + len(pts))
            ax.scatter(proj[sl, 0], proj[sl, 1], s=20, alpha=0.75, color=color,
                       label=f"{modality} {depth_label}")
            offset += len(pts)
    var = pca.explained_variance_ratio_
    ax.set_xlabel(f"PC1 ({var[0] * 100:.1f}%)")
    ax.set_ylabel(f"PC2 ({var[1] * 100:.1f}%)")
    ax.legend(fontsize=7, ncol=2, markerscale=1.5)
    if title:
        ax.set_title(title)
    fig.tight_layout()
    _save(fig, out_path)
