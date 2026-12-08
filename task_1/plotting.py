import os

import numpy as np
import torch
import matplotlib.pyplot as plt


def _prep_images(images, scale=False):
    if isinstance(images, torch.Tensor):
        images = images.detach().cpu().numpy()
    if images.ndim == 4 and images.shape[1] in [1, 3]:
        images = np.transpose(images, (0, 2, 3, 1))
    if scale:
        images = (images + 1.0) / 2.0
    return np.clip(images, 0.0, 1.0)


def grid_plot(images, epoch="", name="", n=3, save=False, scale=False, save_dir=None, filename=None):
    """Display a n x n grid of images; optionally save it to save_dir/filename."""
    images = _prep_images(images, scale=scale)
    fig, axes = plt.subplots(n, n, figsize=(6, 6))
    for index, ax in enumerate(axes.flat):
        if index < len(images):
            ax.imshow(images[index])
        ax.axis("off")
    fig.suptitle(f"{name} {epoch}", fontsize=14)
    plt.tight_layout()
    if save:
        save_dir = save_dir or "results"
        os.makedirs(save_dir, exist_ok=True)
        if filename is None:
            if isinstance(epoch, int):
                filename = f"generated_plot_e{epoch:03d}.png"
            else:
                filename = f"{name or 'grid'}_{epoch}.png".replace(" ", "_")
        plt.savefig(os.path.join(save_dir, filename))
        plt.close()
    else:
        plt.show()


def plot_image_rows(rows, out_path, name=""):
    """rows: list of (label, images, scale) tuples, rendered as one stacked comparison figure."""
    prepared = [(label, _prep_images(images, scale=scale)) for label, images, scale in rows]
    cols = max(len(images) for _, images in prepared)
    fig, axes = plt.subplots(len(prepared), cols, figsize=(1.6 * cols, 1.7 * len(prepared)), squeeze=False)
    for r, (label, images) in enumerate(prepared):
        for c in range(cols):
            ax = axes[r][c]
            ax.axis("off")
            if c < len(images):
                ax.imshow(images[c])
            if c == 0 and label:
                ax.text(-0.05, 0.5, label, transform=ax.transAxes, rotation=90, ha="right", va="center", fontsize=9)
    if name:
        fig.suptitle(name, fontsize=14)
    fig.tight_layout()
    os.makedirs(os.path.dirname(str(out_path)), exist_ok=True)
    fig.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)


def plot_interpolation_row(images, name, out_path, scale=False):
    """images: sequence [endpoint_a, interp_1, ..., endpoint_b]; rendered as a single row."""
    images = _prep_images(images, scale=scale)
    n = len(images)
    fig, axes = plt.subplots(1, n, figsize=(1.8 * n, 2.1), squeeze=False)
    for ax, img in zip(axes[0], images):
        ax.imshow(img)
        ax.axis("off")
    fig.suptitle(name, fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(str(out_path)), exist_ok=True)
    fig.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(histories, out_path):
    """histories: model name -> {"train_loss": [...], "val_loss": [...]} (CAE/VAE)
    or {"d_loss": [...], "g_loss": [...]} (GAN). One subplot per model."""
    fig, axes = plt.subplots(1, len(histories), figsize=(5.5 * len(histories), 4), squeeze=False)
    for ax, (name, history) in zip(axes[0], histories.items()):
        epochs = np.arange(1, max(len(v) for v in history.values()) + 1)
        if "train_loss" in history:
            ax.plot(epochs, history["train_loss"], label="train")
            ax.plot(epochs, history["val_loss"], label="val")
            ax.set_ylabel("loss")
        else:
            ax.plot(epochs, history["d_loss"], label="D loss")
            ax.plot(epochs, history["g_loss"], label="G loss")
        ax.set_title(name)
        ax.set_xlabel("epoch")
        ax.legend()
    fig.tight_layout()
    os.makedirs(os.path.dirname(str(out_path)), exist_ok=True)
    fig.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)
