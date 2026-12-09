import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from .models import vae_loss_function
from .utils import save_checkpoint, unwrap_model


def _make_loader(data, batch_size, shuffle=True, drop_last=False, pin_memory=False):
    batch_size = max(1, min(batch_size, len(data)))
    return DataLoader(
        TensorDataset(data),
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        pin_memory=pin_memory,
    )


def _train_autoencoder(model, train_x, val_x, device, loss_fn, epochs, lr, batch_size, label, checkpoint_path=None, sample_hook=None):
    """Shared CAE/VAE training loop; loss_fn(model(batch), batch) must return a scalar loss.

    Returns {"train_loss": [...], "val_loss": [...]}.
    """
    optimizer = optim.Adam(model.parameters(), lr=lr)
    pin = device.type == "cuda"
    train_loader = _make_loader(train_x, batch_size, drop_last=True, pin_memory=pin)
    val_loader = _make_loader(val_x, batch_size, shuffle=False, pin_memory=pin)
    history = {"train_loss": [], "val_loss": []}
    for epoch in range(epochs):
        model.train()
        total = torch.zeros((), device=device)
        n_seen = 0
        for (batch_x,) in train_loader:
            batch_x = batch_x.to(device, non_blocking=True)
            optimizer.zero_grad()
            loss = loss_fn(model(batch_x), batch_x)
            loss.backward()
            optimizer.step()
            total = total + loss.detach() * batch_x.size(0)
            n_seen += batch_x.size(0)
        history["train_loss"].append((total / n_seen).item())

        model.eval()
        total = torch.zeros((), device=device)
        with torch.no_grad():
            for (batch_x,) in val_loader:
                batch_x = batch_x.to(device, non_blocking=True)
                total = total + loss_fn(model(batch_x), batch_x) * batch_x.size(0)
        history["val_loss"].append((total / len(val_x)).item())

        print(
            f"[{label}] Epoch {epoch + 1}/{epochs} - "
            f"train {history['train_loss'][-1]:.4f} - val {history['val_loss'][-1]:.4f}"
        )
        if sample_hook is not None:
            sample_hook(epoch, model)

    if checkpoint_path is not None:
        save_checkpoint(checkpoint_path, {"model": unwrap_model(model).state_dict(), "history": history})
    return history


def train_cae(model, train_x, val_x, device, epochs=5, lr=1e-3, batch_size=64, checkpoint_path=None, sample_hook=None):
    """Train a CAE with BCE reconstruction loss; returns {"train_loss": [...], "val_loss": [...]}."""
    return _train_autoencoder(
        model,
        train_x,
        val_x,
        device,
        lambda out, x: F.binary_cross_entropy(out, x),
        epochs,
        lr,
        batch_size,
        "CAE",
        checkpoint_path=checkpoint_path,
        sample_hook=sample_hook,
    )


def train_vae(model, train_x, val_x, device, epochs=5, lr=1e-3, batch_size=64, checkpoint_path=None, sample_hook=None):
    """Train a VAE with BCE + KL loss; returns {"train_loss": [...], "val_loss": [...]}."""

    def loss_fn(out, x):
        recon, mu, logvar = out
        return vae_loss_function(recon, x, mu, logvar)

    return _train_autoencoder(
        model,
        train_x,
        val_x,
        device,
        loss_fn,
        epochs,
        lr,
        batch_size,
        "VAE",
        checkpoint_path=checkpoint_path,
        sample_hook=sample_hook,
    )



def train_gan(generator, discriminator, dataset_scaled, latent_dim, device, n_epochs=20, batch_size=64, lr=2e-4, fixed_noise=None, checkpoint_path=None, sample_hook=None):
    """Notebook GAN training loop, extended with loss history, fixed-noise sampling and checkpointing.

    dataset_scaled must be a tensor in [-1, 1]. Returns {"d_loss": [...], "g_loss": [...]}.
    """
    optimizer_d = optim.Adam(discriminator.parameters(), lr=lr, betas=(0.5, 0.999))
    optimizer_g = optim.Adam(generator.parameters(), lr=lr, betas=(0.5, 0.999))
    criterion = nn.BCELoss()
    loader = _make_loader(dataset_scaled, batch_size, drop_last=True, pin_memory=device.type == "cuda")
    history = {"d_loss": [], "g_loss": []}

    for epoch in range(n_epochs):
        d_total = torch.zeros((), device=device)
        g_total = torch.zeros((), device=device)
        n_batches = 0
        for (real_images,) in tqdm(loader, desc=f"Epoch {epoch + 1}/{n_epochs}"):
            current_batch_size = real_images.size(0)
            real_images = real_images.to(device, non_blocking=True)

            real_labels = torch.ones(current_batch_size, 1, device=device)
            fake_labels = torch.zeros(current_batch_size, 1, device=device)

            # ---------------------
            #  Train Discriminator
            # ---------------------
            optimizer_d.zero_grad()
            z = torch.randn(current_batch_size, latent_dim, device=device)
            fake_images = generator(z)
            outputs_real = discriminator(real_images)
            outputs_fake = discriminator(fake_images.detach())
            d_loss = criterion(outputs_real, real_labels) + criterion(outputs_fake, fake_labels)
            d_loss.backward()
            optimizer_d.step()

            # -----------------
            #  Train Generator
            # -----------------
            optimizer_g.zero_grad()
            outputs = discriminator(fake_images)
            g_loss = criterion(outputs, real_labels)  # Generator wants discriminator to output 1 (real)
            g_loss.backward()
            optimizer_g.step()

            d_total = d_total + d_loss.detach()
            g_total = g_total + g_loss.detach()
            n_batches += 1

        history["d_loss"].append((d_total / max(1, n_batches)).item())
        history["g_loss"].append((g_total / max(1, n_batches)).item())
        print(
            f"[GAN] Epoch {epoch + 1}/{n_epochs} - "
            f"D {history['d_loss'][-1]:.4f} - G {history['g_loss'][-1]:.4f}"
        )
        if sample_hook is not None:
            sample_hook(epoch, generator, fixed_noise)

    if checkpoint_path is not None:
        save_checkpoint(
            checkpoint_path,
            {
                "generator": unwrap_model(generator).state_dict(),
                "discriminator": unwrap_model(discriminator).state_dict(),
                "history": history,
            },
        )
    return history
