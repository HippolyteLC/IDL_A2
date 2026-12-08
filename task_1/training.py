import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from .models import vae_loss_function
from .utils import save_checkpoint


def _make_loader(data, batch_size, shuffle=True, drop_last=False):
    batch_size = max(1, min(batch_size, len(data)))
    return DataLoader(TensorDataset(data), batch_size=batch_size, shuffle=shuffle, drop_last=drop_last)


def train_cae(
    model,
    train_x,
    val_x,
    device,
    epochs=5,
    lr=1e-3,
    batch_size=64,
    checkpoint_path=None,
    sample_hook=None,
):
    """Train a CAE with BCE reconstruction loss; returns {"train_loss": [...], "val_loss": [...]}."""
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCELoss()
    loader = _make_loader(train_x, batch_size)
    history = {"train_loss": [], "val_loss": []}
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for (batch_x,) in loader:
            batch_x = batch_x.to(device)
            optimizer.zero_grad()
            loss = criterion(model(batch_x), batch_x)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch_x)
        history["train_loss"].append(total_loss / len(train_x))

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for (batch_x,) in _make_loader(val_x, batch_size, shuffle=False):
                batch_x = batch_x.to(device)
                val_loss += criterion(model(batch_x), batch_x).item() * len(batch_x)
        history["val_loss"].append(val_loss / len(val_x))

        print(
            f"[CAE] Epoch {epoch + 1}/{epochs} - "
            f"train {history['train_loss'][-1]:.4f} - val {history['val_loss'][-1]:.4f}"
        )
        if sample_hook is not None:
            sample_hook(epoch, model)

    if checkpoint_path is not None:
        save_checkpoint(checkpoint_path, {"model": model.state_dict(), "history": history})
    return history


def train_vae(
    model,
    train_x,
    val_x,
    device,
    epochs=5,
    lr=1e-3,
    batch_size=8,
    checkpoint_path=None,
    sample_hook=None,
):
    """Train a VAE with BCE + KL loss; returns {"train_loss": [...], "val_loss": [...]}."""
    optimizer = optim.Adam(model.parameters(), lr=lr)
    loader = _make_loader(train_x, batch_size)
    history = {"train_loss": [], "val_loss": []}
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for (batch_x,) in loader:
            batch_x = batch_x.to(device)
            optimizer.zero_grad()
            recon, mu, logvar = model(batch_x)
            loss = vae_loss_function(recon, batch_x, mu, logvar)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch_x)
        history["train_loss"].append(total_loss / len(train_x))

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for (batch_x,) in _make_loader(val_x, batch_size, shuffle=False):
                batch_x = batch_x.to(device)
                recon, mu, logvar = model(batch_x)
                val_loss += vae_loss_function(recon, batch_x, mu, logvar).item() * len(batch_x)
        history["val_loss"].append(val_loss / len(val_x))

        print(
            f"[VAE] Epoch {epoch + 1}/{epochs} - "
            f"train {history['train_loss'][-1]:.4f} - val {history['val_loss'][-1]:.4f}"
        )
        if sample_hook is not None:
            sample_hook(epoch, model)

    if checkpoint_path is not None:
        save_checkpoint(checkpoint_path, {"model": model.state_dict(), "history": history})
    return history


def train_gan(
    generator,
    discriminator,
    dataset_scaled,
    latent_dim,
    device,
    n_epochs=20,
    batch_size=64,
    lr=0.0002,
    beta_1=0.5,
    fixed_noise=None,
    checkpoint_path=None,
    sample_hook=None,
):
    """Notebook GAN training loop, extended with loss history, fixed-noise sampling and checkpointing.

    dataset_scaled must be a tensor in [-1, 1]. Returns {"d_loss": [...], "g_loss": [...]}.
    """
    optimizer_d = optim.Adam(discriminator.parameters(), lr=lr, betas=(beta_1, 0.999))
    optimizer_g = optim.Adam(generator.parameters(), lr=lr, betas=(beta_1, 0.999))
    criterion = nn.BCELoss()
    loader = _make_loader(dataset_scaled, batch_size, drop_last=True)
    history = {"d_loss": [], "g_loss": []}

    for epoch in range(n_epochs):
        d_total, g_total, n_batches = 0.0, 0.0, 0
        for (real_images,) in tqdm(loader, desc=f"Epoch {epoch + 1}/{n_epochs}"):
            current_batch_size = real_images.size(0)
            real_images = real_images.to(device)

            real_labels = torch.ones(current_batch_size, 1, device=device)
            fake_labels = torch.zeros(current_batch_size, 1, device=device)

            # ---------------------
            #  Train Discriminator
            # ---------------------
            optimizer_d.zero_grad()

            # Loss on real images
            outputs_real = discriminator(real_images)
            d_loss_real = criterion(outputs_real, real_labels)

            # Loss on fake images
            z = torch.randn(current_batch_size, latent_dim, device=device)
            fake_images = generator(z)
            outputs_fake = discriminator(fake_images.detach())
            d_loss_fake = criterion(outputs_fake, fake_labels)

            d_loss = d_loss_real + d_loss_fake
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

            d_total += d_loss.item()
            g_total += g_loss.item()
            n_batches += 1

        history["d_loss"].append(d_total / max(1, n_batches))
        history["g_loss"].append(g_total / max(1, n_batches))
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
                "generator": generator.state_dict(),
                "discriminator": discriminator.state_dict(),
                "history": history,
            },
        )
    return history
