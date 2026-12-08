import torch
import torch.nn as nn
import torch.optim as optim
from contextlib import nullcontext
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


def _setup_amp(device, amp):
    """Return (autocast context or None, GradScaler or None). bf16 preferred, fp16+scaler fallback."""
    if not amp or device.type != "cuda":
        return None, None
    if torch.cuda.is_bf16_supported():
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16), None
    return torch.autocast(device_type="cuda", dtype=torch.float16), torch.amp.GradScaler("cuda")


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
    amp=False,
):
    """Train a CAE with BCE reconstruction loss; returns {"train_loss": [...], "val_loss": [...]}."""
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCELoss()
    autocast, scaler = _setup_amp(device, amp)
    ctx = autocast if autocast is not None else nullcontext()
    pin = device.type == "cuda"
    loader = _make_loader(train_x, batch_size, pin_memory=pin)
    history = {"train_loss": [], "val_loss": []}
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for (batch_x,) in loader:
            batch_x = batch_x.to(device, non_blocking=True)
            optimizer.zero_grad()
            with ctx:
                recon = model(batch_x)
            loss = criterion(recon.float(), batch_x)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(batch_x)
        history["train_loss"].append(total_loss / len(train_x))

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for (batch_x,) in _make_loader(val_x, batch_size, shuffle=False, pin_memory=pin):
                batch_x = batch_x.to(device, non_blocking=True)
                with ctx:
                    recon = model(batch_x)
                val_loss += criterion(recon.float(), batch_x).item() * len(batch_x)
        history["val_loss"].append(val_loss / len(val_x))

        print(
            f"[CAE] Epoch {epoch + 1}/{epochs} - "
            f"train {history['train_loss'][-1]:.4f} - val {history['val_loss'][-1]:.4f}"
        )
        if sample_hook is not None:
            sample_hook(epoch, model)

    if checkpoint_path is not None:
        save_checkpoint(checkpoint_path, {"model": unwrap_model(model).state_dict(), "history": history})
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
    amp=False,
):
    """Train a VAE with BCE + KL loss; returns {"train_loss": [...], "val_loss": [...]}."""
    optimizer = optim.Adam(model.parameters(), lr=lr)
    autocast, scaler = _setup_amp(device, amp)
    ctx = autocast if autocast is not None else nullcontext()
    pin = device.type == "cuda"
    loader = _make_loader(train_x, batch_size, pin_memory=pin)
    history = {"train_loss": [], "val_loss": []}
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for (batch_x,) in loader:
            batch_x = batch_x.to(device, non_blocking=True)
            optimizer.zero_grad()
            with ctx:
                recon, mu, logvar = model(batch_x)
            loss = vae_loss_function(recon.float(), batch_x, mu.float(), logvar.float())
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(batch_x)
        history["train_loss"].append(total_loss / len(train_x))

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for (batch_x,) in _make_loader(val_x, batch_size, shuffle=False, pin_memory=pin):
                batch_x = batch_x.to(device, non_blocking=True)
                with ctx:
                    recon, mu, logvar = model(batch_x)
                val_loss += (
                    vae_loss_function(recon.float(), batch_x, mu.float(), logvar.float()).item() * len(batch_x)
                )
        history["val_loss"].append(val_loss / len(val_x))

        print(
            f"[VAE] Epoch {epoch + 1}/{epochs} - "
            f"train {history['train_loss'][-1]:.4f} - val {history['val_loss'][-1]:.4f}"
        )
        if sample_hook is not None:
            sample_hook(epoch, model)

    if checkpoint_path is not None:
        save_checkpoint(checkpoint_path, {"model": unwrap_model(model).state_dict(), "history": history})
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
    amp=False,
):
    """Notebook GAN training loop, extended with loss history, fixed-noise sampling and checkpointing.

    dataset_scaled must be a tensor in [-1, 1]. Returns {"d_loss": [...], "g_loss": [...]}.
    """
    optimizer_d = optim.Adam(discriminator.parameters(), lr=lr, betas=(beta_1, 0.999))
    optimizer_g = optim.Adam(generator.parameters(), lr=lr, betas=(beta_1, 0.999))
    criterion = nn.BCELoss()
    autocast, scaler = _setup_amp(device, amp)
    ctx = autocast if autocast is not None else nullcontext()
    loader = _make_loader(dataset_scaled, batch_size, drop_last=True, pin_memory=device.type == "cuda")
    history = {"d_loss": [], "g_loss": []}

    for epoch in range(n_epochs):
        d_total, g_total, n_batches = 0.0, 0.0, 0
        for (real_images,) in tqdm(loader, desc=f"Epoch {epoch + 1}/{n_epochs}"):
            current_batch_size = real_images.size(0)
            real_images = real_images.to(device, non_blocking=True)

            real_labels = torch.ones(current_batch_size, 1, device=device)
            fake_labels = torch.zeros(current_batch_size, 1, device=device)

            # ---------------------
            #  Train Discriminator
            # ---------------------
            optimizer_d.zero_grad()

            # Loss on real images
            with ctx:
                z = torch.randn(current_batch_size, latent_dim, device=device)
                fake_images = generator(z)
                outputs_real = discriminator(real_images)
                outputs_fake = discriminator(fake_images.detach())
            d_loss_real = criterion(outputs_real.float(), real_labels)
            d_loss_fake = criterion(outputs_fake.float(), fake_labels)

            d_loss = d_loss_real + d_loss_fake
            if scaler is not None:
                scaler.scale(d_loss).backward()
                scaler.step(optimizer_d)
                scaler.update()
            else:
                d_loss.backward()
                optimizer_d.step()

            # -----------------
            #  Train Generator
            # -----------------
            optimizer_g.zero_grad()
            with ctx:
                outputs = discriminator(fake_images)
            g_loss = criterion(outputs.float(), real_labels)  # Generator wants discriminator to output 1 (real)
            if scaler is not None:
                scaler.scale(g_loss).backward()
                scaler.step(optimizer_g)
                scaler.update()
            else:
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
                "generator": unwrap_model(generator).state_dict(),
                "discriminator": unwrap_model(discriminator).state_dict(),
                "history": history,
            },
        )
    return history
