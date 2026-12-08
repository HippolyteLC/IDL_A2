import numpy as np
import torch

from .config import Config
from .models import CAE, Discriminator, Generator, VAE
from .plotting import grid_plot, plot_image_rows, plot_training_curves
from .training import train_cae, train_gan, train_vae
from .utils import load_checkpoint, save_checkpoint


def _has_model(models, name):
    """True if the experiment loop name (cae/vae/gan) has its model entry in `models`."""
    return ("gan_generator" in models) if name == "gan" else (name in models)


def _select(models, cfg):
    """Keep only the model entries needed for cfg.models (GAN also needs its discriminator)."""
    keep = set()
    if "cae" in cfg.models:
        keep.add("cae")
    if "vae" in cfg.models:
        keep.add("vae")
    if "gan" in cfg.models:
        keep.update(["gan_generator", "gan_discriminator"])
    return {name: models[name] for name in keep}


def _maybe_compile(models, cfg, device):
    if cfg.compile and device.type == "cuda":
        for name in ["cae", "vae", "gan_generator", "gan_discriminator"]:
            models[name] = torch.compile(models[name])
    return models


def build_models(cfg, device):
    return {
        "cae": CAE(in_channels=cfg.in_channels, latent_dim=cfg.cae_latent_dim, filters=cfg.num_filters).to(device),
        "vae": VAE(
            in_channels=cfg.in_channels,
            latent_dim=cfg.vae_latent_dim,
            filters=cfg.vae_filters,
            n_downsampling_layers=cfg.n_downsampling_layers,
        ).to(device),
        "gan_generator": Generator(
            latent_dim=cfg.gan_latent_dim, out_channels=cfg.in_channels, filters=cfg.num_filters
        ).to(device),
        "gan_discriminator": Discriminator(
            in_channels=cfg.in_channels, filters=cfg.num_filters
        ).to(device),
    }


def load_models(cfg, device):
    """Load checkpoints for cfg.models from cfg.checkpoint_dir; returns (models, histories)."""
    missing = [name for name in cfg.models if not (cfg.checkpoint_dir / f"{name}.pt").exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing checkpoints in {cfg.checkpoint_dir}: "
            f"{', '.join(f'{name}.pt' for name in missing)}. "
            "Train them first (without --skip-training) or point --run-dir at an existing run."
        )
    models = build_models(cfg, device)
    histories = {}
    if "cae" in cfg.models:
        ckpt = load_checkpoint(cfg.checkpoint_dir / "cae.pt", map_location=device)
        models["cae"].load_state_dict(ckpt["model"])
        histories["CAE"] = ckpt["history"]
    if "vae" in cfg.models:
        ckpt = load_checkpoint(cfg.checkpoint_dir / "vae.pt", map_location=device)
        models["vae"].load_state_dict(ckpt["model"])
        histories["VAE"] = ckpt["history"]
    if "gan" in cfg.models:
        ckpt = load_checkpoint(cfg.checkpoint_dir / "gan.pt", map_location=device)
        models["gan_generator"].load_state_dict(ckpt["generator"])
        models["gan_discriminator"].load_state_dict(ckpt["discriminator"])
        histories["GAN"] = ckpt["history"]
    models = _maybe_compile(_select(models, cfg), cfg, device)
    return models, histories


def _sample_latents(name, cfg, n, device):
    """Sample latent vectors with each model's own convention.

    CAE latents live in (0, 1) because its encoder ends in a sigmoid, so we
    sample uniformly; VAE and GAN latents are unbounded, sampled from N(0, I).
    """
    if name == "cae":
        return torch.rand(n, cfg.cae_latent_dim, device=device)
    dim = cfg.vae_latent_dim if name == "vae" else cfg.gan_latent_dim
    return torch.randn(n, dim, device=device)


def _decode(models, name, z):
    if name == "cae":
        return models["cae"].decoder(z)
    if name == "vae":
        return models["vae"].decoder(z)
    return models["gan_generator"](z)


def _save_sample_grid(images, name, epoch, cfg, scale=False):
    if (epoch + 1) % cfg.sample_every != 0 and (epoch + 1) != {
        "cae": cfg.epochs_cae,
        "vae": cfg.epochs_vae,
        "gan": cfg.epochs_gan,
    }[name]:
        return
    grid_plot(
        images,
        epoch + 1,
        name=name.upper(),
        n=cfg.sample_grid_n,
        save=True,
        scale=scale,
        save_dir=str(cfg.results_dir),
        filename=f"{name}_samples_e{epoch + 1:03d}.png",
    )


def experiment_1_training_stability(cfg, device, train_x, val_x, skip_training=False):
    """Train CAE/VAE/GAN, record per-epoch losses, save training curves and sample grids."""
    if skip_training:
        models, histories = load_models(cfg, device)
    else:
        cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        models = _maybe_compile(_select(build_models(cfg, device), cfg), cfg, device)
        histories = {}

        def cae_hook(epoch, model):
            model.eval()
            with torch.no_grad():
                recon = model(val_x[: cfg.sample_grid_n**2].to(device))
            _save_sample_grid(recon, "cae", epoch, cfg)

        if "cae" in cfg.models:
            histories["CAE"] = train_cae(
                models["cae"],
                train_x,
                val_x,
                device,
                epochs=cfg.epochs_cae,
                lr=cfg.lr_cae,
                batch_size=cfg.batch_size_cae,
                checkpoint_path=cfg.checkpoint_dir / "cae.pt",
                sample_hook=cae_hook,
                amp=cfg.amp,
            )

        def vae_hook(epoch, model):
            model.eval()
            with torch.no_grad():
                recon, _, _ = model(val_x[: cfg.sample_grid_n**2].to(device))
            _save_sample_grid(recon, "vae", epoch, cfg)

        if "vae" in cfg.models:
            histories["VAE"] = train_vae(
                models["vae"],
                train_x,
                val_x,
                device,
                epochs=cfg.epochs_vae,
                lr=cfg.lr_vae,
                batch_size=cfg.batch_size_vae,
                checkpoint_path=cfg.checkpoint_dir / "vae.pt",
                sample_hook=vae_hook,
                amp=cfg.amp,
            )

        def gan_hook(epoch, generator, fixed_noise):
            generator.eval()
            with torch.no_grad():
                samples = generator(fixed_noise)
            _save_sample_grid(samples, "gan", epoch, cfg, scale=True)
            generator.train()

        if "gan" in cfg.models:
            fixed_noise = torch.randn(cfg.sample_grid_n**2, cfg.gan_latent_dim, device=device)
            histories["GAN"] = train_gan(
                models["gan_generator"],
                models["gan_discriminator"],
                train_x * 2.0 - 1.0,
                cfg.gan_latent_dim,
                device,
                n_epochs=cfg.epochs_gan,
                batch_size=cfg.batch_size_gan,
                lr=cfg.lr_gan,
                beta_1=cfg.beta_1,
                fixed_noise=fixed_noise,
                checkpoint_path=cfg.checkpoint_dir / "gan.pt",
                sample_hook=gan_hook,
                amp=cfg.amp,
            )

    plot_training_curves(histories, cfg.results_dir / "training_curves.png")
    print(f"Saved training curves to {cfg.results_dir / 'training_curves.png'}")
    return models


def experiment_2_random_latents(cfg, device, models, val_x):
    """Compare reconstructions of real images and decodes of random latent vectors across models."""
    for name in ["cae", "vae", "gan_generator"]:
        if name in models:
            models[name].eval()
    n = cfg.sample_grid_n**2
    ref = val_x[:n].to(device)

    with torch.no_grad():
        rows = [("Real samples", ref, False)]
        if "cae" in models:
            rows.append(("CAE recon", models["cae"](ref), False))
        if "vae" in models:
            vae_recon, _, _ = models["vae"](ref)
            rows.append(("VAE recon", vae_recon, False))
    plot_image_rows(
        rows,
        cfg.results_dir / "reconstructions.png",
        name="Reconstruction comparison (CAE / VAE)",
    )

    n_random = 6
    with torch.no_grad():
        rows = []
        for name in ["cae", "vae", "gan"]:
            if _has_model(models, name):
                z = _sample_latents(name, cfg, n_random, device)
                rows.append((f"{name.upper()} decode(random z)", _decode(models, name, z), name == "gan"))
    plot_image_rows(rows, cfg.results_dir / "random_latent_decodes.png", name="Random latent decodes")
    print(f"Saved reconstruction comparison to {cfg.results_dir / 'reconstructions.png'}")
    print(f"Saved random-latent decodes to {cfg.results_dir / 'random_latent_decodes.png'}")


def experiment_3_interpolation(cfg, device, models):
    """For each model, decode two random latents and the linear interpolations between them."""
    for name in ["cae", "vae", "gan_generator"]:
        if name in models:
            models[name].eval()
    n_interp = 4
    steps = torch.linspace(0.0, 1.0, n_interp + 2, device=device).unsqueeze(1)
    rows = []
    with torch.no_grad():
        for name in ["cae", "vae", "gan"]:
            if not _has_model(models, name):
                continue
            z_a, z_b = (
                _sample_latents(name, cfg, 1, device).squeeze(0),
                _sample_latents(name, cfg, 1, device).squeeze(0),
            )
            z = (1.0 - steps) * z_a + steps * z_b
            rows.append((name.upper(), _decode(models, name, z), name == "gan"))
    if rows:
        plot_image_rows(rows, cfg.results_dir / "interpolations.png", name="Latent interpolation")
        print(f"Saved latent interpolations to {cfg.results_dir / 'interpolations.png'}")
