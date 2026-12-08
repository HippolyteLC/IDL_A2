import torch

from .config import Config
from .models import CAE, Discriminator, Generator, VAE
from .plotting import grid_plot, plot_image_rows, plot_training_curves
from .training import train_cae, train_gan, train_vae
from .utils import load_checkpoint


def build_models(cfg, device):
    """Build the CAE, VAE and GAN architectures on device."""
    return {
        "cae": CAE(in_channels=cfg.in_channels, latent_dim=cfg.cae_latent_dim, filters=cfg.num_filters).to(device),
        "vae": VAE(in_channels=cfg.in_channels, latent_dim=cfg.vae_latent_dim).to(device),
        "gan_generator": Generator(
            latent_dim=cfg.gan_latent_dim, out_channels=cfg.in_channels, filters=cfg.num_filters
        ).to(device),
        "gan_discriminator": Discriminator(in_channels=cfg.in_channels, filters=cfg.num_filters).to(device),
    }


def load_models(cfg, device):
    """Load checkpoints for all three models from cfg.checkpoint_dir; returns (models, histories)."""
    missing = [name for name in ("cae", "vae", "gan") if not (cfg.checkpoint_dir / f"{name}.pt").exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing checkpoints in {cfg.checkpoint_dir}: "
            f"{', '.join(f'{name}.pt' for name in missing)}. "
            "Train them first (without --skip-training) or point --run-dir at an existing run."
        )
    models = build_models(cfg, device)
    histories = {}
    for name in ("cae", "vae"):
        ckpt = load_checkpoint(cfg.checkpoint_dir / f"{name}.pt", map_location=device)
        models[name].load_state_dict(ckpt["model"])
        histories[name.upper()] = ckpt["history"]
    ckpt = load_checkpoint(cfg.checkpoint_dir / "gan.pt", map_location=device)
    models["gan_generator"].load_state_dict(ckpt["generator"])
    models["gan_discriminator"].load_state_dict(ckpt["discriminator"])
    histories["GAN"] = ckpt["history"]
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
    if (epoch + 1) % cfg.sample_every != 0 and (epoch + 1) != cfg.epochs:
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
        models = build_models(cfg, device)
        if cfg.compile and device.type == "cuda":
            models = {name: torch.compile(model) for name, model in models.items()}
        histories = {}

        def cae_hook(epoch, model):
            model.eval()
            with torch.no_grad():
                recon = model(val_x[: cfg.sample_grid_n**2].to(device))
            _save_sample_grid(recon, "cae", epoch, cfg)
            model.train()

        histories["CAE"] = train_cae(
            models["cae"],
            train_x,
            val_x,
            device,
            epochs=cfg.epochs,
            lr=cfg.lr,
            batch_size=cfg.batch_size,
            checkpoint_path=cfg.checkpoint_dir / "cae.pt",
            sample_hook=cae_hook,
        )

        def vae_hook(epoch, model):
            model.eval()
            with torch.no_grad():
                recon, _, _ = model(val_x[: cfg.sample_grid_n**2].to(device))
            _save_sample_grid(recon, "vae", epoch, cfg)
            model.train()

        histories["VAE"] = train_vae(
            models["vae"],
            train_x,
            val_x,
            device,
            epochs=cfg.epochs,
            lr=cfg.lr,
            batch_size=cfg.batch_size,
            checkpoint_path=cfg.checkpoint_dir / "vae.pt",
            sample_hook=vae_hook,
        )

        def gan_hook(epoch, generator, fixed_noise):
            generator.eval()
            with torch.no_grad():
                samples = generator(fixed_noise)
            _save_sample_grid(samples, "gan", epoch, cfg, scale=True)
            generator.train()

        fixed_noise = torch.randn(cfg.sample_grid_n**2, cfg.gan_latent_dim, device=device)
        histories["GAN"] = train_gan(
            models["gan_generator"],
            models["gan_discriminator"],
            train_x * 2.0 - 1.0,
            cfg.gan_latent_dim,
            device,
            n_epochs=cfg.epochs,
            batch_size=cfg.batch_size,
            lr=cfg.gan_lr,
            fixed_noise=fixed_noise,
            checkpoint_path=cfg.checkpoint_dir / "gan.pt",
            sample_hook=gan_hook,
        )

    plot_training_curves(histories, cfg.results_dir / "training_curves.png")
    print(f"Saved training curves to {cfg.results_dir / 'training_curves.png'}")
    return models


def experiment_2_random_latents(cfg, device, models, val_x):
    """Compare reconstructions of real images and decodes of random latent vectors across models."""
    for name in ["cae", "vae", "gan_generator"]:
        models[name].eval()
    ref = val_x[: cfg.sample_grid_n**2].to(device)

    with torch.no_grad():
        vae_recon, _, _ = models["vae"](ref)
        rows = [
            ("Real samples", ref, False),
            ("CAE recon", models["cae"](ref), False),
            ("VAE recon", vae_recon, False),
        ]
    plot_image_rows(
        rows,
        cfg.results_dir / "reconstructions.png",
        name="Reconstruction comparison (CAE / VAE)",
    )

    n_random = 6
    with torch.no_grad():
        rows = [
            (
                f"{name.upper()}",
                _decode(models, name, _sample_latents(name, cfg, n_random, device)),
                name == "gan",
            )
            for name in ["cae", "vae", "gan"]
        ]
    plot_image_rows(rows, cfg.results_dir / "random_latent_decodes.png", name="Random latent decodes")
    print(f"Saved reconstruction comparison to {cfg.results_dir / 'reconstructions.png'}")
    print(f"Saved random-latent decodes to {cfg.results_dir / 'random_latent_decodes.png'}")


def experiment_3_interpolation(cfg, device, models):
    """For each model, decode two random latents and the linear interpolations between them."""
    for name in ["cae", "vae", "gan_generator"]:
        models[name].eval()
    n_interp = 4
    steps = torch.linspace(0.0, 1.0, n_interp + 2, device=device).unsqueeze(1)
    with torch.no_grad():
        rows = []
        for name in ["cae", "vae", "gan"]:
            z_a = _sample_latents(name, cfg, 1, device).squeeze(0)
            z_b = _sample_latents(name, cfg, 1, device).squeeze(0)
            z = (1.0 - steps) * z_a + steps * z_b
            rows.append((name.upper(), _decode(models, name, z), name == "gan"))
    plot_image_rows(rows, cfg.results_dir / "interpolations.png", name="Latent interpolation")
    print(f"Saved latent interpolations to {cfg.results_dir / 'interpolations.png'}")
