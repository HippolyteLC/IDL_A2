# IDL_A2

Introduction to Deep Learning, Assignment 2. Task 1 (generative models) lives in [`task_1/`](task_1/); the original notebook (`A2_GenerativeModels.ipynb`) is kept as reference and is not executed directly.

## Task 1 codebase

Refactoring of the notebook into a small Python package that trains three generative models — a Convolutional Autoencoder (CAE), a Variational Autoencoder (VAE) and a GAN — on an image dataset (64x64) and runs latent-space experiments.

| Module | Purpose |
| --- | --- |
| `task_1/config.py` | All hyperparameters and data settings in one `Config` dataclass (+ `apply_quick()` prototyping mode) |
| `task_1/data.py` | Data loading: generic Hugging Face `datasets` loader (auto image-column detect, resize/center-crop to 64x64, `[0,1]` / `[-1,1]` scaling, train/val split), FFHQ `.npy` fallback, synthetic-noise fallback. Default dataset: `bitmind/ffhq-256`; subset runs (`--max-samples`) fetch a single parquet shard via `hf_hub_download` instead of the whole split |
| `task_1/models.py` | Model definitions copied from the notebook: `ConvEncoder`, `ConvDecoder`, `CAE`, `VAE` (+ loss), `Generator`, `Discriminator` |
| `task_1/training.py` | Per-model training loops returning per-epoch loss histories; checkpoint saving |
| `task_1/plotting.py` | Image grids, comparison rows, interpolation rows, loss-curve plots |
| `task_1/experiments.py` | The three experiments (below) |
| `task_1/run_experiments.py` | CLI entry point |
| `task_1/tests/test_smoke.py` | Fast smoke tests (shapes, losses, 1-epoch training, plot outputs) |

### Experiments (run in this order)

1. **Training stability** — trains all three models, recording CAE/VAE train+validation loss and GAN discriminator/generator loss per epoch. Produces `results/training_curves.png` and per-epoch sample grids (`results/{cae,vae,gan}_samples_eXXX.png`); GAN samples come from a fixed noise batch so they are comparable across epochs.
2. **Random latent comparison** — decodes randomly sampled latent vectors with each model (CAE latents sampled uniform in [0,1] since its encoder is sigmoid-bounded; VAE/GAN sample `z ~ N(0, I)`), alongside true reconstructions of real images. Produces `results/reconstructions.png` and `results/random_latent_decodes.png`.
3. **Latent interpolation** — for each model, decodes two random latents and the linear interpolations between them (endpoints + 4 midpoints). Produces `results/interpolation_{cae,vae,gan}.png`.

Model checkpoints are written to `task_1/checkpoints/` (`cae.pt`, `vae.pt`, `gan.pt`).

## Usage

```bash
# quick prototype run (tiny subset, 2 epochs, synthetic data)
python -m task_1.run_experiments --quick --source synthetic

# quick prototype run on the real dataset (downloads one ~38MB parquet shard, then cached)
python -m task_1.run_experiments --quick --source hf

# full run on a GPU machine: mixed precision + torch.compile
python -m task_1.run_experiments --source hf --amp --compile

# re-run experiments 2-3 from saved checkpoints
python -m task_1.run_experiments --skip-training
```

GPU performance notes: `--amp` enables mixed precision (bf16, fp16 fallback on older GPUs) and `--compile` wraps the models in `torch.compile`; both are no-ops on CPU. cudnn.benchmark and TF32 are enabled automatically on CUDA. For an RTX 4060 8GB the current batch sizes fit comfortably; raise the VAE batch (`--batch-size-vae 64`) for throughput if desired.

Outputs and caches: dataset cache lives in `task_1/data/`, trained weights in `task_1/checkpoints/`, all figures in `task_1/results/`.

Dependencies are listed in `requirements.txt`; install CPU torch with `pip install torch --index-url https://download.pytorch.org/whl/cpu` (see comment there for the CUDA build used on GPU machines). Device is auto-detected, so the same commands run locally (CPU) and on a GPU machine.

## Reproducibility

- All randomness (data shuffle/split, weight init, latent sampling, GAN fixed noise) is controlled by a single `--seed` (default 42) applied via `utils.set_seed`.
- The train/validation split is deterministic given the seed; experiment 2/3 latent draws are seeded the same way, so re-running with the same seed and checkpoints reproduces the same figures.
- Trained weights and per-epoch loss histories are stored in `task_1/checkpoints/*.pt`; `--skip-training` reloads them so plots can be regenerated without retraining.
- Run tests with `.venv/bin/python -m pytest -q`.
