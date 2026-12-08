# IDL_A2

Introduction to Deep Learning, Assignment 2. Task 1 (generative models) lives in [`task_1/`](task_1/); the original notebook (`A2_GenerativeModels.ipynb`) is kept as reference and is not executed directly.

## Task 1 codebase

Refactoring of the notebook into a small Python package that trains three generative models — a Convolutional Autoencoder (CAE), a Variational Autoencoder (VAE) and a GAN — on an image dataset (64x64) and runs latent-space experiments.

| Module | Purpose |
| --- | --- |
| `task_1/config.py` | All hyperparameters and data settings in one `Config` dataclass (+ `apply_quick()` prototyping mode). CAE/VAE/GAN share `epochs`, `batch_size` and `lr`; only the GAN has its own `gan_lr` (DCGAN convention). |
| `task_1/data.py` | Data loading: generic Hugging Face `datasets` loader (auto image-column detect, resize/center-crop to 64x64, `[0,1]` / `[-1,1]` scaling, train/val split), FFHQ `.npy` fallback, synthetic-noise fallback. Default dataset: `bitmind/ffhq-256`; subset runs (`--max-samples`) fetch a single parquet shard via `hf_hub_download` instead of the whole split. The processed uint8 images are cached as `.npy` in `task_1/data/` keyed by dataset/grayscale/subset size, so later runs skip download+resize entirely |
| `task_1/models.py` | Model definitions copied from the notebook: `ConvEncoder`, `ConvDecoder`, `CAE`, `VAE` (+ loss), `Generator`, `Discriminator` |
| `task_1/training.py` | Training loops returning per-epoch loss histories; checkpoint saving. CAE and VAE share one `_train_autoencoder` loop (per-model loss function) |
| `task_1/plotting.py` | Image grids, comparison rows, interpolation rows, loss-curve plots |
| `task_1/experiments.py` | The three experiments (below) |
| `task_1/run_experiments.py` | CLI entry point |
| `task_1/tests/test_smoke.py` | Fast smoke tests (shapes, losses, 1-epoch training, plot outputs) |

### Experiments (run in this order)

1. **Training stability** — trains all three models, recording CAE/VAE train+validation loss and GAN discriminator/generator loss per epoch. Produces `results/training_curves.png` and per-epoch sample grids (`results/{cae,vae,gan}_samples_eXXX.png`); GAN samples come from a fixed noise batch so they are comparable across epochs.
2. **Random latent comparison** — decodes randomly sampled latent vectors with each model (CAE latents sampled uniform in [0,1] since its encoder is sigmoid-bounded; VAE/GAN sample `z ~ N(0, I)`), alongside true reconstructions of real images. Produces `results/reconstructions.png` and `results/random_latent_decodes.png`.
3. **Latent interpolation** — for each model, decodes two random latents and the linear interpolations between them (endpoints + 4 midpoints). Produces `results/interpolation_{cae,vae,gan}.png`.

Model checkpoints are written to the active run directory (see "Run directories" below).

## Usage

```bash
# quick prototype run (tiny subset, 2 epochs, synthetic data)
python -m task_1.run_experiments --quick --source synthetic

# quick prototype run on the real dataset (downloads one ~475MB parquet shard, then cached)
python -m task_1.run_experiments --quick --source hf

# full run on a GPU machine; torch.compile gives the biggest speedup for these
# small models (AMP was removed: it added cast overhead without measurable gain)
# NOTE: the full split is ~7.6GB (16 shards) - intended for the GPU box
python -m task_1.run_experiments --source hf --compile

# re-run experiments 2-3 from a previous run's checkpoints
python -m task_1.run_experiments --skip-training --run-dir task_1/runs/<run>
```

Useful flags: `--epochs`, `--batch-size`, `--sample-every`, `--max-samples`, `--source`, `--dataset`, `--npy-path`, `--force-grayscale`, `--seed`.

GPU performance notes: `--compile` wraps the models in `torch.compile`; cudnn.benchmark and TF32 are enabled automatically on CUDA. The VAE benefits most from the shared `batch_size=64` (tiny batches leave the GPU idle between kernel launches).

Outputs and caches: every invocation creates a run directory `task_1/runs/<timestamp>_<config-hash>/` containing `config.json` (the full resolved hyperparameters plus runtime info), `checkpoints/` and `results/`. `--run-dir <path>` reuses an existing run's checkpoints/results — pass the same data/HP flags as the original run (the `config.json` there is a record, not an input). The dataset cache lives in `task_1/data/` (processed images plus the HF download cache); delete it to force a fresh download/resize.

Dependencies are listed in `requirements.txt`; install CPU torch with `pip install torch --index-url https://download.pytorch.org/whl/cpu` (see comment there for the CUDA build used on GPU machines). Device is auto-detected, so the same commands run locally (CPU) and on a GPU machine.

## Reproducibility

- All randomness (data shuffle/split, weight init, latent sampling, GAN fixed noise) is controlled by a single `--seed` (default 42) applied via `utils.set_seed`.
- The train/validation split is deterministic given the seed; experiment 2/3 latent draws are seeded the same way, so re-running with the same seed and checkpoints reproduces the same figures.
- Trained weights and per-epoch loss histories are stored in each run's `checkpoints/*.pt`; `--skip-training --run-dir <run>` reloads them so plots can be regenerated without retraining. The hyperparameters that produced every run are recorded in its `config.json`.
- Caveat: `cudnn.benchmark` (enabled automatically on CUDA) lets cuDNN pick fastest kernels per shape, which can introduce tiny run-to-run numeric differences on GPU. Strict bit-wise reproducibility would require disabling it.
- Run tests with `.venv/bin/python -m pytest -q`.
