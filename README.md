# IDL_A2

Introduction to Deep Learning, Assignment 2. Task 1 (generative models) lives in [`task_1/`](task_1/) and task 2 (RNN arithmetic) in [`task_2/`](task_2/); the original notebooks are kept as reference and are not executed directly.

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

## Task 2 codebase

Refactoring of `task_2/A2_RNNs.ipynb` into a package that trains seq2seq RNNs on arithmetic: text-to-text (one-hot and binary encodings), image-to-text (MNIST-digit-rendered queries) and text-to-image (rendered answers). Highest integer, operands and seed are configurable; with the defaults every `(i, op, j)` pair occurs exactly once, so the random splits below test compositional generalization.

| Module | Purpose |
| --- | --- |
| `task_2/config.py` | `Config` dataclass (+ `apply_quick()` prototyping mode): `highest_integer`, `operands`, `embedding` (onehot/binary/both), `hidden_size`, `depths`, `splits`, epochs/batch/lr, figure sizes |
| `task_2/data.py` | MNIST via Hugging Face `ylecun/mnist` (cached `.npz`), glyph rendering of queries/answers (cv2 + scipy rotate), one-hot and binary encoders (binary tokens carry an MSB type flag: 0 = integer, 1 = operator code, so operator codes never collide with operand bitstrings), category annotations (carries, borrows, cross-zero, result buckets), seeded splits and loaders |
| `task_2/models.py` | `Text2TextRNN`, `Image2TextRNN` (linear/cnn feature extractor), `Text2ImageRNN`; LSTM encoder + decoding LSTM with per-step heads. Binary answers use mixed heads `(2, 256)` (sign class + magnitude byte); a `encode()` hook returns per-layer encoder states for experiment c |
| `task_2/training.py` | Shared train/eval loops for all text-headed models plus the BCE pixel loss for text2img; per-epoch eval and checkpointing |
| `task_2/plotting.py` | Loss/accuracy curves, failure-category bars, failure examples, text2img samples, PCA latent scatters |
| `task_2/experiments.py` | Runs the full matrix (3 splits x 4 depths x 4 modalities = 48 runs) and writes `metrics.csv`/`failure_*.csv` plus the experiment figures below |
| `task_2/run_experiments.py` | CLI entry point |
| `task_2/tests/test_task2_smoke.py` | Fast smoke tests (shapes, encodings, 1-epoch trainings, end-to-end run on synthetic MNIST) |

### Experiments (run in this order)

1. **a — Splits & failure modes** — trains every modality on the 50/50, 25/75 and 90/10 splits, then reports per-category sequence accuracy (failure bars by split at depth 1 and by depth at the 90/10 split, values annotated so 0-accuracy bars stay visible) and decoded failure examples as markdown tables.
2. **b — Text2Image** — one combined figure with 3 examples: the target answer image in the left column and one generated column per depth.
3. **c — Depth & latent space** — one figure with three per-model PCA panels of encoder top-layer hidden states (each panel fitted on that model's own points — 100 fixed test queries x 4 depths — so axes and explained variance are per model; colour families green/blue/red per modality, dark→light with increasing depth), plus depth comparisons for experiments a/b.

Outputs (per run directory): `metrics.csv` (one row per trained model: split, depth, modality, char/seq accuracy, losses), `failure_categories.csv`, `failure_examples.csv`, `exp_a_failure_examples_*.md`, `config.json`, and the `exp_*` figures. The markdown tables are meant for direct inclusion in a report; the CSVs remain the machine-readable source.

## Task 2 usage

```bash
# quick prototype run (hi=1, 2 epochs, hidden 128)
python -m task_2.run_experiments --quick

# full matrix (48 runs x 10 epochs) - intended for a GPU machine
python -m task_2.run_experiments

# subsets
python -m task_2.run_experiments --splits 0.9 --depths 1,2 --embedding onehot
python -m task_2.run_experiments --experiments c --skip-training --run-dir task_2/runs/<run>
```

Useful flags: `--experiments a,b,c`, `--splits`, `--depths`, `--embedding`, `--feature-extr`, `--highest-integer`, `--epochs`, `--batch-size`, `--hidden-size`, `--seed`, `--skip-training`, `--run-dir`. Every invocation creates `task_2/runs/<timestamp>_<config-hash>/` with `config.json`, `checkpoints/` and `results/`; re-runs reuse existing checkpoints, so interrupted matrices resume where they stopped. The MNIST cache and dataset `.npz` live in `task_2/data/`.

Additional report figures can be built post hoc from a run's CSVs alone (no checkpoints needed, works on copied remote results):

```bash
python -m task_2.make_figures task_2/runs/<run>
```

This writes `results/exp_a_failure_heatmap_{depths,splits}.{png,pdf}` (Okabe–Ito heatmaps of per-category seq accuracy with an example row) and `results/exp_d_depth_curves.{png,pdf}` (test seq accuracy vs depth per model + t2i test MSE, one curve per split).


NOTE: task 2 experiment results are in /20261209_174007_005ad0
NOTE: task 1 experiment results are in /20261209_154648_e5d89c