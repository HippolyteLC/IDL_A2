# IDL_A2

Introduction to Deep Learning, Assignment 2. Two independent tasks, both refactored code from the original notebooks (kept as reference, not used):

- **Task 1** ([`task_1/`](task_1/)): generative models — Convolutional Autoencoder (CAE), Variational Autoencoder (VAE) and GAN — on 64x64 images, plus latent-space experiments.
- **Task 2** ([`task_2/`](task_2/)): seq2seq RNNs on arithmetic — text-to-text (one-hot and binary encodings), image-to-text (MNIST-digit-rendered queries) and text-to-image (rendered answers).

## Installation

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

`requirements.txt` installs the default (CPU) torch wheel. For GPU machines install the CUDA build instead, e.g. `pip install torch --index-url https://download.pytorch.org/whl/cu121` (see the comment in `requirements.txt`). Device is auto-detected, so the same commands run locally (CPU) and on a GPU machine.


## Repository layout

```
.
├── README.md                        # this file
├── requirements.txt                 # pinned dependency list + torch wheel notes
├── .gitignore
├── task_1/
│   ├── A2_GenerativeModels.ipynb    # original notebook (reference only)
│   ├── __init__.py
│   ├── config.py                    # Config dataclass (+ apply_quick prototyping mode)
│   ├── data.py                      # HF/npy/synthetic loaders, 64x64 resize, caching
│   ├── models.py                    # ConvEncoder/ConvDecoder, CAE, VAE, Generator, Discriminator
│   ├── training.py                  # train loops (CAE+VAE share one), checkpoint saving
│   ├── plotting.py                  # image grids, comparison/interpolation rows, loss curves
│   ├── experiments.py               # the three experiments below
│   ├── run_experiments.py           # CLI entry point
│   ├── runs.py                      # run-dir creation/attachment, config.json, config hash
│   ├── utils.py                     # seed, device, fast-GPU setup, checkpoint I/O
│   ├── checkpoints/                 # cae/vae/gan.pt from an earlier top-level-style run
│   ├── results/                     # figures from that run (+ legacy_1/ = first notebook-era outputs)
│   └── runs/                        # one folder per invocation (see "Run directories")
└── task_2/
    ├── A2_RNNs.ipynb                # original notebook (reference only)
    ├── __init__.py
    ├── config.py                    # Config dataclass (+ apply_quick prototyping mode)
    ├── data.py                      # sample generation, MNIST glyph rendering, encoders, splits
    ├── models.py                    # Text2TextRNN, Image2TextRNN, Text2ImageRNN
    ├── training.py                  # train/eval loops, per-epoch checkpointing
    ├── plotting.py                  # curves, bars, heatmaps, samples, PCA scatters
    ├── experiments.py               # experiments a/b/c over the full model matrix
    ├── make_figures.py              # post-hoc report figures from a run's CSVs (no checkpoints)
    ├── run_experiments.py           # CLI entry point
    ├── runs.py                      # run-dir creation/attachment, config.json, config hash
    ├── utils.py                     # seed, device, fast-GPU setup, checkpoint I/O
    └── runs/                        # one folder per invocation (see "Run directories")
```

### Run directories

Every invocation creates `task_<n>/runs/<timestamp>_<config-hash>/` containing `config.json` (full resolved hyperparameters *plus* the `git_rev`, device, Python and torch versions that produced the run), `checkpoints/` and `results/`. `--run-dir <path>` re-attaches to an existing folder and reuses its checkpoints (interrupted matrices resume where they stopped); the stored `config.json` is a record, not an input — pass the same flags as the original run.

Used results folders (everything else in `runs/` is an earlier iteration kept for history; pre-`fa7d659` runs may also contain artifacts of since-removed experiments such as `exp_a_ood_probe.*` or per-depth `exp_b/exp_c` variants):

| Run folder | Task | Contents |
| --- | --- | --- |
| `task_2/runs/20261209_174007_005ad0` | 2 | **used results**: full 48-model matrix (highest_integer=99, epochs=50, hidden_size=256, both embeddings, CUDA); all 48 checkpoints + results committed. Full factorial was initially trained with the previous binary encoding (see below); however, reran all experiments specifically with the t2t binary model (deleted previous .pt files). |
| `task_1/runs/20261209_154648_e5d89c` | 1 | **used results**: full FFHQ-256 run (epochs=50, batch 64, `torch.compile`, CUDA); checkpoints + results committed. |

## Task 1 — generative models

Trains CAE, VAE and GAN on 64x64 images and runs latent-space experiments.

| Module | Purpose |
| --- | --- |
| `config.py` | All hyperparameters and data settings in one `Config` dataclass (+ `apply_quick()`). CAE/VAE/GAN share `epochs`, `batch_size` and `lr`; only the GAN has its own `gan_lr` (DCGAN convention). |
| `data.py` | Generic Hugging Face `datasets` loader (auto image-column detect, resize/center-crop to 64x64, `[0,1]`/`[-1,1]` scaling, train/val split), FFHQ `.npy` fallback, synthetic-noise fallback. Default dataset `bitmind/ffhq-256`; subset runs (`--max-samples`) fetch a single parquet shard via `hf_hub_download`. Processed uint8 images cached as `.npy` in `task_1/data/`. |
| `models.py` | `ConvEncoder`, `ConvDecoder`, `CAE`, `VAE` (+ loss), `Generator`, `Discriminator`. |
| `training.py` | Per-epoch loss histories; checkpoint saving. CAE and VAE share one `_train_autoencoder` loop. |
| `plotting.py` | Image grids, comparison rows, interpolation rows, loss curves. |
| `experiments.py` | The three experiments. |
| `run_experiments.py` | CLI entry point. |
| `runs.py` / `utils.py` | Run-directory handling / seeding, device, checkpoint I/O. |

**Experiments (in order):** 1) training stability — loss curves + per-epoch sample grids (GAN from a fixed noise batch); 2) random latent comparison vs. true reconstructions; 3) latent interpolation (endpoints + 4 midpoints).

```bash
python -m task_1.run_experiments --quick --source synthetic   # tiny prototype
python -m task_1.run_experiments --source hf --compile        # full run (GPU; ~7.6GB split)
python -m task_1.run_experiments --skip-training --run-dir task_1/runs/<run> # rerun experiment without training from specified dir
```

### Task 1 hyperparameters

| Parameter | Flag | Default | Meaning |
| --- | --- | --- | --- |
| `data_source` | `--source` | `hf` | `hf` / `npy` / `synthetic` image source. |
| `hf_dataset` | `--dataset` | `bitmind/ffhq-256` | HF dataset to stream. |
| `max_samples` | `--max-samples` | none | Subset size; fetches a single parquet shard instead of the full split. |
| `val_fraction` | – | 0.1 | Validation split of the training data. |
| `force_grayscale` | `--force-grayscale` | off | Convert images to 1 channel. |
| `cae/vae/gan_latent_dim` | – | 512 / 64 / 256 | Bottleneck width per model. |
| `num_filters` | – | 128 | Convolutional width throughout. |
| `epochs` | `--epochs` | 20 | Training epochs (shared by all three models). |
| `batch_size` | `--batch-size` | 64 | Shared batch size. |
| `lr` | – | 1e-3 | Adam learning rate for CAE/VAE. |
| `gan_lr` | – | 2e-4 | DCGAN learning rate for the GAN. |
| `sample_every` | `--sample-every` | 5 | Epochs between sample grids. |
| `compile` | `--compile` | off | Wrap models in `torch.compile` (biggest win on GPU). |
| `seed` | `--seed` | 42 | Master seed (split, init, latent draws, GAN noise). |

## Task 2 — RNN arithmetic

With defaults, every `(i, op, j)` pair with `i, j ≤ 99` occurs exactly once (20,000 queries; `--quick` uses `highest_integer=9` → 200), so the random splits test compositional generalization. Queries are 5 characters (`"12+34"`, space-padded); answers are 3 characters (sign + 2 digits, e.g. `" 42"`, `"-07"`).

| Module | Purpose |
| --- | --- |
| `config.py` | `Config` dataclass (+ `apply_quick()`): data size, encodings, model/training settings, figure sizes. |
| `data.py` | Sample generation; MNIST via HF `ylecun/mnist` (cached `.npz`); glyph rendering of queries/answers (digits as MNIST samples, operator glyphs drawn+rotated); one-hot and binary encoders (see below); category annotations (carries, borrows, cross-zero, result buckets); seeded splits and loaders. |
| `models.py` | `Text2TextRNN`, `Image2TextRNN` (linear/cnn feature extractor), `Text2ImageRNN`; LSTM encoder, top-layer final state as context, decoding LSTM with per-step heads. Binary answers use mixed heads `(2, 256)` (sign class + magnitude byte); `encode()` returns per-layer encoder states for experiment c. |
| `training.py` | Shared train/eval loops for text-headed models plus BCE pixel loss for text2img; per-epoch eval and checkpointing. |
| `plotting.py` | Loss/accuracy curves, failure-category bars, failure examples, text2img samples, PCA latent scatters. |
| `experiments.py` | Runs the full matrix (3 splits x 4 depths x 4 modalities = 48 runs) and writes `metrics.csv`/`failure_*.csv` plus the experiment figures. |
| `make_figures.py` | Post-hoc report figures from a run's CSVs alone (no checkpoints needed; works on copied remote results). |
| `run_experiments.py` | CLI entry point. |
| `runs.py` / `utils.py` | Run-directory handling / seeding, device, checkpoint I/O. |

**Encodings.** One-hot: each of the 5 query characters is a 13-dim vector over `"0123456789+- "`. Binary: each character becomes a token of `n_bits=8` bits with an MSB type flag — `0xxxxxxx` = integer operand (7-bit magnitude, identical for all operands ≤ 99), `1xxxxxxx` = operator (`+` → `10000000`, `-` → `10000001`), so operator codes never collide with operand bitstrings; unsupported operators (`*`, `/`) are rejected. Answers are always 3 tokens: sign bit + one 8-bit byte per digit (both encodings).

**Experiments (in order):**

1. **a — Splits & failure modes** — trains every modality on the 50/50, 25/75 and 90/10 splits; per-category sequence accuracy (failure bars by split at depth 1 and by depth at the 90/10 split, values annotated so 0-accuracy bars stay visible) and decoded failure examples as markdown tables.
2. **b — Text2Image** — one combined figure with one row per sampled query: target answer image left, one generated column per depth.
3. **c — Depth & latent space** — one figure with three per-model PCA panels of encoder top-layer hidden states (each panel fitted on that model's own points — 100 fixed test queries x 4 depths — so axes and explained variance are per model; colour families green/blue/red per modality, dark→light with increasing depth), plus depth comparisons for experiments a/b.

Outputs per run directory: `metrics.csv` (one row per trained model: split, depth, modality, char/seq accuracy, losses, t2i diagnostic MSE), `failure_categories.csv`, `failure_examples.csv`, `exp_a_failure_examples_*.md`, `config.json` and the `exp_*` figures. `make_figures.py` additionally writes `results/exp_a_failure_heatmap_{depths,splits}.{png,pdf}` and `results/exp_d_depth_curves.{png,pdf}` (the `.pdf`s are gitignored).

```bash
python -m task_2.run_experiments --quick                      # tiny prototype (hi=9, 2 epochs, hidden 128)
python -m task_2.run_experiments                              # full matrix (48 runs x 10 epochs; GPU recommended)
python -m task_2.run_experiments --splits 0.9 --depths 1,2 --embedding onehot
python -m task_2.run_experiments --experiments c --skip-training --run-dir task_2/runs/<run>
python -m task_2.make_figures task_2/runs/<run>               # report figures from CSVs alone
```

### Task 2 hyperparameters

| Parameter | Flag | Default | Meaning |
| --- | --- | --- | --- |
| `highest_integer` | `--highest-integer` | 99 | Largest operand; enumerates all `(a, op, b)` → 2·(hi+1)² queries. |
| `operands` | – | `(+, -)` | Operator set (`*`, `/` data exists but is not trained on). |
| `embedding` | `--embedding` | `both` | Which text→text input encodings to train (`onehot`/`binary`/`both`); img2t/t2i always use one-hot characters. |
| `n_bits` | – | 8 | Bits per binary token. |
| `hidden_size` | `--hidden-size` | 256 (128 quick) | Hidden width of every LSTM (encoder, decoder, t2i decoder). |
| `lstm_depth` | – | 1 | Unused legacy field; the swept depth comes from `depths`. |
| `feature_extr` | `--feature-extr` | `linear` | img2t per-frame feature extractor (`linear` MLP or `cnn`). |
| `epochs` | `--epochs` | 10 (2 quick) | Epochs per model. |
| `batch_size` | `--batch-size` | auto | `0` = 512 on CUDA, 128 on CPU. |
| `lr` | – | 1e-3 | Adam learning rate for all models. |
| `splits` | `--splits` | `0.5, 0.25, 0.9` | Train fractions (test gets the rest); experiment a compares them. |
| `depths` | `--depths` | `1, 2, 4, 8` | Encoder LSTM depths swept. |
| `depth_sweep_split` | – | 0.9 | Split whose checkpoints feed the depth comparisons (experiments b/c). |
| `pca_inputs` | – | 100 (12 quick) | Number of fixed seeded test queries in the experiment c probe. |
| `text2img_samples` | – | 5 | Rows in the experiment b figure. |
| `failure_examples` | – | 3 (2 quick) | Failure examples per category in the experiment a tables. |
| `seed` | `--seed` | 42 | Master seed: data, splits, glyph draws, weight init, probe/sample selection. |

## Binary encoding versions — runs are not 1-to-1 comparable

The binary operator encoding changed in commit `fa7d659` (2026-12-10). Before it, operator tokens used the low two bits (`+` → `00000000`, `-` → `00000001`), which collide with the operand bitstrings of 1–3. Since it, every token carries the MSB type flag described above; **operand tokens are unchanged** (operands ≤ 99 always had a zero MSB), so only `t2t_binary` is affected.

Consequences:

- `t2t_binary` checkpoints/metrics from before `fa7d659` might **not be interchangeable or comparable** with those from after: a model trained on one encoding misreads the operator tokens of the other, and mixing checkpoints across the boundary corrupts results. All other modalities are unaffected.
- Every run's `config.json` records `runtime.git_rev`, so any run can be attributed to a code state: `task_2/runs/20261209_174007_005ad0` (the used results) was produced at `88b5421`, i.e. the old encoding; however, the t2t binary .pt models were deleted and retrained. The used experimental results use the correct version.
- When retraining or re-evaluating an old-encoding run with current code, expect `t2t_binary` numbers to differ; check out the recorded revision to reproduce the legacy values exactly.

## Reproducing the used results

All commands from the repo root with the venv activated (`.venv/bin/python`). The stored run directories — including checkpoints — are committed, so everything below works on a fresh clone.

**Task 2 — `task_2/runs/20261209_174007_005ad0`** (hi=99, epochs=50, hidden_size=256, embedding=both, feature_extr=linear, seed=42, batch auto, CUDA, torch 2.15.0+cu132, Python 3.11.16):

```bash
# 1. Retrain the whole matrix from scratch into a fresh run dir (same hyperparameters)
.venv/bin/python -m task_2.run_experiments --highest-integer 99 --epochs 50 --hidden-size 256

# 2. Re-evaluate the stored checkpoints and regenerate the experiment figures (no retraining)
.venv/bin/python -m task_2.run_experiments --skip-training --run-dir task_2/runs/20261209_174007_005ad0

# 3. Rebuild the report figures from the stored CSVs alone (exactly as stored)
.venv/bin/python -m task_2.make_figures task_2/runs/20261209_174007_005ad0
```

Notes: option 2 re-evaluates deterministically (same seed/data/checkpoints → identical `metrics.csv` and experiment-a outputs), but `--pca-inputs`/`--text2img-samples` are not CLI flags, so experiment c uses the current default (100 queries vs the stored 25) and experiment b 5 rows (vs 6); the CSVs in `results/` are overwritten in place (recoverable via git). Option 1 reproduces one-hot/img2t/t2i results (modulo GPU nondeterminism, below) but its `t2t_binary` numbers reflect the *current* encoding — see the section above; use the recorded `git_rev` for the legacy values.

**Task 1 — `task_1/runs/20261209_154648_e5d89c`** (source=hf full split, epochs=50, batch_size=64, `--compile`, seed=42, CUDA):

```bash
.venv/bin/python -m task_1.run_experiments --source hf --compile --epochs 50    # retrain (downloads ~7.6GB, then cached)
.venv/bin/python -m task_1.run_experiments --skip-training --run-dir task_1/runs/20261209_154648_e5d89c
```

## Reproducibility

- All randomness (data generation, splits, glyph draws, weight init, probe/sample selection) is controlled by a single `--seed` (default 42) applied once at startup via `utils.set_seed`. Evaluation, figure generation and PCA are deterministic.
- Caveats: on CUDA, `cudnn.benchmark` + TF32 (enabled automatically) introduce small run-to-run numeric differences, and resumed/partial runs continue from a different RNG stream position (exact reproducibility would require the same device). 
