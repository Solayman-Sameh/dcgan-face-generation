# DCGAN Face Studio

Generates 64x64 human faces from random seeds and morphs between any two portraits in a local Gradio app.

## What it does

Give the app an integer seed and it turns a 100-dimensional random vector into a portrait (exported at 256x256 from the 64x64 generator), or lets you preview two separate seeds and blend between them across 21 spherical linear interpolation frames. The repository holds the trained weights, inference CLI, self-contained Kaggle training notebook, and local test suite in one place. Some synthetic faces still come out looking like a smudged passport photo from 1998, so treat the random seed generator like a slot machine with better odds.

## Demo

Generate and save single portraits by seed on the **Create Portraits** tab:

![Create Portraits UI showing single-seed portrait generation](media/create-portraits.png)

Preview and randomize the starting and ending faces independently on the **Face Blending** tab:

![Face Blending source cards with independent seed and preview controls](media/face-blending-sources.png)

Scrub frame-by-frame, play the loop, or export an animated GIF from the morphing deck below the source cards:

![Continuous morphing animation player and scrubber](media/face-blending-morph.png)

## Installation

Requirements:

- Python 3.11+
- `torch>=2.0.0`, `numpy>=1.24.0`, `pillow>=9.5.0`, `gradio>=5.0.0` (listed in `requirements.txt`)
- Optional for running the local test suite and plotting helpers: `pytest`, `matplotlib`, `torchvision`
- Optional for retraining on Kaggle: 2x Tesla T4 GPUs and Internet access for `torchmetrics==1.8.2`, `torch-fidelity==0.3.0`, and Inception-v3 weights

```bash
git clone <repo-url>
cd Project01-dcgan-face-generation
pip install -r requirements.txt
```

You do not need the CelebA dataset to run the web UI or inference CLI.

## Quick start

```bash
python app.py
```

Open `http://127.0.0.1:7860` and you should see **DCGAN Face Studio** with a generated face on **Create Portraits** and a 21-frame morph player on **Face Blending** (set `GRADIO_SERVER_PORT` if `7860` is busy).

## Project structure

```text
.
├── .gitignore                                    # Excludes archive/, checkpoints/, caches, and *.zip files
├── LICENSE                                       # MIT license for source code plus CelebA dataset notice
├── README.md                                     # You are reading it
├── app.py                                        # Gradio web UI for single-seed generation and SLERP morphing
├── requirements.txt                              # Minimal runtime dependencies for UI and CLI inference
├── configs/
│   ├── dcgan64.json                              # Training seed, batch size, latent dim, and Adam rates
│   └── experiment.json                           # CelebA SHA-256 hashes, epoch count, and evaluation schedule
├── media/
│   ├── create-portraits.png                      # Screenshot of the Create Portraits tab
│   ├── face-blending-sources.png                 # Screenshot of the independent source face cards
│   └── face-blending-morph.png                   # Screenshot of the 21-frame morph player and scrubber
├── models/
│   ├── generator_best_fid.pt                     # Trained 64x64 generator weights (epoch 8, best FID)
│   └── manifest.json                             # Byte count and SHA-256 digest for the shipped weights
├── notebooks/
│   └── Sprint04_DCGAN_Kaggle_Standalone.ipynb    # Self-contained 20-section Kaggle training notebook
├── results/
│   ├── best_checkpoint.json                      # Metadata and checksums for the selected epoch-8 checkpoint
│   ├── fid_kid.json                              # FID and KID metrics measured across evaluated epochs
│   ├── metrics.csv                               # Per-step training losses and discriminator sigmoid scores
│   └── visuals/
│       ├── discriminator_scores.png              # Generator vs discriminator sigmoid confidence plot
│       ├── fid_vs_epoch.png                      # Validation FID progression across evaluated epochs
│       ├── kid_vs_epoch.png                      # Validation KID progression across evaluated epochs
│       ├── matched_galleries.png                 # Fixed-seed 8x8 sample progression across epochs 4 to 9
│       └── training_losses.png                   # Per-step Generator and Discriminator BCE losses
└── scripts/
    ├── __init__.py                               # Helpers I refused to let clutter the root folder
    ├── artifacts.py                              # Packs run outputs into verified ZIP archives and restores them
    ├── checkpointing.py                          # Atomic checkpoint saving, validation, companion sync, and repair
    ├── data.py                                   # CelebA partition audit, canonical manifest hashing, and dataset loader
    ├── evaluate.py                               # Scores checkpoints with FID/KID, draws plots, and picks best epoch
    ├── files.py                                  # Atomic temp-file writes, fsync, SHA-256 hashing, and locks
    ├── generate.py                               # Checkpoint loader, seeded noise sampling, grid builder, and CLI
    ├── kaggle_run.py                             # Guarded 2-GPU Kaggle stage runner (preflight, smoke, train, repair)
    ├── models.py                                 # 64x64 Generator, Discriminator, and N(0, 0.02) initialization
    ├── provenance.py                             # Records Python, CUDA, package versions, and script hashes
    ├── quantitative.py                           # Inception-v3 2048-d FID/KID scorer and fixed-seed galleries
    ├── train.py                                  # Distributed PyTorch DDP training CLI with gradient checks
    ├── verify_release.py                         # Verifies shipped weights, notebook state, links, and local archive
    └── tests/
        ├── test_checkpoints.py                   # Tests save/resume continuity, companion recovery, and corruption guards
        ├── test_data_models.py                   # Tests CelebA audit, subset hashing, model shapes, and frozen D step
        ├── test_distributed.py                   # Tests 2-rank CPU Gloo DDP parity and CUDA preflight checks
        ├── test_evaluation.py                    # Tests metric cache reset, NaN rejection, ranking, and plots
        └── test_standalone_notebooks.py          # Tests extracted notebook code, recovery, ZIP export, and fresh clone
```

## Configuration

| Variable / Setting | What it does | Default |
| --- | --- | --- |
| `GRADIO_SERVER_PORT` | Local port bound by `app.py` | `7860` |
| `configs/dcgan64.json` | Training seed, batch size, latent dim, Adam learning rates | `seed=42`, `global_batch=128`, `lr_g=0.0002`, `lr_d=0.0001` |
| `configs/experiment.json` | Dataset SHA-256 contract, target epochs, evaluation schedule | `9` epochs, `30720` train images, epochs `[4, 6, 7, 8, 9]` |
| `Seed (Face ID)` | Selects the deterministic Gaussian vector for a portrait | `42081` |

## Dataset

Training and evaluation use CelebA (`jessicali9530/celeba-dataset`, 202,599 images partitioned in `list_eval_partition.csv` into 162,770 train, 19,867 validation, and 19,962 test images). Images (`178x218` JPEG) are EXIF-transposed, converted to RGB, center-cropped to a square, bilinearly resized to `64x64`, and scaled to `[-1, 1]`.

- Training subset: `30,720` images sampled deterministically from the official train partition with seed `42` (canonical subset SHA-256 `54a3e5bc...`).
- Validation reference: `5,000` images sampled from the official validation partition with seed `20261119` (reference SHA-256 `b0677c9b...`) for FID and KID scoring.

## Approach

Both networks use standard DCGAN convolution blocks (`width=64`, `latent_dim=100`) initialized from `N(0, 0.02)` (`BatchNorm2d` weight `N(1.0, 0.02)`, zero bias) and trained with `BCEWithLogitsLoss` under mixed precision (`GradScaler(init_scale=1024)` across 2x Tesla T4 DDP ranks).

To keep the discriminator from saturating early, Adam uses asymmetric learning rates (`lr_g=0.0002`, `lr_d=0.0001`, `betas=(0.5, 0.999)`). During the generator update step, `frozen_discriminator` switches `D` to `.eval()` and disables parameter gradients so fake images never shift discriminator BatchNorm running statistics. Gradient norms are verified with `clip_grad_norm_(..., float("inf"), error_if_nonfinite=True)` alongside a zero-norm check before stepping Adam.

## Results

Trained for 9 epochs (2,160 global steps) and evaluated at 5 scheduled epochs on 5,000 CelebA validation images vs 5,000 fixed-seed generated faces (`torchmetrics==1.8.2`, `torch-fidelity==0.3.0`, Inception-v3 `2048`-dim features, 50 KID subsets of size 1,000):

| Epoch | Global Step | FID (lower is better) | KID Mean | KID Std | Status |
| --- | --- | --- | --- | --- | --- |
| 4 | 960 | 309.19 | 0.3650 | 0.0037 | Evaluated |
| 6 | 1,440 | 218.83 | 0.2441 | 0.0031 | Evaluated |
| 7 | 1,680 | 187.88 | 0.2014 | 0.0025 | Evaluated |
| **8** | **1,920** | **159.51** | **0.1724** | **0.0018** | **Selected (`generator_best_fid.pt`)** |
| 9 | 2,160 | 164.40 | 0.1841 | 0.0028 | Evaluated |

Recorded evidence lives in [best_checkpoint.json](results/best_checkpoint.json), [fid_kid.json](results/fid_kid.json), and [metrics.csv](results/metrics.csv).

![Validation FID curve dropping to 159.51 at epoch 8](results/visuals/fid_vs_epoch.png)

![Fixed-seed sample grids across epochs 4, 6, 7, 8, and 9](results/visuals/matched_galleries.png)

## Reproducing the results

The standalone Kaggle notebook [Sprint04_DCGAN_Kaggle_Standalone.ipynb](notebooks/Sprint04_DCGAN_Kaggle_Standalone.ipynb) embeds dataset discovery, training, checkpoint recovery, FID/KID scoring, plotting, and ZIP export in one file with only `jessicali9530/celeba-dataset` required as an attached input dataset.

To run training on Kaggle: upload the notebook, attach `jessicali9530/celeba-dataset`, select **GPU T4 x2**, turn on **Internet** (to install `torchmetrics==1.8.2` / `torch-fidelity==0.3.0` and fetch Inception-v3 weights), and run all cells. New runs select their best generator dynamically using `(fid, kid_mean, epoch)` ranking. Note that this refactored standalone notebook has not yet been executed end-to-end on Kaggle; 2-GPU NCCL DDP training and live Inception scoring require a Kaggle 2x T4 session.

Run local verification (notebook structure, AST, self-containment, synthetic CelebA discovery/hashing, CPU training/recovery/export tests, UI helpers, and release checks) with:

```bash
pytest scripts/tests/ -v
python scripts/verify_release.py
```

Pass `--strict-local` to `scripts/verify_release.py` to also validate optional gitignored files under `archive/`.

## Running inference

Generate 16 PNGs and an 8x2 contact grid from the CLI:

```bash
python -m scripts.generate --weights models/generator_best_fid.pt --out generated_faces/ --seed 42 --count 16
```

## What I learned

Halving the discriminator learning rate relative to the generator stopped the critic from saturating at `D(real) ~ 1.0` and gave the generator usable gradients past epoch 4. Putting `D` in `.eval()` via `frozen_discriminator` during the generator update mattered almost as much, because updating BatchNorm buffers on fake batches skewed the critic's running stats right before the next real batch. Persisting DataLoader RNG streams, optimizer moments, and model buffers cleanly across two DDP ranks ended up requiring more engineering discipline than the convolution layers themselves.

## License

MIT License for the original source code, see [LICENSE](LICENSE).

Training data (CelebA) and the trained model weights derived from it are subject to the original CelebA dataset terms (non-commercial research and educational use only). Don't blame your webcam if a synthetic portrait looks slightly off-center.
