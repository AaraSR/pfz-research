# Weekly Potential Fishing Zone Prediction, North Indian Ocean

Code for the weekly Potential Fishing Zone (PFZ) prediction work behind the paper *Spatiotemporal U-Net with Focal Tversky Loss
for Weekly Potential Fishing Zone Prediction in the North Indian Ocean* (IEEE AIDML 2026).

> **This repository is a reproducibility-oriented reimplementation of the research workflow, not an exact replication.**
> The original research was done in Colab notebooks. The final model (ST-UNet V4) was ported from the last notebook, but the code
> was reorganised, training is unseeded by default, and the paper's results have not been re-run from this repository.

**Paper:** [`Spatiotemporal U-Net with Focal Tversky Loss for Weekly Potential Fishing Zone Prediction in the North Indian Ocean`](https://ieeexplore.ieee.org/document/11749266)  
**Checkpoints:** [`AaraSR/pfz-research`](https://huggingface.co/AaraSR/pfz-research)  
**Processed data:** [`datasets/AaraSR/pfz-research-data`](https://huggingface.co/datasets/AaraSR/pfz-research-data)  
**Code license:** [Apache-2.0](LICENSE) (third-party data has its own terms, see [License](#15-license))

## Contents

1. [Project overview](#1-project-overview)
2. [Research and key methodology](#2-research-and-key-methodology)
3. [Repository structure](#3-repository-structure)
4. [How the code works](#4-how-the-code-works)
5. [Requirements and installation](#5-requirements-and-installation)
6. [Dataset access](#6-dataset-access)
7. [Checkpoint access](#7-checkpoint-access)
8. [Configuration](#8-configuration)
9. [Running the project](#9-running-the-project)
10. [Docker](#10-docker)
11. [Google Colab](#11-google-colab)
12. [Outputs and results](#12-outputs-and-results)
13. [Reproducibility and limitations](#13-reproducibility-and-limitations)
14. [Citation](#14-citation)
15. [License](#15-license)
16. [Contributing](#16-contributing)

## 1. Project overview

Fishing zones are sparse in space: about 3.4 % of the pixels of a weekly map are labelled as a zone. The task here is to predict,
for each pixel of a 167 × 189 grid (0.25°, 55.3-102.7 °E, 16.1 °S-25.7 °N), whether next week will be a fishing zone, using the
previous seven weeks of ocean fields and fishing effort. Labels come from Global Fishing Watch effort (above the 75th percentile of
the non-zero training weeks). Weekly persistence ("same as last week") is a strong baseline, so the model is compared against it.

The final model is a Spatiotemporal U-Net (ST-UNet V4). It is the only model implemented in this repository; the earlier
experiments are documented but not ported (section 3).

## 2. Research and key methodology

ST-UNet V4 (`src/pfz/models/st_unet.py`):

* **Input:** `(batch, 7 weeks, 167, 189, 7 channels)`. Channel 0 is a 4-week trailing mean of fishing effort; channels 1-6 are sea
  temperature, chlorophyll, the two geostrophic current components, mixed-layer depth and salinity.
* **Regularisation:** `HistoryChannelDropout` (p = 0.45) randomly zeroes the fishing-history channel during training so the model
  does not simply copy past effort.
* **Architecture:** a 1×1×1 `Conv3D` pixel embedder, two time-distributed `Conv2D` encoder levels (16, 32 filters) with temporal
  skip connections, a `ConvLSTM2D(64)` bottleneck, and a two-level decoder with a sigmoid output. 271,201 parameters.
* **Loss and training:** 0.5 · focal BCE + 0.5 · focal Tversky (α = 0.7, β = 0.3); Adam (5e-4), batch size 2, up to 120 epochs,
  early stopping on validation weighted F1, learning rate halved on validation-loss plateaus.
* **Evaluation** (`src/pfz/metrics.py`): weighted F1 and false-positive rate against persistence over a threshold sweep, HSS, ETS,
  RMSE skill score, morphological opening of predicted maps, and correlation of weekly pixel counts with ground truth.

For the problem statement, results and discussion, read the paper.

## 3. Repository structure

```text
pfz-research/
├── config.yaml                 # the single configuration file
├── .env.example                # credential names; copy to .env (git-ignored)
├── pyproject.toml              # package metadata (pip install -e .)
├── requirements.txt            # full environment (includes TensorFlow)
├── requirements-core.txt       # everything except TensorFlow
├── requirements-colab.txt      # extras for Google Colab
├── requirements-dev.txt        # test tools
├── Dockerfile
├── src/pfz/
│   ├── cli.py                  # python -m pfz <command>
│   ├── config.py, utils.py     # config loading and overrides, run folders, seeds
│   ├── data/
│   │   ├── download.py         # Copernicus Marine + Global Fishing Watch download
│   │   ├── preprocess.py       # raw files -> merged_weekly.nc
│   │   ├── zones.py            # six-zone assignment (used by the earlier models)
│   │   └── synthetic.py        # synthetic data for tests
│   ├── models/st_unet.py       # data, network, loss, training, evaluation, inference
│   ├── metrics.py, plots.py    # evaluation metrics and PFZ maps
│   ├── hub.py                  # Hugging Face upload/download, checkpoint manifest
│   ├── registry.py             # model list and expected checkpoint file names
│   └── smoke.py                # synthetic end-to-end smoke test
├── scripts/                    # thin wrappers around the same functions as the CLI
├── tests/                      # pytest tests (synthetic data only)
├── checkpoints/                # manifest.json; downloaded .keras files go here (git-ignored)
├── docs/
│   ├── legacy_models.md        # notes on the earlier, unported models
│   └── figures/                # two saved figures from the original notebook
├── inconsistency.md            # paper vs implementation
├── CITATION.cff
└── config.py, download_data.py, preprocess.py, pipeline.py, zone_assignment.py,
    extract_monthly_climatology.py, prepare_sequences*.py     # original scripts, unchanged
```

`data/` and `outputs/` are created when you run the pipeline and are git-ignored.

**Original scripts vs. the refactor.** The root-level scripts are the research code as it was, kept byte-for-byte for reference.
The new package does not import them, and they will not run as they are (the old `config.py` imports a private credentials module that
is not in the repository). Use `python -m pfz` instead.

**Earlier models.** ST-UNet is the last of ten model families (daily and weekly LSTMs, regional LSTMs, a per-pixel BiLSTM,
ConvLSTM variants and a hybrid). They are described in [`docs/legacy_models.md`](docs/legacy_models.md) and appear in
`python -m pfz list-models` as `NOT PORTED`. They used a shorter, different dataset, so their numbers are not directly comparable
with the ST-UNet's.

**Transparency.** [`inconsistency.md`](inconsistency.md) lists where the paper and the code or saved notebook outputs disagree
(for example, the paper describes five years of data, but the merged dataset covers about three) and which side this repository follows.

## 4. How the code works

```text
download  ->  preprocess  ->  (prepare)  ->  train  ->  evaluate
                                   \                       ^
                       fetch-checkpoints -> predict --evaluate
```

1. `download` fetches Copernicus Marine (biogeochemistry, physics) and Global Fishing Watch daily fishing effort into `data/raw/`.
2. `preprocess` regrids everything to 0.25°, normalises, aggregates to weeks, and writes `data/processed/merged_weekly.nc`
   (plus `scalers.pkl`). It skips work if the outputs already exist (`--force` rebuilds).
3. `prepare` optionally caches the ST-UNet sequences under `data/processed/st_unet/`. Training and prediction build sequences
   from `merged_weekly.nc` themselves, so this step is not required.
4. `train` trains from scratch, saves checkpoints and writes test-split predictions; `evaluate` computes metrics and figures from a run.
5. `predict` runs a `.keras` checkpoint on a split (`train`, `val`, `test`); `--evaluate` adds metrics and maps.

## 5. Requirements and installation

* Python 3.10 or newer (the Docker image uses 3.11; the development checks here ran on 3.13).
* TensorFlow 2.16 or newer with Keras 3. A GPU is recommended for training on real data; CPU is enough for the smoke test.

```bash
git clone https://github.com/AaraSR/pfz-research.git
cd pfz-research
python -m venv .venv
source .venv/bin/activate          # Windows Git Bash: source .venv/Scripts/activate
pip install -r requirements.txt
pip install -e . --no-deps         # provides `python -m pfz` and the `pfz` command
python -m pfz --help
python -m pfz smoke-test           # synthetic data, no credentials needed
```

The files in `scripts/` also run without the editable install. Run all commands from the repository root. For the unit tests:
`pip install -r requirements-dev.txt && python -m pytest tests -q`.

## 6. Dataset access

No data is stored in git. There are two routes.

**A. Download the processed data (quickest).** The processed ST-UNet input is intended to live in the Hugging Face dataset repository
[`AaraSR/pfz-research-data`](https://huggingface.co/datasets/AaraSR/pfz-research-data). Check its file list and dataset card first;
the pipeline expects `merged_weekly.nc` (and `scalers.pkl`) under `data/processed/`.

```bash
hf download AaraSR/pfz-research-data --repo-type dataset --local-dir data
ls data/processed
```

(`hf` comes with `huggingface_hub` ≥ 1.0; older versions call it `huggingface-cli`. A private repository needs a token.)

**B. Rebuild it from the source data.** Create a free [Copernicus Marine](https://data.marine.copernicus.eu) account and a free
[Global Fishing Watch API token](https://globalfishingwatch.org/our-apis/tokens), then:

```bash
cp .env.example .env               # fill in COPERNICUSMARINE_SERVICE_USERNAME, COPERNICUSMARINE_SERVICE_PASSWORD, GFW_API_KEY
python -m pfz download             # large; --source cmems|gfw for one provider
python -m pfz preprocess
```

Dataset ids, variables, region and period are in `config.yaml`. The requested period is 2019-2024, but the chlorophyll product used
here starts on 2021-11-01, so the merged dataset covers 2021-11-01 → 2024-12-31 (166 weeks).

**Where files go**

| What | Location |
| --- | --- |
| Raw downloads | `data/raw/` |
| Processed weekly data and scalers | `data/processed/merged_weekly.nc`, `data/processed/scalers.pkl` |
| ST-UNet sequence cache (optional, `prepare`) | `data/processed/st_unet/` (`sequences.npz`, `gt_tr_weeks.npy`, `split.npy`) |
| Legacy `.npy` sequences | written only by the original `prepare_sequences*.py` scripts for the earlier models; not used by this pipeline |
| Training runs | `outputs/st_unet/<run_name>/` |
| Checkpoints | `checkpoints/` |

Move any of these with `PFZ_DATA_DIR`, `PFZ_OUTPUT_DIR` and `PFZ_CHECKPOINT_DIR` (section 8).
Dataset terms are covered under [License](#15-license).

## 7. Checkpoint access

Pretrained `.keras` files are hosted at [`AaraSR/pfz-research`](https://huggingface.co/AaraSR/pfz-research). File names are listed in
`checkpoints/manifest.json`; for the ST-UNet they are `st_unet/st_unet.keras` and `st_unet/st_unet_evaluated.keras`.

```bash
python -m pfz fetch-checkpoints --repo-id AaraSR/pfz-research --model st_unet
python -m pfz predict --model st_unet --evaluate
```

Set `huggingface.repo_id: AaraSR/pfz-research` in `config.yaml` to drop `--repo-id`. A public repo needs no token; for a private repo
or for uploads, put a token with the right permissions in `HF_TOKEN` in `.env`. Never commit it.

To publish your own weights (write token required):

```bash
python -m pfz upload-checkpoints --repo-id <your-name>/<your-repo> --model st_unet --dry-run   # check first
python -m pfz upload-checkpoints --repo-id <your-name>/<your-repo> --model st_unet
python -m pfz manifest --model st_unet          # record size and SHA-256 in checkpoints/manifest.json
```

The manifest also lists names for the earlier models (`implemented_in_repo: false`); they cannot be used with this code.
`predict` stops with an explicit error if a checkpoint's input shape does not match the data grid.

## 8. Configuration

Everything is in [`config.yaml`](config.yaml): paths, region, dataset ids, preprocessing, model, training and evaluation settings,
and the `huggingface:` block. Override single values without editing the file:

```bash
python -m pfz train --model st_unet --set models.st_unet.training.epochs=5 --set seed=42
python -m pfz --help                    # list commands; add --help to any command for its options
```

| Setting | Purpose |
| --- | --- |
| `--config PATH` / `PFZ_CONFIG` | use another config file (default `./config.yaml`) |
| `--set KEY=VALUE` | override a value for one command (repeatable) |
| `PFZ_DATA_DIR`, `PFZ_OUTPUT_DIR`, `PFZ_CHECKPOINT_DIR` | override `paths.data_dir`, `paths.outputs_dir`, `paths.checkpoints_dir` |
| `seed` | `null` by default (unseeded, as in the original); set a number for repeatable runs |

Credentials are read from the environment or from `.env` in the repository root (see `.env.example`):
`COPERNICUSMARINE_SERVICE_USERNAME`, `COPERNICUSMARINE_SERVICE_PASSWORD`, `GFW_API_KEY`, `HF_TOKEN`. Only the commands that
need them (download, private or upload Hub access) require them.

## 9. Running the project

```bash
python -m pfz list-models
python -m pfz download [--source all|cmems|gfw] [--force]
python -m pfz preprocess [--force]
python -m pfz prepare  --model st_unet                      # optional cache
python -m pfz train    --model st_unet [--run-name NAME]
python -m pfz evaluate --model st_unet [--run-dir DIR]      # latest run if --run-dir is omitted
python -m pfz predict  --model st_unet [--checkpoint FILE] [--split train|val|test] [--run-dir DIR] [--evaluate]
```

`predict` without `--checkpoint` uses the registry file under `checkpoints/`. Each command also exists as a script, for example
`python scripts/train_st_unet.py`. Training with the default settings is slow on CPU; use a GPU.

To check an installation end to end on synthetic data (results are meaningless):

```bash
python -m pfz smoke-test
```

## 10. Docker

Docker is an optional, isolated environment for a local machine or server (it is not available on free Colab). The image contains
code and dependencies only: no data, checkpoints or credentials. Mount your folders and pass `.env` at run time.

```bash
docker build -t pfz .                                           # CPU image
docker run --rm pfz smoke-test

docker run --rm --env-file .env \
  -v "$PWD/data:/workspace/data" -v "$PWD/outputs:/workspace/outputs" -v "$PWD/checkpoints:/workspace/checkpoints" \
  pfz predict --model st_unet --evaluate

# NVIDIA GPU (requires the NVIDIA Container Toolkit on the host)
docker build --build-arg TF_EXTRA="tensorflow[and-cuda]" -t pfz-gpu .
docker run --rm --gpus all --env-file .env -v "$PWD/data:/workspace/data" -v "$PWD/outputs:/workspace/outputs" pfz-gpu train --model st_unet
```

The entry point is `python -m pfz`, so arguments are the same as above. Values in the `--env-file` must not be quoted. On Windows
Git Bash, prefix commands with `MSYS_NO_PATHCONV=1` and use `$(pwd -W)` instead of `$PWD` in the mounts.
Checkpoints and data must already be in the mounted folders (see sections 6 and 7), or run the `fetch` commands in the container.

## 11. Google Colab

Colab is the primary environment for GPU training.

1. **GPU:** *Runtime → Change runtime type → T4 GPU*.
2. **Secrets:** in the key icon of the sidebar add `HF_TOKEN` (and, only if you will download source data,
   `COPERNICUSMARINE_SERVICE_USERNAME`, `COPERNICUSMARINE_SERVICE_PASSWORD`, `GFW_API_KEY`) and enable notebook access.

```python
# 1. Verify the GPU
import tensorflow as tf
print(tf.config.list_physical_devices("GPU"))      # expect one GPU device

# 2. Mount Drive (persistent storage)
from google.colab import drive
drive.mount("/content/drive")

# 3. Clone and install (Colab already provides TensorFlow)
!git clone https://github.com/AaraSR/pfz-research.git /content/pfz
%cd /content/pfz
!pip install -q -r requirements-colab.txt
!pip install -q -e . --no-deps

# 4. Create .env from Colab Secrets and set persistent paths (nothing is printed)
from google.colab import userdata
lines = ["PFZ_DATA_DIR=/content/drive/MyDrive/pfz/data",
         "PFZ_OUTPUT_DIR=/content/drive/MyDrive/pfz/outputs",
         "PFZ_CHECKPOINT_DIR=/content/drive/MyDrive/pfz/checkpoints"]
for key in ["HF_TOKEN", "COPERNICUSMARINE_SERVICE_USERNAME", "COPERNICUSMARINE_SERVICE_PASSWORD", "GFW_API_KEY"]:
    try:
        lines.append(f"{key}={userdata.get(key)}")
    except Exception:
        pass                                          # secret not defined: skip it
open(".env", "w").write("\n".join(lines) + "\n")
```

```bash
# 5. Data and checkpoints (public repos need no token)
!hf download AaraSR/pfz-research-data --repo-type dataset --local-dir /content/drive/MyDrive/pfz/data
!python -m pfz fetch-checkpoints --repo-id AaraSR/pfz-research --model st_unet

# 6. Run
!python -m pfz train    --model st_unet --run-name colab_run1
!python -m pfz evaluate --model st_unet --run-dir /content/drive/MyDrive/pfz/outputs/st_unet/colab_run1
!python -m pfz predict  --model st_unet --evaluate
```

`/content` is wiped when the session ends; anything under `/content/drive/MyDrive/pfz/` survives. `.env` lives in the cloned
folder, so recreate it (step 4) in a new session. Do not print, commit or share the notebook output containing secrets. If you
clone a private fork, keep its access token in a Colab Secret as well.

## 12. Outputs and results

```text
outputs/st_unet/<run_name>/
├── checkpoints/        st_unet.keras (best validation loss), st_unet_evaluated.keras (weights used for the metrics)
├── history.json, config_snapshot.yaml, run_info.json
├── predictions/        st_preds_test.npz (probabilities, ground truth, persistence maps, lat/lon)
├── metrics/            metrics_summary.json, comparison.csv, threshold_sweep.csv,
│                       temporal_diagnostic_by_threshold.csv, training_summary.json
└── figures/            training_curves.png, temporal_diagnostic_st.png, pfz_st_unet_t<thr>.png
```

**Saved results of the authors' own notebook run** (`14_st_unet`, 166 weeks; 111 / 23 / 25 train / validation / test sequences).
These were copied from the notebook output, not regenerated by this repository, and the run was unseeded, so a re-run will differ.

| Test set (25 samples) | Weighted F1 | FPR | HSS | ETS | r (weekly pixel counts) |
| --- | --- | --- | --- | --- | --- |
| Persistence | 0.6212 | 0.0202 | 0.4372 | 0.2798 | 0.7837 |
| ST-UNet, threshold 0.10 | 0.6425 | 0.0444 | 0.3356 | 0.2016 | 0.7883 |

The threshold (0.10) was chosen on the test set; at every other threshold of the sweep (0.15-0.60) the weighted F1 is below
persistence. See the paper and `inconsistency.md` for the full evaluation and caveats.

![PFZ map from the notebook](docs/figures/nb14_saved_pfz_map.png)
![Temporal diagnostic from the notebook](docs/figures/nb14_saved_temporal_diagnostic.png)

## 13. Reproducibility and limitations

What has been checked: imports, config handling, the model's output shape and parameter count, metrics against hand-computed values,
preprocessing on synthetic raw files, mocked download and Hugging Face calls, and end-to-end runs on **synthetic** data through the
CLI, the scripts and `python -m pfz smoke-test` (36 unit tests pass on Linux CPU, Python 3.13, TensorFlow 2.21 / Keras 3.15).

What has not been verified in this repository's development environment: real data downloads, training and evaluation on real data,
GPU runs, the Docker image build, real Hugging Face transfers, and loading the authors' own notebook-trained checkpoints.

Limitations to keep in mind:

* The paper's numbers have not been reproduced from this code; unseeded training gives different results on each run.
* The decision threshold is picked on the test predictions (as in the research code), so headline numbers are optimistic.
* Only one threshold (0.10) beats persistence on weighted F1, and the false-positive rate is higher than persistence.
* The paper and the code disagree on several points, most importantly the dataset length ([`inconsistency.md`](inconsistency.md)).
* Only the ST-UNet is implemented; the earlier models' published comparison numbers came from different data.
* Differences from a literal copy of the notebook (per-split sequence building, one extra saved checkpoint, `pw: auto` for the focal-BCE
  weight = the value the notebook executed) are intended as engineering changes only.

## 14. Citation

Please cite the paper (see also [`CITATION.cff`](CITATION.cff)). Paper link: [`Spatiotemporal U-Net with Focal Tversky Loss for Weekly Potential Fishing Zone Prediction in the North Indian Ocean`](https://ieeexplore.ieee.org/abstract/document/11749266)

```bibtex
@INPROCEEDINGS{11749266,
  author={A., Raut and C., Rele and S., Kulkarni and S., Makdey},
  booktitle={2026 IEEE International Conference on Applied Intelligence Devices, Machine Learning, and Data Science (AIDML)}, 
  title={Spatiotemporal U-Net with Focal Tversky Loss for Weekly Potential Fishing Zone Prediction in the North Indian Ocean}, 
  year={2026},
  volume={},
  number={},
  pages={1-7},
  keywords={Modeling;Fish;Oceans;Pixel;Printing;Timing;Machine learning;Equations;Testing;Training;Potential Fishing Zones;ConvLSTM;U-Net;spatiotemporal prediction;Indian Ocean;Focal Tversky loss;GFW;Copernicus Marine},
  doi={10.1109/AIDML70736.2026.11749266}}
```

Please also credit the data providers as their terms require (section 15).

## 15. License

The code in this repository is licensed under the **Apache License 2.0**.

This does **not** grant any rights to third-party data. The inputs come from:

* **Copernicus Marine Service**: free to use with required credit (for example "E.U. Copernicus Marine Service Information" plus the
  product DOIs); check the current licence and the DOIs of the products listed in `config.yaml`.
* **Global Fishing Watch**: non-commercial use under CC BY-NC 4.0 with attribution; data derived from it (including the fishing-effort
  variable and the PFZ labels in the processed files) carries the same restriction. Check whether re-hosting raw data is permitted.

Before redistributing or reusing any data or derived files, read the current terms of each provider and the dataset card on
Hugging Face. This section is not legal advice.

## 16. Contributing

Bug reports, questions and pull requests are welcome.

* **Issues:** open a GitHub issue with the command you ran, the full error message, your OS and Python/TensorFlow versions, and
  whether you used the venv, Docker or Colab. Never include tokens, `.env` contents or private data.
* **Pull requests:** fork, create a branch, keep the change focused, run `python -m pytest tests -q` and `python -m pfz smoke-test`,
  and describe what changed and how you checked it. Do not commit data, checkpoints, outputs or credentials.
* The original root-level scripts are kept as a record of the research and should not be modified.

---

Created by
[Aaradhya Raut](https://github.com/AaraSR)
