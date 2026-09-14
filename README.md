# Inverse-Neutron-ML

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22752569.svg)](https://doi.org/10.5281/zenodo.22752569)

Code accompanying the paper *"Solving the Inverse Neutron Scattering Problem with Neural Networks"* by Jingyi Luo, Fletcher Williams, David Dahlbom, Cristian D. Batista, Angkun Wu, and Hao Zhang.

Neural networks for predicting honeycomb-lattice exchange parameters from synthetic spin-wave spectra. The pipeline generates spectra on demand, trains a classifier for the sign of `J1` and a regressor for `J2` through `J8`, and evaluates predictions on saved and random parameter sets.

## Repository contents

| File | Purpose |
| --- | --- |
| [`train_model.py`](train_model.py) | Train `CNN2D`, `CNN1D`, or `FFNN` with Gaussian noise, Poisson measurement noise, or clean inputs. |
| [`evaluate_model.py`](evaluate_model.py) | Evaluate checkpoints, export metrics and predictions, and create comparison plots. |
| [`fast_parallel_generate_data_2d.py`](fast_parallel_generate_data_2d.py) | Shared spectrum generator and optional parallel CSV export, with clean, Gaussian or Poisson-noisy spectra. |
| [`requirements.txt`](requirements.txt) | Python dependencies. |

## Installation

Use [Mamba](https://mamba.readthedocs.io/) to create a Python 3.11-or-later environment and install the dependencies:

```bash
mamba create -n honeycomb python=3.11
mamba activate honeycomb
mamba install -c conda-forge numpy pandas pytorch matplotlib
```

## Quick start

Run a small training job with Gaussian noise:

```bash
python train_model.py \
  --model-type CNN1D --n-params 3 --linear-density 10 \
  --epochs 5 --train-workers 0 --eval-workers 0 \
  --output-dir training_outputs_demo
```

Evaluate the resulting checkpoint:

```bash
python evaluate_model.py \
  --checkpoint-path training_outputs_demo/best_model_3Js_ld10_cnn1d.pt \
  --split-path training_outputs_demo/parameter_split_3Js_ld10_cnn1d.csv \
  --n-samples 100 --n-examples 1 \
  --output-dir evaluation_outputs_demo
```

The matching history CSV is discovered alongside the checkpoint. Supply `--history-path` when using a custom filename. These short runs demonstrate the workflow; they are not trained reference models.

## Data and training

The parameter grid fixes `J1` to `-1` or `+1` and samples each remaining active parameter uniformly over `[-1.2, 1.2]`. There are `2 * linear_density ** (n_params - 1)` parameter combinations, so higher-dimensional grids grow quickly. Between 2 and 8 active parameters are supported.

Each input has shape `(channels, N, N)` over a parallelogram in the Brillouin zone. The four channels are the two branch energies and their intensities. Use `--omegas-only` to keep only the two energy channels, and pass the same flag during evaluation.

Training uses an **80% / 10% / 10%** train/validation/test split by default. `--train-ratio`, `--val-ratio`, and `--split-seed` control split creation. An existing CSV supplied with `--split-path` is loaded directly. Normalization statistics use only training inputs, including the selected noise model, with `--normalization-mode feature` (default) or `channel`.

Training resamples noise each epoch; validation and test realizations remain fixed for a given seed and worker configuration. The split seed also seeds model initialization. Different worker counts, batch sizes, devices, or library versions may change numerical results.

Useful training options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--model-type` | `CNN2D` | `CNN2D`, `CNN1D`, or `FFNN` |
| `--n-params` / `--linear-density` | `6` / `10` | Number of parameters and grid density |
| `--N` / `--S` / `--h` | `16` / `0.5` / `10` | Momentum grid, spin magnitude, and field |
| `--epochs` / `--batch-size` | `150` / `32` | Training epochs and optimizer batch size |
| `--learning-rate` | `0.0001` | Adam learning rate |
| `--train-workers` / `--eval-workers` | `8` / `4` | Spectrum-generation workers; use `0` for serial execution |
| `--generation-batch-size` | `128` | Parameter rows generated per worker batch |
| `--stats-batch-size` | `256` | Parameter rows per normalization batch |

Outputs include the parameter split, epoch history, best checkpoint by validation loss, and processing time. Checkpoints contain model and optimizer weights, normalization statistics, architecture information, and noise settings. Use `--output-dir` to keep experiments separate, or override individual paths with `--checkpoint-path`, `--history-path`, and `--split-path`.

## Noise models

### Gaussian noise

Training and evaluation default to `--noise-model gaussian`. Energy noise scales with each spectrum's bandwidth; intensity noise scales with its maximum intensity. Both relative scales default to `0.05`.

```bash
python train_model.py --n-params 3 --linear-density 10 \
  --noise-model gaussian --train-sigma-omega 0.05 --train-sigma-intensity 0.05
```

Evaluation defaults to the Gaussian scales saved in the checkpoint. Use `--sigma-omega` and `--sigma-intensity` to evaluate at different scales. For clean training or evaluation, select `--noise-model none`.

### Poisson measurement noise

The measurement pipeline broadens ideal branches on an energy grid, draws Poisson signal and background counts, subtracts the expected background, and estimates branch centers and intensities in local windows. Ideal branch centers are used as window priors. Clean evaluation bypasses this entire measurement pipeline.

```bash
python train_model.py \
  --model-type CNN1D --n-params 3 --linear-density 10 \
  --noise-model poisson --T 1000 \
  --output-dir training_outputs_poisson_demo

python evaluate_model.py \
  --checkpoint-path training_outputs_poisson_demo/best_model_3Js_ld10_cnn1d_poisson_T1000_fwhm1p5_bg1_bins126.pt \
  --noise-model poisson --T 1000 \
  --n-samples 100 --n-examples 1 \
  --output-dir evaluation_outputs_poisson_demo
```

The matching split is found alongside a conventionally named checkpoint. Pass `--split-path` if the split was saved elsewhere.

| Option | Default | Meaning |
| --- | --- | --- |
| `--T` | `1000` | Finite, positive counting time |
| `--fwhm` | `1.5` | Gaussian energy-resolution full width at half maximum |
| `--bgrate` | `1.0` | Background count rate per energy bin |
| `--window-nsigma` | `3.0` | Branch-estimation half-window in standard deviations |
| `--e-min` / `--e-max` | `0` / `50` | Energy-grid bounds |
| `--n-energy-bins` | `126` | Number of energy bins |

Poisson sampling adds an energy-bin dimension to intermediate arrays. Reduce generation/statistics batch sizes and worker counts if memory is limited. Measurement options are used only in Poisson mode.

## Evaluation outputs

Evaluation processes four datasets: saved test parameters with the selected noise (`test_split`), their ideal spectra (`test_split_no_noise`), random parameters with the selected noise (`random`), and their ideal spectra (`random_no_noise`). Random parameters use `J1 = ±1` and other parameters in `[-1, 1]`.

Each dataset directory contains prediction tables, metrics, error histograms, and true-versus-predicted scatter plots. `--n-examples` controls per-example Brillouin-zone plots; use `0` to skip those plots. Predicted spectra are generated from inferred parameters without additional measurement noise. The top-level `evaluation_summary.csv` compares all four datasets, and learning curves are generated when a history file is available.

Use `--random-params-path` to save and reuse identical random parameters across experiments. Architecture, parameter count, momentum-grid size, spin magnitude, field, and noise settings are read from the checkpoint. Supplying `--N`, `--S`, `--h`, `--noise-model`, or a Poisson measurement option overrides the corresponding saved setting; `--N`, `--S`, and `--h` must match the checkpoint. Pass `--omegas-only` when evaluating a checkpoint trained with only the two energy channels. This keeps the default evaluation configuration aligned with training while allowing deliberate cross-noise experiments.

## Optional CSV generation

Training does not require precomputed spectra. To export a small clean dataset:

```bash
python fast_parallel_generate_data_2d.py \
  --n-params 3 --linear-density 10 --h 10 \
  --n-workers 2 --chunk-size 100 --out-dir spectra_csv_demo
```

Add `--noise-model poisson --T 1000` for measurement noise. Use `--seed` (default `42`) to reproduce a Poisson export; each output chunk receives a deterministic derived seed. The exporter defaults to clean spectra and `--h 30`, whereas training and evaluation default to `--h 10`; set the field explicitly when sharing data between workflows. Programmatic generation uses `HoneycombSpectraGenerator`, with `T=np.inf` for ideal spectra and finite positive `T` for Poisson sampling.

Run any script with `--help` for its complete argument list. Generated output directories and checkpoints are excluded by `.gitignore`; custom output folders may need additional ignore entries.

## Licence and Citation

This project is distributed under the [MIT License](LICENSE).

If you use this work in research or other published work, see [CITATION.cff](https://github.com/Jingyi-Luo/Product_search_ranking_agent/blob/main/CITATION.cff) for the preferred citation.
