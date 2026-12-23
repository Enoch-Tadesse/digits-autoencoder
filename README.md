# How small can the representation be?

Fully connected autoencoders for 8×8 handwritten digits, comparing bottlenecks of 2, 8 and 16 under identical
conditions. Learning Without Labels, intern assignment 1 · Henok Tadesse.

Two results are reported:

- **Main result (notebook section 10):** each model trains until validation MSE stops improving (early stopping),
  with a leaky ReLU and a learning rate that halves when validation stalls. These choices were made on validation
  data only, then frozen before a single test evaluation. The assignment's 30 epochs turned out not to be enough to
  converge, and the instructor confirmed that the assignment is a general guide and better approaches should be used.
- **Baseline (sections 4–9):** 150 epochs, the budget with the lowest validation MSE out of 30, 60, 90 and 150. The
  assignment specifies 30; the baseline was switched after the test results had been seen.

## Contents

| File | What it is |
|---|---|
| `Henok Tadesse.ipynb` | The full workflow: data checks, training, validation, test evaluation, baselines and figures. Saved with all outputs. |
| `Henok Tadesse - denoising.ipynb` | Bonus: the same model design trained to remove noise and to fill in missing pixels. Run it after the main notebook, whose saved model it loads. |
| `denoising.pdf` | Bonus report: noise removal and missing pixels. |
| `digits_autoencoder.csv` | The supplied dataset (must sit next to the notebook). |
| `requirements.txt` | Pinned package versions. |
| `report.pdf` | The report, three pages. |
| `walkthrough/` | Presentation: approach, decisions and findings in 11 pages (PowerPoint and PDF). |
| `outputs/` | Everything the notebook saves: metrics, checkpoints, figures and run metadata. |

## Setup

Tested with **Python 3.14.6** on Linux x86_64. A CPU is enough, and no GPU is used.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name autoencoder-venv --display-name "Python (autoencoder .venv)"
```

`requirements.txt` pulls the CPU build of PyTorch from the PyTorch package index.

## Dataset location

Put `digits_autoencoder.csv` in the same folder as the notebook. The path is set by `DATA_PATH` in section 1 of
the notebook. The notebook checks the file before using it: the columns, 1,797 rows, integer pixels from 0 to 16,
unique IDs, and split sizes of 1,257 / 270 / 270. It stops with a clear message if anything differs.

## Run

**In Jupyter:** open the notebook, choose the kernel *Python (autoencoder .venv)*, then
**Kernel → Restart & Run All**. A full run takes about 6 minutes on a laptop CPU.

**From the terminal:**

```bash
jupyter nbconvert --to notebook --execute --inplace "Henok Tadesse.ipynb"
```

### Run flags (section 1 of the notebook)

| Flag | `True` (default, full run) | `False` (demo mode) |
|---|---|---|
| `RUN_SELECTION` | Runs the selections on validation data (sections 4 and 10.1) | Reloads the frozen configurations and the saved selection results |
| `RUN_TRAINING` | Trains every model from scratch | Reloads the saved checkpoints and training histories |

With both flags set to `False`, the notebook trains nothing. It reloads the saved checkpoints, checks their
fingerprints, and recomputes every test metric and figure in under a minute. It leaves `run_metadata.json`
(the record of the original run) untouched.

## Reproducibility

- **Seed:** 42, applied to Python, NumPy and PyTorch before every training run. The data loader uses its own
  generator, also seeded with 42. The main protocol is also run with seeds 0, 1, 2 and 3 to show the spread.
- **Determinism:** `torch.use_deterministic_algorithms(True)` and `torch.set_num_threads(1)`. The notebook checks that
  two identical runs give exactly the same numbers.
- **Test isolation:** test pixels are loaded only in section 6, after a freeze gate checks the SHA-256 fingerprints
  of the frozen configuration and every checkpoint (all recorded in `outputs/run_metadata.json`). The main protocol
  (section 10) is chosen on validation data only and passes a second freeze gate before its test evaluation.
- **Environment:** `outputs/run_metadata.json` records the Python, package, OS and CPU details of the run. Exact
  numbers may differ slightly on other hardware or library versions.

Expected main results (early stopping, seed 42; ± is the standard error over the 270 test images):

| d | Parameters | Best epoch | Stopped at | Validation MSE | Test MSE | Test MSE, 5 seeds (± std) |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 17,218 | 80 | 100 | 0.0337 | 0.0315 ± 0.0010 | 0.0324 ± 0.0011 |
| 8 | 18,760 | 95 | 115 | 0.0113 | 0.0108 ± 0.0004 | 0.0109 ± 0.0003 |
| 16 | 20,816 | 104 | 124 | 0.0061 | 0.0056 ± 0.0002 | 0.0055 ± 0.0001 |

Expected baseline results (150 epochs):

| d | Parameters | Best epoch | Validation MSE | Test MSE |
|---:|---:|---:|---:|---:|
| 2 | 17,218 | 137 | 0.0340 | 0.0315 |
| 8 | 18,760 | 131 | 0.0119 | 0.0116 |
| 16 | 20,816 | 105 | 0.0060 | 0.0058 |

## Outputs (`outputs/`)

| File | Contents |
|---|---|
| `final_results_table.csv` | Main results (early stopping) with the 150-epoch baseline, 30-epoch and PCA test MSE alongside |
| `metrics_summary.csv` | Baseline results: test MSE per latent size (150 epochs) |
| `test_metrics_all_budgets.csv` | Test MSE for the 30-, 60-, 90- and 150-epoch checkpoints |
| `baseline_metrics.csv` | Mean-image and PCA baselines (validation and test) |
| `per_image_test_errors.csv` | Per-image test MSE for every model |
| `epoch_history.csv` | Train and validation MSE per epoch (30-epoch runs) |
| `selected_test_ids.json` | The test IDs shown in Figure 2 (150-epoch baseline) |
| `frozen_config.json` | The configuration chosen on validation data (section 4) |
| `run_metadata.json` | Environment, seed, determinism settings and file fingerprints |
| `fig1_curves_and_test_mse.png` | Figure 1: training curves and test MSE (150-epoch baseline) |
| `fig2_reconstructions_and_failures.png` | Figure 2: reconstructions and error maps (150-epoch baseline) |
| `fig3_main_result.png` | Figure 3: main models' training curves and test MSE, next to the baseline and PCA |
| `fig4_main_reconstructions.png` | Figure 4: reconstructions and error maps of the main models |
| `plateau/` | Main protocol: frozen choice (`frozen_config_plateau.json`), selection results, the 15 checkpoints (5 seeds × 3 sizes), epoch histories, test metrics, per-image errors, and the learning-rate floor check (`lr_floor_check.csv`, section 12) |
| `checkpoints/`, `extended_*_epochs/` | Model checkpoints (30 epochs, and the supplementary 60 / 90 / 150 epochs) |
| `selection/` | Configuration-selection results (validation only) |
| `diagnostics/` | Supplementary figures, plus the width/learning-rate check (`width_lr_check.csv`) and the seed check (`seed_check.csv`), both on validation data |

## References

- scikit-learn, *Optical recognition of handwritten digits* dataset documentation:
  https://scikit-learn.org/stable/datasets/toy_dataset.html#digits-dataset
- PyTorch, *Optimizing Model Parameters* tutorial: https://pytorch.org/tutorials/beginner/basics/optimization_tutorial.html

## AI assistance

An AI assistant (Claude, Anthropic) was used as a coding and writing aid. The experimental decisions were made
carefully by me, Henok Tadesse: the configuration choice, the epoch budgets, the move to early stopping (confirmed
with the instructor), the learning-rate floor check and the interpretation of the results. Every reported number
comes from running the notebook.
