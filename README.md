# Group-Equivariant CNNs: Rotation Symmetry and Data Augmentation

Does building C4 rotation symmetry into a classifier help more than learning from
rotated examples? This exploratory BreastMNIST study compares a CNN with an ESCNN
C4 G-CNN, with and without uniform C4 augmentation, across three seeds.

Headline results come from runs trained for 3,000 Adam updates, long enough for
validation accuracy to plateau. The original 100-update runs are kept below for
comparison; they reach the same conclusions. This is reconstructed research code,
developed with AI-assisted coding and checked with regression and numerical tests;
it is not the original thesis implementation.

## Main results (3,000 updates)

Four-angle test accuracy (0°, 90°, 180°, 270°), mean ± sample SD across seeds
42, 123 and 456:

| Model | Parameters | No augmentation | C4 augmentation |
|---|---:|---:|---:|
| CNN | 43,029 | 59.99% ± 6.27% | 83.60% ± 1.14% |
| C4 G-CNN | 38,710 | 83.33% ± 1.70% | 83.76% ± 0.98% |

| Paired contrast (percentage points) | Mean | Paired-seed 95% t interval |
|---|---:|---:|
| C4 − CNN, no augmentation | +23.34 | +11.57 to +35.12 |
| C4 − CNN, C4 augmentation | +0.16 | −4.43 to +4.75 |
| Augmentation effect, CNN | +23.61 | +5.50 to +41.72 |
| Augmentation effect, C4 | +0.43 | −1.41 to +2.27 |

- **Built-in symmetry substitutes for augmentation.** Without augmentation the
  CNN collapses on rotated images (36.8% at 90°, 45.9% at 270°), while the C4
  G-CNN gives identical predictions at every angle.
- **Augmentation closes the gap.** With C4 augmentation the two architectures are
  indistinguishable (+0.16 points), and augmenting the C4 model changes nothing.
- **Convergence.** Selecting the earliest maximum validation accuracy chose C4
  checkpoints at updates 250–625 and augmented-CNN checkpoints at 1,450–1,900;
  unaugmented-CNN choices were erratic (325, 675, 2,850). The plateau is judged
  from validation accuracy on 78 images only, so convergence is supported but not
  formally established.

![Accuracy across rotations](results/breastmnist_3000/accuracy_by_angle.png)

Secondary test measurements on upright (0°) images, mean across three seeds:

| Model / training | Macro-F1 | Malignant-class F1 | AUROC |
|---|---:|---:|---:|
| CNN / none | 81.15% | 72.43% | 90.29% |
| CNN / C4 augmentation | 78.26% | 67.84% | 88.05% |
| C4 / none | 78.60% | 68.56% | 90.25% |
| C4 / C4 augmentation | 79.10% | 69.24% | 90.05% |

These use upright images only, where the unaugmented CNN is not penalised for
lacking rotation robustness; they do not reflect the rotated-test results above.

[Per-seed/angle accuracies](results/breastmnist_3000/per_angle_accuracy.csv),
[accuracy summaries](results/breastmnist_3000/accuracy_summary.csv),
[paired comparisons](results/breastmnist_3000/paired_accuracy.csv),
[per-run F1/AUROC](results/breastmnist_3000/secondary_metrics.csv) and the
[interval figure](results/breastmnist_3000/paired_confidence_intervals.png) are included.

## Original 100-update runs

The original study trained each run for 100 updates (20 epochs), which did not
establish convergence; CNN validation accuracy fluctuated substantially, with no
established cause.

| Model | No augmentation | C4 augmentation |
|---|---:|---:|
| CNN | 60.15% ± 4.07% | 83.76% ± 1.54% |
| C4 G-CNN | 84.83% ± 2.25% | 86.11% ± 1.96% |

| Paired contrast (percentage points) | 100 updates | 3,000 updates |
|---|---:|---:|
| C4 − CNN, no augmentation | +24.68 [+17.37, +31.99] | +23.34 [+11.57, +35.12] |
| C4 − CNN, C4 augmentation | +2.35 [−2.23, +6.93] | +0.16 [−4.43, +4.75] |
| Augmentation effect, CNN | +23.61 [+9.82, +37.40] | +23.61 [+5.50, +41.72] |
| Augmentation effect, C4 | +1.28 [−3.50, +6.06] | +0.43 [−1.41, +2.27] |

Brackets are paired-seed 95% t intervals. No cell moves by more than 2.4 points
between the two budgets, and the conclusions are the same.

Archived secondary test measurements, mean across three seeds at 0°:

| Model / training | Macro-F1 | Malignant-class F1 | AUROC |
|---|---:|---:|---:|
| CNN / none | 78.67% | 67.86% | 87.00% |
| CNN / C4 augmentation | 78.34% | 66.29% | 84.59% |
| C4 / none | 79.02% | 68.09% | 87.97% |
| C4 / C4 augmentation | 81.27% | 71.82% | 88.62% |

These come from saved predictions and cannot be recomputed from the public
accuracy-only tables. A fresh 100-update retrain with the main configuration
reproduced them to the precision shown.

![Accuracy across rotations, 100 updates](results/figures/accuracy_by_angle.png)

[Per-seed/angle measurements](results/per_angle_accuracy.csv),
[accuracy summaries](results/accuracy_summary.csv),
[paired comparisons](results/paired_accuracy.csv), and the
[interval figure](results/figures/paired_confidence_intervals.png) are included.

## Install and test

From the repository root, using Python 3.10–3.12 on Linux:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -c constraints.txt -e '.[test,medical]'
python -m pip check
python -m pytest -q
```

Use a compatible Torch/torchvision pair for your CPU/CUDA platform. ESCNN's py3nj
may require Fortran and BLAS/LAPACK build tools. Tests use small synthetic fixtures,
including optimizer/recovery checks; they need no source datasets or historical weights.

## Reproduce the accuracy analysis

```bash
python -m scripts.analyze --input results/breastmnist_3000/per_angle_accuracy.csv \
    --output .reproduced/accuracy_3000 --check results/breastmnist_3000 --plots
python -m scripts.analyze --output .reproduced/accuracy --check results --plots
```

Use a fresh output directory. This recomputes four-angle seed summaries and paired
intervals from the 48 seed/angle accuracies of each study (3,000 and 100 updates),
checks all numeric table cells
within 1e−10, and plots the same quantities. (Interval bounds can differ from the
published ones by ~1e−12 across scipy versions; means and SDs reproduce exactly.)
Figure rendering can differ by version.
It does **not** recompute predictions or validate each underlying classification.
Image-level bootstrap, archived 100-update F1/AUROC, duplicate-exclusion sensitivity,
histories and original checkpoint diagnostics require the full local archive and are
not publicly reproduced here.

## Run the experiments

Obtain the official 28×28 `breastmnist.npz` from [MedMNIST](https://medmnist.com/)
and place it in `data/`. Both configurations require CUDA, use all official
partitions, and disable automatic downloads. The
[3,000-update configuration](configs/breastmnist_3000.yaml) produces the headline
results (about 25 minutes on one GPU); the
[100-update configuration](configs/breastmnist.yaml) produces the original runs.

```bash
python -m scripts.train --config configs/breastmnist_3000.yaml --results runs/breastmnist_3000_analysis
python -m scripts.train --config configs/breastmnist.yaml --results runs/breastmnist_analysis
python -m scripts.train_matrix --config configs/breastmnist_3000.yaml --status
```

Each `train` command trains twelve runs and evaluates the selected checkpoints;
`train_matrix --status` reports the progress of each run for a configuration. Use fresh
output roots; checkpoints go under `runs/breastmnist_3000/` or `runs/breastmnist/`.
Each run records new configuration, source, data and environment provenance. New
runs need not reproduce historical weights bit for bit. Apart from the 3,000-update
study, no research training was performed to prepare this export.

See [methodology](docs/methodology.md) for models, evaluation and further analysis
commands, and [limitations](docs/limitations.md) before interpreting the results.
Original development records and provenance remain intact locally; this compact
export contains neither source images nor weights. Unexecuted experiment proposals
are outside its scope. Code is [MIT licensed](LICENSE); dataset rights remain with providers.
