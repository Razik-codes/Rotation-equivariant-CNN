# Group-Equivariant CNNs: Rotation Symmetry and Data Augmentation

Does building C4 rotation symmetry into a classifier help more than learning from
rotated examples? This exploratory BreastMNIST study compares a CNN with an ESCNN
C4 G-CNN, with and without uniform C4 augmentation, across three seeds.

**The main runs used 100 Adam updates.** A later 3,000-update rerun
([below](#longer-training-3000-updates)) leaves every conclusion unchanged.
CNN validation accuracy fluctuated substantially, with no established cause. This is reconstructed
research code, developed with AI-assisted coding and checked with regression and
numerical tests; it is not the original thesis implementation.

## Main results

Four-angle test accuracy, mean ± sample SD across seeds 42, 123 and 456:

| Model | Parameters | No augmentation | C4 augmentation |
|---|---:|---:|---:|
| CNN | 43,029 | 60.15% ± 4.07% | 83.76% ± 1.54% |
| C4 G-CNN | 38,710 | 84.83% ± 2.25% | 86.11% ± 1.96% |

With augmentation, C4−CNN is +2.35 percentage points (paired-seed 95% t interval
−2.23 to +6.93), which does not establish a clear C4 advantage.

Archived secondary test measurements, mean across three seeds at 0°:

| Model / training | Macro-F1 | Malignant-class F1 | AUROC |
|---|---:|---:|---:|
| CNN / none | 78.67% | 67.86% | 87.00% |
| CNN / C4 augmentation | 78.34% | 66.29% | 84.59% |
| C4 / none | 79.02% | 68.09% | 87.97% |
| C4 / C4 augmentation | 81.27% | 71.82% | 88.62% |

These are archived measurements from saved predictions. They cannot be independently recomputed or verified from the public accuracy-only tables; raw predictions and probabilities remain in the local research archive.

![Accuracy across rotations](results/figures/accuracy_by_angle.png)

[Per-seed/angle measurements](results/per_angle_accuracy.csv),
[accuracy summaries](results/accuracy_summary.csv),
[paired comparisons](results/paired_accuracy.csv), and the
[interval figure](results/figures/paired_confidence_intervals.png) are included.

## Longer training (3,000 updates)

To check whether 100 updates was too short, the full twelve-run study was rerun
with 3,000 updates (600 epochs), validating every 25 updates and otherwise
identical ([configuration](configs/breastmnist_3000.yaml)). This is a new run,
not an archived one. Four-angle test accuracy, mean ± sample SD across seeds:

| Model | No augmentation | C4 augmentation |
|---|---:|---:|
| CNN | 59.99% ± 6.27% | 83.60% ± 1.14% |
| C4 G-CNN | 83.33% ± 1.70% | 83.76% ± 0.98% |

| Paired contrast (percentage points) | 100 updates | 3,000 updates |
|---|---:|---:|
| C4 − CNN, no augmentation | +24.68 [+17.37, +31.99] | +23.34 [+11.57, +35.12] |
| C4 − CNN, C4 augmentation | +2.35 [−2.23, +6.93] | +0.16 [−4.43, +4.75] |
| Augmentation effect, CNN | +23.61 [+9.82, +37.40] | +23.61 [+5.50, +41.72] |
| Augmentation effect, C4 | +1.28 [−3.50, +6.06] | +0.43 [−1.41, +2.27] |

Brackets are paired-seed 95% t intervals. Longer training leaves the conclusions
unchanged: C4 symmetry substitutes for augmentation, and with augmentation the
two architectures are indistinguishable. No cell moves by more than 2.4 points.
Earliest-maximum validation selection chose C4 checkpoints at updates 250–625 and
augmented-CNN checkpoints at 1,450–1,900; unaugmented-CNN choices were erratic
(325, 675, 2,850). The plateau is judged from validation accuracy on 78 images
only, so convergence is supported but not formally established.

![Accuracy across rotations, 3,000 updates](results/breastmnist_3000/accuracy_by_angle.png)

[Per-seed/angle measurements](results/breastmnist_3000/per_angle_accuracy.csv),
[accuracy summaries](results/breastmnist_3000/accuracy_summary.csv),
[paired comparisons](results/breastmnist_3000/paired_accuracy.csv) and the
[interval figure](results/breastmnist_3000/paired_confidence_intervals.png) are included.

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

## Reproduce the published accuracy analysis

```bash
python -m scripts.analyze --output .reproduced/accuracy --check results --plots
```

Use a fresh output directory. This recomputes four-angle seed summaries and paired
intervals from the 48 published seed/angle accuracies, checks all numeric table cells
within 1e−10, and plots the same quantities. (Interval bounds can differ from the
published ones by ~1e−12 across scipy versions; means and SDs reproduce exactly.)
For the 3,000-update tables, use `--input results/breastmnist_3000/per_angle_accuracy.csv
--check results/breastmnist_3000`. Figure rendering can differ by version.
It does **not** recompute predictions or validate each underlying classification.
Image-level bootstrap, F1/AUROC, duplicate-exclusion sensitivity, histories and original
checkpoint diagnostics require the full local archive and are not publicly reproduced here.

## Run the main experiment

Obtain the official 28×28 `breastmnist.npz` from [MedMNIST](https://medmnist.com/)
and place it in `data/`. The [main configuration](configs/breastmnist.yaml) requires
CUDA, uses all official partitions, and disables automatic downloads.

```bash
python -m scripts.train_matrix --config configs/breastmnist.yaml --status
python -m scripts.train --config configs/breastmnist.yaml --results runs/breastmnist_analysis
```

The second command trains twelve runs and evaluates the selected checkpoints.
Use fresh output roots; it writes checkpoints under `runs/breastmnist/` and full
analysis under `runs/breastmnist_analysis/`. It records new configuration, source,
data and environment provenance. New runs need not reproduce historical weights
bit for bit. Apart from the 3,000-update study, no research training was performed
to prepare this export. To rerun that study, use `configs/breastmnist_3000.yaml`
with `--results runs/breastmnist_3000_analysis` (about 25 minutes on one GPU).

See [methodology](docs/methodology.md) for models, evaluation and further analysis
commands, and [limitations](docs/limitations.md) before interpreting the results.
Original development records and provenance remain intact locally; this compact
export contains neither source images nor weights. Unexecuted experiment proposals
are outside its scope. Code is [MIT licensed](LICENSE); dataset rights remain with providers.
