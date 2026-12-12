# Loss of Plasticity in Deep Continual Learning

CMP5103 — Artificial Intelligence Semester Project

## Overview

This project reproduces selected experiments from Dohare et al. (2024),
"Loss of Plasticity in Deep Continual Learning", published in Nature.

The project investigates loss of plasticity using Online Permuted MNIST
and compares Standard Backpropagation (BP) with Continual
Backpropagation (CBP).

## Original Paper

https://doi.org/10.1038/s41586-024-07711-7

## Experiments

- Standard Backpropagation: 150 sequential tasks
- Continual Backpropagation: 150 sequential tasks
- Network diagnostics: dead neurons, weight magnitude and effective rank
- Novel extension: delayed activation of CBP after 150 tasks

All main experiments were repeated using three random seeds: 42, 43 and 44.

## Main Results

| Method | Mean Online Accuracy |
|---|---:|
| Standard BP | 94.801% |
| Continual BP | 95.254% |
| Continued BP (extension) | 94.531% |
| Delayed CBP (extension) | 95.161% |

Delayed CBP improved mean online accuracy by 0.630 percentage points
compared with continued standard backpropagation.

## Project Structure

- `src/`: Dataset, model, trainer and CBP implementation
- `experiments/`: Training and diagnostic scripts
- `analysis/`: Extension analysis
- `tests/`: Implementation verification
- `figures/`: Experimental visualizations
- `results/`: Experimental results and configurations

## Environment

- Windows
- NVIDIA GeForce RTX 4070 Ti (12 GB)
- PyTorch 2.11.0
- Torchvision 0.26.0
- CUDA 12.8 PyTorch build

## Installation

Clone the repository:

```bash
git clone https://github.com/hiamsevval/loss-of-plasticity.git
cd loss-of-plasticity
```

Create and activate a suitable Python environment.

Install the CUDA-enabled PyTorch packages:

```bash
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
```

Install the remaining core dependencies:

```bash
pip install numpy==2.4.6 pandas==3.1.1 matplotlib==3.11.2
```

The full original environment package list is available in
`requirements.txt`.

## Verification

```bash
python -m tests.test_permuted_mnist
python -m tests.test_model
python -m tests.test_continual_backprop
```

## Reproduce the Experiments

The following Windows batch scripts execute the main experiments
automatically for all three seeds:

```cmd
run_bp_overnight.bat
run_cbp_overnight.bat
run_delayed_cbp_overnight.bat
```

Run the standard BP experiments before the delayed CBP extension,
because the extension requires the saved BP checkpoints.

## Analysis

```bash
python -m experiments.analyze_backprop
python -m experiments.analyze_diagnostics --device cuda
python -m analysis.analyze_delayed_cbp
python -m experiments.analyze_delayed_diagnostics --device cuda
python -m experiments.analyze_comparison
```

Model checkpoints and MNIST data are not included in the repository
due to their size. They are generated or downloaded when executing
the experiments.

Precomputed experimental results are included for inspection.

## Computational Cost

Approximately 23.8 GPU-hours for the main reproduction and extension
training experiments, excluding pilot experiments and analysis.

## Reference

Dohare, S., Hernandez-Garcia, J. F., Lan, Q., Rahman, P.,
Mahmood, A. R., & Sutton, R. S. (2024).
Loss of plasticity in deep continual learning.
Nature, 632, 768–774.
https://doi.org/10.1038/s41586-024-07711-7