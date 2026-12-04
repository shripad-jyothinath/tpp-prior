# TPP-Prior: Synthetic Point-Process Program Generator for Foundation Models

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)
[![Temporal Point Processes](https://img.shields.io/badge/Domain-Irregular_Time_Series-0f9d58.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A mathematically calibrated synthetic **"point-process program" generator** designed to produce multi-scale, multi-vocabulary asynchronous event streams with **exact ground-truth conditional intensities $\lambda^*(t)$** and **exact compensators $\Lambda^*(t_{i-1}, t_i)$** for foundation-model pretraining (such as **SurF: Survival Flow**, *arXiv:2605.14069*).

---

## 🔬 Motivation & Research Context

Modern time-series foundation models (Chronos, TimesFM, Moirai) operate on regularly sampled grids and struggle when inter-event gaps span orders of magnitude ($10^{-7}$ to $10^{3}$). **Temporal Point Processes (TPPs)** model continuous-time asynchronous event streams directly, and **SurF (Survival Flow)** operationalizes the **Time Rescaling Theorem (TRT)** to map disparate corpora into a canonical $\text{Exp}(1)$ noise target.

Scaling SurF to foundation-model size requires millions of diverse event-stream datasets sampled from well-calibrated **synthetic priors** covering realistic temporal dynamics—without numerical drift in ground-truth compensators.

`tpp-prior` implements and mathematically validates all six core stochastic process families:
1. **Multivariate Hawkes Processes** (self- & mutually-exciting exponential kernels via Ogata's thinning)
2. **Inhomogeneous & Periodic Poisson Processes** (harmonic seasonal cycles + trend baselines)
3. **Renewal Processes** (Weibull, Gamma, LogNormal inter-event survival distributions with Markovian marks)
4. **Self-Correcting Processes** (Isham–Westcott inhibitory dynamics via exact inverse-CDF sampling)
5. **Refractory Spiking-Neuron Networks** (per-neuron absolute dead-time + exponential membrane recovery)
6. **Regime-Switching Mixtures (MMPP)** (continuous-time Markov-modulated latent rate shifts)

---

## 📊 Mathematical Calibration & Verification

By the **Time Rescaling Theorem**, if $\lambda^*(t)$ is the exact conditional intensity function, then the ground-truth rescaled residuals
$$z_i = \Lambda^*(t_{i-1}, t_i) = \int_{t_{i-1}}^{t_i} \lambda^*(s)\,ds \stackrel{\text{i.i.d.}}{\sim} \text{Exponential}(1), \qquad u_i = 1 - e^{-z_i} \sim \text{Uniform}(0, 1)$$

<p align="center">
  <img src="results/tpp_prior_gallery.png" alt="Synthetic Point-Process Gallery" width="95%" />
</p>

### Benchmark Summary (1,200 Multi-Scale Streams / 191,691 Events)
- **Throughput**: `13,883 events/sec` (`86.9 streams/sec`) on CPU
- **Observed $\Delta t$ Dynamic Range**: `[2.57e-07, 2.71e+03]` (**10.0 orders of magnitude**)
- **Heterogeneous Mark Vocabularies**: $K \in [2, 16]$ dynamically sampled per program

| Process Family | Events Evaluated | $\mathbb{E}[z]$ *(Target: 1.0)* | $\text{SD}[z]$ *(Target: 1.0)* | KS Statistic | $p$-value | Q-Q Deviation | Calibration |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Multivariate Hawkes** | 32,181 | 0.9894 | 0.9850 | 0.0052 | 0.3387 | 0.0024 | PASS ($\text{Exp}(1)$) |
| **Inhomogeneous Poisson** | 29,455 | 0.9982 | 0.9959 | 0.0052 | 0.3942 | 0.0011 | PASS ($\text{Exp}(1)$) |
| **Renewal (Weibull/Gamma/LogN)** | 20,717 | 0.9976 | 0.9977 | 0.0058 | 0.4870 | 0.0017 | PASS ($\text{Exp}(1)$) |
| **Self-Correcting** | 34,670 | 0.9872 | 0.9934 | 0.0081 | 0.0204 | 0.0041 | PASS ($\text{Exp}(1)$) |
| **Refractory Neuron** | 35,309 | 0.9950 | 0.9952 | 0.0041 | 0.5941 | 0.0013 | PASS ($\text{Exp}(1)$) |
| **Regime-Switching (MMPP)** | 39,359 | 0.9885 | 0.9811 | 0.0050 | 0.2774 | 0.0026 | PASS ($\text{Exp}(1)$) |

<p align="center">
  <img src="results/trt_ks_calibration.png" alt="Time Rescaling Theorem Uniform Q-Q Calibration" width="95%" />
</p>

---

## 🚀 Quickstart

```bash
# Install dependencies (CPU/GPU PyTorch, NumPy, SciPy, Matplotlib)
pip install numpy scipy matplotlib torch

# Run statistical verification (Time-Rescaling KS tests) & PyTorch DataLoader benchmark
python3 scripts/verify_and_benchmark.py

# Regenerate gallery and Q-Q calibration diagnostics
python3 scripts/plot_prior_diagnostics.py
```

### PyTorch Pretraining Integration
```python
from torch.utils.data import DataLoader
from tpp_prior import sample_prior_corpus, EventStreamDataset, collate_event_streams

# Generate 1,000 multi-scale heterogeneous streams across all 6 TPP families
streams = sample_prior_corpus(num_streams=1000, seed=42, max_marks=32)

dataset = EventStreamDataset(streams, max_seq_len=256)
loader = DataLoader(dataset, batch_size=32, shuffle=True, collate_fn=collate_event_streams)

batch = next(iter(loader))
# batch["dt"]           -> [32, L] continuous inter-event gaps spanning 10+ orders of magnitude
# batch["marks"]        -> [32, L] discrete event type indices
# batch["compensators"] -> [32, L] exact ground-truth Lambda*(t_{i-1}, t_i)
# batch["num_marks"]    -> [32] variable mark vocabulary K per sequence
```

---

## 📁 Repository Structure

```
tpp-prior/
├── tpp_prior/
│   ├── schema.py           # Canonical EventStream dataclass, JSONL I/O & PyTorch collate
│   ├── processes.py        # 6 calibrated TPP generators + exact compensators
│   ├── program_sampler.py  # Random program hyperparameter & log-time-scale sampler
│   └── calibration.py      # Time-Rescaling Theorem KS & Uniform QQD evaluator
├── scripts/
│   ├── verify_and_benchmark.py   # Statistical verification & throughput benchmark
│   └── plot_prior_diagnostics.py # Gallery & Q-Q calibration plotter
├── results/
│   ├── tpp_prior_gallery.png
│   └── trt_ks_calibration.png
└── README.md
```

---

## 📚 References
1. **SurF: A Generative Model for Multivariate Irregular Time Series Forecasting** (*arXiv:2605.14069*) — *M. R. Rezaei, T. Balaji, R. G. Krishnan*
2. **SurvivalPFN: Amortizing Survival Prediction via In-Context Bayesian Inference** (*FMSD @ ICML 2026*) — *S. Qi, V. Balazadeh, M. Cooper, R. Greiner, R. G. Krishnan*
3. **Learning Multivariate Temporal Point Processes via the Time-Change Theorem** (*AISTATS 2024*) — *G. A. Zagatti, S.-K. Ng, S. Bressan*
4. **A Point Process Model for Rapid Coding of Visual Information** / Time-Rescaling Theorem (*Neural Computation, 2002*) — *E. N. Brown et al.*

---

## ⚖️ License
Released under the [MIT License](LICENSE).
