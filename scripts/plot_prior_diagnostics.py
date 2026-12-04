#!/usr/bin/env python3
"""
plot_prior_diagnostics.py
=========================
Generates publication-quality diagnostic plots for `tpp-prior`:
1. `results/tpp_prior_gallery.png`: Canonical multi-mark event rasters and
   ground-truth conditional intensities lambda*(t) across all 6 process families.
2. `results/trt_ks_calibration.png`: Time-Rescaling Theorem Uniform Q-Q plots
   verifying exact statistical calibration against Exp(1) across all 6 families.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from tpp_prior import (
    ALL_FAMILIES,
    InhomogeneousPoissonProcess,
    MultivariateHawkesProcess,
    RefractoryNeuronProcess,
    RegimeSwitchingProcess,
    RenewalProcess,
    SelfCorrectingProcess,
    evaluate_time_rescaling,
    sample_prior_corpus,
)

FAMILY_DISPLAY = {
    "multivariate_hawkes": "Multivariate Hawkes (Self & Mutual Excitation)",
    "inhomogeneous_poisson": "Inhomogeneous & Periodic Poisson",
    "renewal": "Renewal Process (Weibull / Gamma / LogNormal)",
    "self_correcting": "Self-Correcting (Inhibitory Growth-Drop)",
    "refractory_neuron": "Refractory Spiking-Neuron Network",
    "regime_switching": "Regime-Switching Mixture (MMPP)",
}

FAMILY_COLORS = {
    "multivariate_hawkes": "#1a73e8",
    "inhomogeneous_poisson": "#0f9d58",
    "renewal": "#9334e6",
    "self_correcting": "#e37400",
    "refractory_neuron": "#d93025",
    "regime_switching": "#00897b",
}


def build_showcase_streams(seed: int = 101):
    """Instantiate one visually crisp representative stream from each family (scale=1.0)."""
    rng = np.random.default_rng(seed)

    hawkes = MultivariateHawkesProcess(
        mu=np.array([0.18, 0.14, 0.12]),
        alpha=np.array([
            [0.85, 0.35, 0.05],
            [0.25, 0.75, 0.25],
            [0.10, 0.30, 0.80],
        ]),
        beta=np.full((3, 3), 2.2),
        time_scale=1.0,
    ).sample(horizon=35.0, rng=rng, max_events=180)

    inhomog = InhomogeneousPoissonProcess(
        mu_0=0.35,
        amplitude=1.45,
        omega=0.55,
        phase=0.4,
        trend=0.9,
        mark_probs=np.array([0.4, 0.35, 0.25]),
        time_scale=1.0,
    ).sample(horizon=35.0, rng=rng, max_events=180)

    renewal = RenewalProcess(
        dist_type="weibull",
        shape=2.2,
        scale=0.95,
        mark_transition=np.array([
            [0.6, 0.25, 0.15],
            [0.2, 0.6, 0.2],
            [0.15, 0.25, 0.6],
        ]),
        time_scale=1.0,
    ).sample(horizon=35.0, rng=rng, max_events=180)

    self_corr = SelfCorrectingProcess(
        mu=1.1,
        alpha=np.array([0.65, 0.95, 1.25]),
        mark_probs=np.array([0.4, 0.35, 0.25]),
        time_scale=1.0,
    ).sample(horizon=35.0, rng=rng, max_events=180)

    refractory = RefractoryNeuronProcess(
        lam_base=np.array([0.85, 0.75, 0.65]),
        tau_abs=np.array([0.25, 0.30, 0.35]),
        tau_rec=np.array([0.55, 0.65, 0.75]),
        time_scale=1.0,
    ).sample(horizon=35.0, rng=rng, max_events=180)

    regime = RegimeSwitchingProcess(
        regime_rates=np.array([
            [0.08, 0.06, 0.06],
            [1.30, 1.10, 0.90],
        ]),
        transition_matrix=np.array([
            [0.0, 0.14],
            [0.22, 0.0],
        ]),
        time_scale=1.0,
    ).sample(horizon=35.0, rng=rng, max_events=180)

    return [
        ("multivariate_hawkes", hawkes),
        ("inhomogeneous_poisson", inhomog),
        ("renewal", renewal),
        ("self_correcting", self_corr),
        ("refractory_neuron", refractory),
        ("regime_switching", regime),
    ]


def plot_gallery(output_path: str):
    """Render 2x3 showcase of intensities lambda*(t_i^-) and multi-mark event rasters."""
    showcase = build_showcase_streams()
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), dpi=280)
    axes = axes.flatten()

    mark_palette = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]

    for idx, (fam, stream) in enumerate(showcase):
        ax = axes[idx]
        t = stream.timestamps
        lam = stream.intensities
        marks = stream.marks
        color = FAMILY_COLORS[fam]

        # Plot conditional intensity trajectory at event arrivals
        ax.plot(t, lam, color=color, linewidth=1.6, alpha=0.85, label=r"Intensity $\lambda^*(t_i^-)$")
        ax.fill_between(t, 0, lam, color=color, alpha=0.14)

        # Plot mark-colored event stems near baseline
        y_max = max(float(np.max(lam)) * 1.22, 1.0)
        y_raster = -0.10 * y_max
        for m in range(stream.num_marks):
            sel = marks == m
            if np.any(sel):
                ax.scatter(
                    t[sel],
                    np.full(np.sum(sel), y_raster * (0.65 + 0.35 * (m / max(1, stream.num_marks - 1)))),
                    c=mark_palette[m % len(mark_palette)],
                    marker="|",
                    s=110,
                    linewidths=1.8,
                    label=f"Mark {m}" if idx == 0 else None,
                )

        ax.axhline(0.0, color="#444444", linewidth=0.8, alpha=0.6)
        ax.set_ylim(-0.18 * y_max, y_max)
        ax.set_xlim(0.0, 35.0)
        ax.set_title(f"{FAMILY_DISPLAY[fam]}\n(N = {len(stream)} events)", fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel("Continuous Time $t$", fontsize=10)
        ax.set_ylabel(r"Conditional Rate $\lambda^*(t)$", fontsize=10)
        ax.grid(True, linestyle=":", alpha=0.5)
        if idx == 0:
            ax.legend(loc="upper right", fontsize=8, frameon=True, ncol=2)

    fig.suptitle(
        "TPP-Prior: Diverse Synthetic Point-Process 'Programs' Across Canonical Dynamics",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    print(f"[+] Saved process gallery to: {output_path}")


def plot_calibration_qq(output_path: str):
    """Render 2x3 Uniform Q-Q calibration plots verifying the Time Rescaling Theorem."""
    streams = sample_prior_corpus(
        num_streams=1200,
        seed=2026,
        horizon_range=(35.0, 80.0),
        min_events=20,
        max_events=256,
        min_marks=2,
        max_marks=16,
        log_scale_range=(-2.0, 2.5),
    )

    grouped = {}
    for s in streams:
        grouped.setdefault(s.family, []).append(s.compensators)

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2), dpi=280)
    axes = axes.flatten()

    for idx, fam in enumerate(ALL_FAMILIES):
        ax = axes[idx]
        z_all = np.concatenate(grouped[fam])
        metrics = evaluate_time_rescaling(z_all)

        u = np.sort(1.0 - np.exp(-z_all))
        n = len(u)
        q_theo = (np.arange(n) + 0.5) / n
        # Subsample points cleanly for crisp PDF/PNG vector density
        stride = max(1, n // 400)
        u_sub = u[::stride]
        q_sub = q_theo[::stride]

        # 95% Kolmogorov-Smirnov confidence band around Uniform(0,1) diagonal
        ks_band = 1.36 / np.sqrt(n)
        ax.fill_between(
            q_sub,
            np.clip(q_sub - ks_band, 0, 1),
            np.clip(q_sub + ks_band, 0, 1),
            color="#e8f0fe",
            alpha=0.85,
            label="95% KS Confidence Band",
        )
        ax.plot([0, 1], [0, 1], "k--", linewidth=1.4, label="Theoretical Uniform(0,1)")
        ax.plot(q_sub, u_sub, color=FAMILY_COLORS[fam], linewidth=2.2, label="Empirical TRT Residuals")

        stats_box = (
            f"n = {int(metrics['n_events']):,}\n"
            f"E[z] = {metrics['mean_z']:.3f}\n"
            f"KS = {metrics['ks_stat']:.4f} (p={metrics['ks_pvalue']:.2f})\n"
            f"QQD = {metrics['qqd']:.4f}"
        )
        ax.text(
            0.05,
            0.93,
            stats_box,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8.5,
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc", alpha=0.95),
        )

        ax.set_title(FAMILY_DISPLAY[fam], fontsize=10.5, fontweight="bold", pad=8)
        ax.set_xlabel("Theoretical Uniform(0, 1) Quantiles", fontsize=9.5)
        ax.set_ylabel(r"Empirical $u_i = 1 - \exp(-\Lambda^*_i)$", fontsize=9.5)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.grid(True, linestyle=":", alpha=0.5)
        if idx == 0:
            ax.legend(loc="lower right", fontsize=8, frameon=True)

    fig.suptitle(
        "Time-Rescaling Theorem Calibration Across Multi-Scale Synthetic Point-Process Priors",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    print(f"[+] Saved TRT Q-Q calibration plot to: {output_path}")


if __name__ == "__main__":
    results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
    os.makedirs(results_dir, exist_ok=True)
    plot_gallery(os.path.join(results_dir, "tpp_prior_gallery.png"))
    plot_calibration_qq(os.path.join(results_dir, "trt_ks_calibration.png"))
