"""
calibration.py
==============
Statistical verification of synthetic Temporal Point Process generators via the
Time Rescaling Theorem (TRT).

By the Time Rescaling Theorem (Brown et al., 2002; Daley & Vere-Jones, 2003),
if lambda*(t) is the true conditional intensity function of an event sequence,
then the rescaled inter-event times:
    z_i = int_{t_{i-1}}^{t_i} lambda*(s) ds
are i.i.d. Unit Exponential random variables: z_i ~ Exp(1),
and u_i = 1 - exp(-z_i) ~ Uniform(0, 1).
"""

from typing import Dict, List
import numpy as np
from scipy import stats


def evaluate_time_rescaling(compensators: np.ndarray) -> Dict[str, float]:
    """
    Evaluate goodness-of-fit of ground-truth compensators z_i against Exp(1).
    Returns KS statistic, p-value, Uniform Q-Q Deviation (QQD), mean, and std.
    """
    z = np.asarray(compensators, dtype=np.float64)
    z = z[np.isfinite(z) & (z >= 0.0)]
    if len(z) < 5:
        return {
            "n_events": float(len(z)),
            "ks_stat": 1.0,
            "ks_pvalue": 0.0,
            "qqd": 1.0,
            "mean_z": 0.0,
            "std_z": 0.0,
        }

    # Exact 1-sample Kolmogorov-Smirnov test against Exponential(scale=1.0)
    ks_res = stats.kstest(z, "expon", args=(0.0, 1.0))

    # Map to Uniform(0, 1) via CDF transformation: u_i = 1 - exp(-z_i)
    u = 1.0 - np.exp(-z)
    u_sorted = np.sort(u)
    n = len(u_sorted)
    theoretical_q = (np.arange(n) + 0.5) / n
    qqd = float(np.mean(np.abs(u_sorted - theoretical_q)))

    return {
        "n_events": float(n),
        "ks_stat": float(ks_res.statistic),
        "ks_pvalue": float(ks_res.pvalue),
        "qqd": qqd,
        "mean_z": float(np.mean(z)),
        "std_z": float(np.std(z)),
    }


def aggregate_family_calibration(streams: List[object]) -> Dict[str, Dict[str, float]]:
    """Aggregate compensators grouped by family name and verify TRT calibration."""
    grouped: Dict[str, List[np.ndarray]] = {}
    for s in streams:
        grouped.setdefault(s.family, []).append(s.compensators)

    report: Dict[str, Dict[str, float]] = {}
    for family, comp_list in grouped.items():
        all_z = np.concatenate(comp_list)
        report[family] = evaluate_time_rescaling(all_z)
    return report
