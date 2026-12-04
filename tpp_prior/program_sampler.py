"""
program_sampler.py
==================
Random "point-process program" sampler for synthetic foundation-model pretraining.

Follows the synthetic-prior methodology used in modern foundation models
(e.g., TimesFM, Chronos, SurvivalPFN, and SurF scaling priors): samples diverse
stochastic data-generating programs with varying mark vocabularies K and
orders-of-magnitude time scales.
"""

from typing import List, Optional, Sequence, Tuple
import numpy as np

from .processes import (
    BasePointProcess,
    InhomogeneousPoissonProcess,
    MultivariateHawkesProcess,
    RefractoryNeuronProcess,
    RegimeSwitchingProcess,
    RenewalProcess,
    SelfCorrectingProcess,
)
from .schema import EventStream

ALL_FAMILIES = (
    "multivariate_hawkes",
    "inhomogeneous_poisson",
    "renewal",
    "self_correcting",
    "refractory_neuron",
    "regime_switching",
)


def sample_random_program(
    rng: np.random.Generator,
    family: Optional[str] = None,
    min_marks: int = 1,
    max_marks: int = 16,
    log_scale_range: Tuple[float, float] = (-2.0, 2.5),
) -> BasePointProcess:
    """
    Draw a randomized, guaranteed-stationary point-process program from the prior.
    """
    if family is None:
        family = str(rng.choice(ALL_FAMILIES))

    K = int(rng.integers(min_marks, max_marks + 1))
    # Sample order-of-magnitude scale s = 10^u to span sub-second to multi-day gaps
    time_scale = float(10.0 ** rng.uniform(log_scale_range[0], log_scale_range[1]))

    if family == "multivariate_hawkes":
        mu = rng.uniform(0.1, 0.8, size=K) / max(1.0, K ** 0.5)
        raw_alpha = rng.exponential(scale=1.0, size=(K, K))
        # Sparse coupling mask for realistic cross-excitation topology
        mask = rng.uniform(size=(K, K)) < (0.6 if K <= 4 else 0.35)
        np.fill_diagonal(mask, True)
        raw_alpha = raw_alpha * mask
        beta = rng.uniform(1.2, 4.0, size=(K, K))
        branching = raw_alpha / beta
        eig_max = float(np.max(np.abs(np.linalg.eigvals(branching))))
        target_rho = float(rng.uniform(0.25, 0.78))
        alpha = raw_alpha * (target_rho / max(eig_max, 1e-8))
        return MultivariateHawkesProcess(mu=mu, alpha=alpha, beta=beta, time_scale=time_scale)

    if family == "inhomogeneous_poisson":
        mu_0 = float(rng.uniform(0.2, 1.5))
        amplitude = float(rng.uniform(0.3, 2.5))
        omega = float(rng.uniform(0.2, 1.5))
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        trend = float(rng.uniform(-0.15 * mu_0, 1.5))
        mark_probs = rng.dirichlet(np.ones(K) * 1.5)
        return InhomogeneousPoissonProcess(
            mu_0=mu_0,
            amplitude=amplitude,
            omega=omega,
            phase=phase,
            trend=trend,
            mark_probs=mark_probs,
            time_scale=time_scale,
        )

    if family == "renewal":
        dist_type = str(rng.choice(["weibull", "gamma", "lognormal"]))
        if dist_type == "weibull":
            shape = float(rng.uniform(0.75, 2.4))
            scale = float(rng.uniform(0.25, 0.85))
        elif dist_type == "gamma":
            shape = float(rng.uniform(0.9, 3.5))
            scale = float(rng.uniform(0.15, 0.55))
        else:
            shape = float(rng.uniform(0.35, 0.85))
            scale = float(rng.uniform(0.25, 0.75))
        mark_trans = np.array([
            rng.dirichlet(np.ones(K) * 0.8 + np.eye(K)[r] * 1.5)
            for r in range(K)
        ])
        return RenewalProcess(
            dist_type=dist_type,
            shape=shape,
            scale=scale,
            mark_transition=mark_trans,
            time_scale=time_scale,
        )

    if family == "self_correcting":
        # Keep equilibrium rate mu / mean(alpha) in [1.8, 4.5] so streams
        # comfortably populate horizons without survivorship filtering bias.
        mu = float(rng.uniform(1.2, 3.2))
        mean_alpha = mu / float(rng.uniform(1.8, 4.5))
        alpha = mean_alpha * rng.uniform(0.6, 1.4, size=K)
        mark_probs = rng.dirichlet(np.ones(K) * 1.5)
        return SelfCorrectingProcess(
            mu=mu, alpha=alpha, mark_probs=mark_probs, time_scale=time_scale
        )

    if family == "refractory_neuron":
        lam_base = rng.uniform(0.5, 2.0, size=K) / max(1.0, K ** 0.4)
        tau_abs = rng.uniform(0.05, 0.35, size=K)
        tau_rec = rng.uniform(0.2, 1.0, size=K)
        return RefractoryNeuronProcess(
            lam_base=lam_base, tau_abs=tau_abs, tau_rec=tau_rec, time_scale=time_scale
        )

    if family == "regime_switching":
        R = int(rng.integers(2, 4))
        # Ensure sharp contrast between dormant and bursty regimes
        regime_rates = np.zeros((R, K), dtype=np.float64)
        for r in range(R):
            base = (0.15 if r == 0 else rng.uniform(1.0, 4.0)) / max(1.0, K ** 0.5)
            regime_rates[r] = base * rng.dirichlet(np.ones(K) * 1.2) * K
        trans = rng.uniform(0.03, 0.25, size=(R, R))
        np.fill_diagonal(trans, 0.0)
        return RegimeSwitchingProcess(
            regime_rates=regime_rates, transition_matrix=trans, time_scale=time_scale
        )

    raise ValueError(f"Unknown point-process family: {family}")


def sample_prior_corpus(
    num_streams: int,
    seed: int = 42,
    families: Sequence[str] = ALL_FAMILIES,
    horizon_range: Tuple[float, float] = (30.0, 90.0),
    min_events: int = 16,
    max_events: int = 256,
    min_marks: int = 1,
    max_marks: int = 16,
    log_scale_range: Tuple[float, float] = (-2.0, 2.5),
) -> List[EventStream]:
    """
    Generate a balanced multi-domain synthetic corpus of EventStream objects
    with randomized programs, mark vocabularies, and time scales.
    """
    rng = np.random.default_rng(seed)
    corpus: List[EventStream] = []

    attempts = 0
    max_attempts = num_streams * 5
    while len(corpus) < num_streams and attempts < max_attempts:
        family = families[attempts % len(families)]
        attempts += 1
        program = sample_random_program(
            rng,
            family=family,
            min_marks=min_marks,
            max_marks=max_marks,
            log_scale_range=log_scale_range,
        )
        horizon = float(rng.uniform(horizon_range[0], horizon_range[1]))
        stream = program.sample(horizon=horizon, rng=rng, max_events=max_events)
        if len(stream) >= min_events:
            corpus.append(stream)

    return corpus
