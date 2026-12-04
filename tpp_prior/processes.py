"""
processes.py
============
Mathematically exact synthetic Temporal Point Process (TPP) generators for
foundation-model pretraining ("point-process programs").

Every family computes exact ground-truth conditional intensities lambda*(t)
and exact compensators Lambda*(t_{i-1}, t_i) = int_{t_{i-1}}^{t_i} lambda*(s) ds
satisfying the Time Rescaling Theorem: z_i = Lambda*(t_{i-1}, t_i) ~ Exp(1) i.i.d.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy import stats

from .schema import EventStream


def _apply_time_scale(
    timestamps: np.ndarray,
    intensities: np.ndarray,
    horizon: float,
    time_scale: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Scale event times by s while dividing intensity rates by s (compensator invariant)."""
    ts_scaled = timestamps * time_scale
    prev = np.concatenate(([0.0], ts_scaled[:-1])) if len(ts_scaled) > 0 else np.empty(0)
    dt_scaled = ts_scaled - prev
    intens_scaled = intensities / time_scale
    return ts_scaled, dt_scaled, intens_scaled, horizon * time_scale


class BasePointProcess(ABC):
    """Abstract base class for calibrated point-process program generators."""

    family_name: str = "base"

    def __init__(self, num_marks: int, time_scale: float = 1.0):
        self.num_marks = int(num_marks)
        self.time_scale = float(time_scale)

    @abstractmethod
    def sample(
        self,
        horizon: float,
        rng: np.random.Generator,
        max_events: int = 5000,
    ) -> EventStream:
        """Sample an EventStream on [0, horizon] (before time_scale scaling)."""

    @abstractmethod
    def get_metadata(self) -> Dict[str, object]:
        """Return program hyperparameters for downstream logging and inspection."""

    def _package_stream(
        self,
        timestamps_raw: List[float],
        marks: List[int],
        compensators: List[float],
        intensities_raw: List[float],
        horizon_raw: float,
    ) -> EventStream:
        ts = np.asarray(timestamps_raw, dtype=np.float64)
        mk = np.asarray(marks, dtype=np.int64)
        comp = np.asarray(compensators, dtype=np.float64)
        ints = np.asarray(intensities_raw, dtype=np.float64)

        ts_s, dt_s, ints_s, h_s = _apply_time_scale(ts, ints, horizon_raw, self.time_scale)
        return EventStream(
            timestamps=ts_s,
            dt=dt_s,
            marks=mk,
            num_marks=self.num_marks,
            horizon=h_s,
            compensators=comp,
            intensities=ints_s,
            family=self.family_name,
            time_scale=self.time_scale,
            metadata=self.get_metadata(),
        )


class MultivariateHawkesProcess(BasePointProcess):
    """
    Multivariate self- and mutually-exciting Hawkes process with exponential kernels:
        lambda_k(t) = mu_k + sum_{t_i < t} alpha_{k, k_i} * exp(-beta_{k, k_i} * (t - t_i))
    Simulated via Ogata's modified thinning algorithm with exact O(K^2) recursive state updates.
    """

    family_name = "multivariate_hawkes"

    def __init__(
        self,
        mu: np.ndarray,
        alpha: np.ndarray,
        beta: np.ndarray,
        time_scale: float = 1.0,
    ):
        num_marks = len(mu)
        super().__init__(num_marks=num_marks, time_scale=time_scale)
        self.mu = np.asarray(mu, dtype=np.float64)
        self.alpha = np.asarray(alpha, dtype=np.float64)
        self.beta = np.asarray(beta, dtype=np.float64)

    def get_metadata(self) -> Dict[str, object]:
        branching = self.alpha / self.beta
        spectral_radius = float(np.max(np.abs(np.linalg.eigvals(branching))))
        return {
            "mu_mean": float(np.mean(self.mu)),
            "spectral_radius": spectral_radius,
            "beta_mean": float(np.mean(self.beta)),
        }

    def sample(
        self,
        horizon: float,
        rng: np.random.Generator,
        max_events: int = 5000,
    ) -> EventStream:
        K = self.num_marks
        t = 0.0
        t_last = 0.0
        # State S[k, m] tracks sum_{t_i < t, k_i == m} exp(-beta[k, m] * (t - t_i))
        state = np.zeros((K, K), dtype=np.float64)
        state_at_last = np.zeros((K, K), dtype=np.float64)

        timestamps: List[float] = []
        marks: List[int] = []
        compensators: List[float] = []
        intensities: List[float] = []

        mu_sum = float(np.sum(self.mu))

        while t < horizon and len(timestamps) < max_events:
            # Upper bound is exact total intensity right after t since kernels strictly decay
            lam_vec_curr = self.mu + np.sum(self.alpha * state, axis=1)
            upper_bound = float(np.sum(lam_vec_curr))
            if upper_bound <= 1e-12:
                break

            dt_prop = float(rng.exponential(1.0 / upper_bound))
            t_prop = t + dt_prop
            if t_prop > horizon:
                break

            # Advance recursive kernel states by dt_prop
            decay = np.exp(-self.beta * dt_prop)
            state_prop = state * decay
            lam_vec_prop = self.mu + np.sum(self.alpha * state_prop, axis=1)
            total_lam_prop = float(np.sum(lam_vec_prop))

            u = float(rng.uniform(0.0, 1.0))
            if u * upper_bound <= total_lam_prop:
                # Accepted event at t_prop
                probs = lam_vec_prop / total_lam_prop
                mark = int(rng.choice(K, p=probs))

                # Exact compensator integrated over [t_last, t_prop]
                gap = t_prop - t_last
                decay_gap = np.exp(-self.beta * gap)
                kernel_int = np.sum(
                    (self.alpha / self.beta) * state_at_last * (1.0 - decay_gap)
                )
                comp = mu_sum * gap + float(kernel_int)

                timestamps.append(t_prop)
                marks.append(mark)
                compensators.append(comp)
                intensities.append(total_lam_prop)

                # Update post-event state for next interval
                state_prop[:, mark] += 1.0
                state = state_prop
                state_at_last = state_prop.copy()
                t = t_prop
                t_last = t_prop
            else:
                state = state_prop
                t = t_prop

        return self._package_stream(timestamps, marks, compensators, intensities, horizon)


class InhomogeneousPoissonProcess(BasePointProcess):
    """
    Periodic + linear-trend Inhomogeneous Poisson Process:
        lambda(t) = mu_0 + amplitude * (1 + sin(omega * t + phase)) + trend * (t / horizon)
    """

    family_name = "inhomogeneous_poisson"

    def __init__(
        self,
        mu_0: float,
        amplitude: float,
        omega: float,
        phase: float,
        trend: float,
        mark_probs: np.ndarray,
        time_scale: float = 1.0,
    ):
        super().__init__(num_marks=len(mark_probs), time_scale=time_scale)
        self.mu_0 = float(mu_0)
        self.amplitude = float(amplitude)
        self.omega = float(omega)
        self.phase = float(phase)
        self.trend = float(trend)
        self.mark_probs = np.asarray(mark_probs, dtype=np.float64)
        self.mark_probs /= np.sum(self.mark_probs)

    def get_metadata(self) -> Dict[str, object]:
        return {
            "mu_0": self.mu_0,
            "amplitude": self.amplitude,
            "omega": self.omega,
            "trend": self.trend,
        }

    def _intensity(self, t: float, horizon: float) -> float:
        val = (
            self.mu_0
            + self.amplitude * (1.0 + np.sin(self.omega * t + self.phase))
            + self.trend * (t / max(horizon, 1e-9))
        )
        return float(max(val, 1e-9))

    def _cumulative_integral(self, t0: float, t1: float, horizon: float) -> float:
        harmonic = 0.0
        if abs(self.omega) > 1e-9:
            harmonic = -(self.amplitude / self.omega) * (
                np.cos(self.omega * t1 + self.phase) - np.cos(self.omega * t0 + self.phase)
            )
        else:
            harmonic = self.amplitude * np.sin(self.phase) * (t1 - t0)
        linear = (self.mu_0 + self.amplitude) * (t1 - t0)
        drift = (self.trend / (2.0 * max(horizon, 1e-9))) * (t1 * t1 - t0 * t0)
        return float(max(linear + harmonic + drift, 0.0))

    def sample(
        self,
        horizon: float,
        rng: np.random.Generator,
        max_events: int = 5000,
    ) -> EventStream:
        upper_bound = self.mu_0 + 2.0 * self.amplitude + max(0.0, self.trend)
        upper_bound = max(upper_bound, 1e-6)

        t = 0.0
        t_last = 0.0
        timestamps: List[float] = []
        marks: List[int] = []
        compensators: List[float] = []
        intensities: List[float] = []

        while t < horizon and len(timestamps) < max_events:
            dt_prop = float(rng.exponential(1.0 / upper_bound))
            t += dt_prop
            if t > horizon:
                break
            lam = self._intensity(t, horizon)
            if rng.uniform(0.0, 1.0) * upper_bound <= lam:
                mark = int(rng.choice(self.num_marks, p=self.mark_probs))
                comp = self._cumulative_integral(t_last, t, horizon)
                timestamps.append(t)
                marks.append(mark)
                compensators.append(comp)
                intensities.append(lam)
                t_last = t

        return self._package_stream(timestamps, marks, compensators, intensities, horizon)


class RenewalProcess(BasePointProcess):
    """
    Parametric Renewal Process with Weibull, LogNormal, or Gamma inter-event times
    and optional Markovian mark transitions.
    """

    family_name = "renewal"

    def __init__(
        self,
        dist_type: str,
        shape: float,
        scale: float,
        mark_transition: np.ndarray,
        time_scale: float = 1.0,
    ):
        num_marks = mark_transition.shape[0]
        super().__init__(num_marks=num_marks, time_scale=time_scale)
        self.dist_type = dist_type
        self.shape = float(shape)
        self.scale = float(scale)
        self.mark_transition = np.asarray(mark_transition, dtype=np.float64)

    def get_metadata(self) -> Dict[str, object]:
        return {
            "dist_type": self.dist_type,
            "shape": self.shape,
            "scale": self.scale,
        }

    def _sample_gap_and_stats(self, rng: np.random.Generator) -> Tuple[float, float, float]:
        if self.dist_type == "weibull":
            dt = float(self.scale * rng.weibull(self.shape))
            dt = max(dt, 1e-10)
            comp = (dt / self.scale) ** self.shape
            hazard = (self.shape / self.scale) * ((dt / self.scale) ** (self.shape - 1.0))
        elif self.dist_type == "gamma":
            dt = float(rng.gamma(self.shape, self.scale))
            dt = max(dt, 1e-10)
            sf = float(stats.gamma.sf(dt, a=self.shape, scale=self.scale))
            pdf = float(stats.gamma.pdf(dt, a=self.shape, scale=self.scale))
            sf = max(sf, 1e-300)
            comp = float(-np.log(sf))
            hazard = pdf / sf
        elif self.dist_type == "lognormal":
            dt = float(rng.lognormal(mean=np.log(self.scale), sigma=self.shape))
            dt = max(dt, 1e-10)
            sf = float(stats.lognorm.sf(dt, s=self.shape, scale=self.scale))
            pdf = float(stats.lognorm.pdf(dt, s=self.shape, scale=self.scale))
            sf = max(sf, 1e-300)
            comp = float(-np.log(sf))
            hazard = pdf / sf
        else:
            raise ValueError(f"Unsupported renewal distribution: {self.dist_type}")
        return dt, comp, hazard

    def sample(
        self,
        horizon: float,
        rng: np.random.Generator,
        max_events: int = 5000,
    ) -> EventStream:
        t = 0.0
        curr_mark = int(rng.integers(0, self.num_marks))
        timestamps: List[float] = []
        marks: List[int] = []
        compensators: List[float] = []
        intensities: List[float] = []

        while len(timestamps) < max_events:
            dt, comp, hazard = self._sample_gap_and_stats(rng)
            if t + dt > horizon:
                break
            t += dt
            curr_mark = int(rng.choice(self.num_marks, p=self.mark_transition[curr_mark]))
            timestamps.append(t)
            marks.append(curr_mark)
            compensators.append(comp)
            intensities.append(hazard)

        return self._package_stream(timestamps, marks, compensators, intensities, horizon)


class SelfCorrectingProcess(BasePointProcess):
    """
    Isham-Westcott Self-Correcting (inhibitory) Point Process:
        lambda(t) = exp(mu * t - sum_{t_i < t} alpha_{k_i})
    Sampled exactly via analytical inversion of the conditional compensator.
    """

    family_name = "self_correcting"

    def __init__(
        self,
        mu: float,
        alpha: np.ndarray,
        mark_probs: np.ndarray,
        time_scale: float = 1.0,
    ):
        super().__init__(num_marks=len(mark_probs), time_scale=time_scale)
        self.mu = float(mu)
        self.alpha = np.asarray(alpha, dtype=np.float64)
        self.mark_probs = np.asarray(mark_probs, dtype=np.float64)
        self.mark_probs /= np.sum(self.mark_probs)

    def get_metadata(self) -> Dict[str, object]:
        return {
            "mu": self.mu,
            "alpha_mean": float(np.mean(self.alpha)),
        }

    def sample(
        self,
        horizon: float,
        rng: np.random.Generator,
        max_events: int = 5000,
    ) -> EventStream:
        t = 0.0
        log_lam_base = 0.0  # log lambda(t_i^+) after last inhibition
        timestamps: List[float] = []
        marks: List[int] = []
        compensators: List[float] = []
        intensities: List[float] = []

        while t < horizon and len(timestamps) < max_events:
            z = float(rng.exponential(1.0))
            lam_start = np.exp(np.clip(log_lam_base, -30.0, 30.0))
            # Exact inverse compensator: (lam_start / mu) * (exp(mu * dt) - 1) = z
            arg = 1.0 + (self.mu * z) / lam_start
            dt = float(np.log(arg) / self.mu)
            if t + dt > horizon:
                break

            t += dt
            lam_at_event = float(np.exp(np.clip(log_lam_base + self.mu * dt, -30.0, 30.0)))
            mark = int(rng.choice(self.num_marks, p=self.mark_probs))

            timestamps.append(t)
            marks.append(mark)
            compensators.append(z)
            intensities.append(lam_at_event)

            # Multiplicative inhibition upon spike
            log_lam_base = log_lam_base + self.mu * dt - self.alpha[mark]

        return self._package_stream(timestamps, marks, compensators, intensities, horizon)


class RefractoryNeuronProcess(BasePointProcess):
    """
    Multi-Neuron Spiking Process with per-neuron absolute refractory dead-time
    and exponential membrane recovery:
        lambda_k(t) = lam0_k * 1(dt_k > tau_abs_k) * (1 - exp(-(dt_k - tau_abs_k) / tau_rec_k))
    """

    family_name = "refractory_neuron"

    def __init__(
        self,
        lam_base: np.ndarray,
        tau_abs: np.ndarray,
        tau_rec: np.ndarray,
        time_scale: float = 1.0,
    ):
        num_marks = len(lam_base)
        super().__init__(num_marks=num_marks, time_scale=time_scale)
        self.lam_base = np.asarray(lam_base, dtype=np.float64)
        self.tau_abs = np.asarray(tau_abs, dtype=np.float64)
        self.tau_rec = np.asarray(tau_rec, dtype=np.float64)

    def get_metadata(self) -> Dict[str, object]:
        return {
            "lam_base_mean": float(np.mean(self.lam_base)),
            "tau_abs_mean": float(np.mean(self.tau_abs)),
            "tau_rec_mean": float(np.mean(self.tau_rec)),
        }

    def _eval_vec(self, gaps: np.ndarray) -> np.ndarray:
        active = gaps > self.tau_abs
        u = np.maximum(gaps - self.tau_abs, 0.0)
        return np.where(active, self.lam_base * (1.0 - np.exp(-u / self.tau_rec)), 0.0)

    def _cum_anti_deriv(self, gaps: np.ndarray) -> float:
        active = gaps > self.tau_abs
        u = np.maximum(gaps - self.tau_abs, 0.0)
        per_k = np.where(
            active,
            self.lam_base * (u - self.tau_rec * (1.0 - np.exp(-u / self.tau_rec))),
            0.0,
        )
        return float(np.sum(per_k))

    def sample(
        self,
        horizon: float,
        rng: np.random.Generator,
        max_events: int = 5000,
    ) -> EventStream:
        K = self.num_marks
        # Initialize neurons as rested far in the past so t=0 can spike
        last_spike = np.full(K, -10.0 * (self.tau_abs + self.tau_rec), dtype=np.float64)
        upper_bound = float(np.sum(self.lam_base))

        t = 0.0
        t_last = 0.0
        timestamps: List[float] = []
        marks: List[int] = []
        compensators: List[float] = []
        intensities: List[float] = []

        while t < horizon and len(timestamps) < max_events:
            dt_prop = float(rng.exponential(1.0 / upper_bound))
            t += dt_prop
            if t > horizon:
                break

            lam_vec = self._eval_vec(t - last_spike)
            total_lam = float(np.sum(lam_vec))
            if rng.uniform(0.0, 1.0) * upper_bound <= total_lam:
                mark = int(rng.choice(K, p=lam_vec / total_lam))
                comp = self._cum_anti_deriv(t - last_spike) - self._cum_anti_deriv(t_last - last_spike)

                timestamps.append(t)
                marks.append(mark)
                compensators.append(comp)
                intensities.append(total_lam)

                last_spike[mark] = t
                t_last = t

        return self._package_stream(timestamps, marks, compensators, intensities, horizon)


class RegimeSwitchingProcess(BasePointProcess):
    """
    Continuous-Time Markov-Modulated Point Process (MMPP / Regime-Switching Mixture):
    A latent Markov chain jumps between R regimes at exponential rates Q,
    where each regime governs distinct baseline + harmonic intensities across K marks.
    """

    family_name = "regime_switching"

    def __init__(
        self,
        regime_rates: np.ndarray,      # Shape (R, K)
        transition_matrix: np.ndarray, # Off-diagonal rates (R, R)
        time_scale: float = 1.0,
    ):
        num_regimes, num_marks = regime_rates.shape
        super().__init__(num_marks=num_marks, time_scale=time_scale)
        self.num_regimes = num_regimes
        self.regime_rates = np.asarray(regime_rates, dtype=np.float64)
        self.transition_matrix = np.asarray(transition_matrix, dtype=np.float64).copy()
        np.fill_diagonal(self.transition_matrix, 0.0)

    def get_metadata(self) -> Dict[str, object]:
        return {
            "num_regimes": self.num_regimes,
            "rate_totals": [float(x) for x in np.sum(self.regime_rates, axis=1)],
        }

    def sample(
        self,
        horizon: float,
        rng: np.random.Generator,
        max_events: int = 5000,
    ) -> EventStream:
        R, K = self.regime_rates.shape
        total_rate_per_regime = np.sum(self.regime_rates, axis=1)
        exit_rates = np.sum(self.transition_matrix, axis=1)

        # Simulate continuous-time competing Poisson clocks: next event vs next regime switch
        t = 0.0
        curr_regime = int(rng.integers(0, R))
        accum_comp = 0.0

        timestamps: List[float] = []
        marks: List[int] = []
        compensators: List[float] = []
        intensities: List[float] = []

        while t < horizon and len(timestamps) < max_events:
            ev_rate = float(total_rate_per_regime[curr_regime])
            sw_rate = float(exit_rates[curr_regime])
            comb_rate = ev_rate + sw_rate
            if comb_rate <= 1e-12:
                break

            dt_step = float(rng.exponential(1.0 / comb_rate))
            if t + dt_step > horizon:
                break

            # Integrated hazard accumulated during dt_step in curr_regime
            accum_comp += ev_rate * dt_step
            t += dt_step

            # Decide whether transition or event happened
            if rng.uniform(0.0, 1.0) * comb_rate < ev_rate:
                probs = self.regime_rates[curr_regime] / ev_rate
                mark = int(rng.choice(K, p=probs))
                timestamps.append(t)
                marks.append(mark)
                compensators.append(accum_comp)
                intensities.append(ev_rate)
                accum_comp = 0.0
            else:
                sw_probs = self.transition_matrix[curr_regime] / sw_rate
                curr_regime = int(rng.choice(R, p=sw_probs))

        return self._package_stream(timestamps, marks, compensators, intensities, horizon)
