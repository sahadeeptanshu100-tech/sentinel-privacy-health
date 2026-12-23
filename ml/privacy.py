"""
Differential privacy for the federated round.

Threat model
------------
The unit of privacy is *one user's entire contribution* (user-level DP), not one
training example. That is the right granularity here: an adversary who learns
"user 4207 contributed a fever-shaped update" has already learned the sensitive
fact, even if they cannot pin down which day.

Two deployment modes are implemented, because they defend against different
adversaries and have very different utility costs:

  local        Each client's transmitted update is (eps, delta)-DP on its own.
               Protects against the aggregation server itself and against anyone
               who intercepts a single WebSocket frame. Most noise, worst utility.
               This is the mode the project brief describes.

  distributed  Each of the m clients sampled in a round adds 1/sqrt(m) of the
               noise, so the *sum* the server aggregates carries exactly the
               noise that central DP-FedAvg would have added. Needs secure
               aggregation (or a trusted shuffler) so no individual update is
               ever readable. Same central guarantee, ~sqrt(m) less noise per
               client -- included so the accuracy cost of the stronger local
               model is measurable rather than assumed.

Accounting
----------
Renyi DP (Mironov 2017) with the Sampled Gaussian Mechanism bound from Mironov,
Talwar & Zhang (2019), composed over rounds, then converted to (eps, delta) with
the tightened conversion of Canonne, Kamath & Steinke (2020). The textbook
sigma = S*sqrt(2 ln(1.25/delta))/eps formula is implemented too, but only as a
single-release reference point -- it is far too loose to compose over 60 rounds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from scipy.special import gammaln, logsumexp

# Renyi orders searched during conversion. Fractional orders help at small eps.
DEFAULT_ORDERS = tuple(
    [1 + x / 10.0 for x in range(1, 100)] + list(range(11, 64)) + [128, 256, 512]
)


# ---------------------------------------------------------------------------
# Renyi DP of the Sampled Gaussian Mechanism
# ---------------------------------------------------------------------------

def _log_binom(n: int, k: int) -> float:
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)


@lru_cache(maxsize=100_000)
def _rdp_sgm_integer(q: float, sigma: float, alpha: int) -> float:
    """RDP epsilon at integer order alpha for the Sampled Gaussian Mechanism.

    Binomial expansion bound (Mironov, Talwar & Zhang 2019, Sec. 3):
        eps(a) <= 1/(a-1) * log sum_k C(a,k) (1-q)^(a-k) q^k exp(k(k-1)/(2 sigma^2))
    Evaluated in log space; the k(k-1)/(2 sigma^2) term overflows quickly otherwise.
    """
    terms = [
        _log_binom(alpha, k)
        + (alpha - k) * math.log1p(-q)
        + k * math.log(q)
        + (k * (k - 1)) / (2 * sigma**2)
        for k in range(alpha + 1)
    ]
    return float(logsumexp(terms) / (alpha - 1))


def rdp_sgm(q: float, sigma: float, alpha: float) -> float:
    """RDP at (possibly fractional) order alpha. Fractional orders are bounded by
    the next integer order, which is valid because RDP is monotone in alpha
    after scaling by (alpha - 1)."""
    if q <= 0:
        return 0.0
    if q >= 1.0:
        return alpha / (2 * sigma**2)  # un-subsampled Gaussian mechanism
    if float(alpha).is_integer():
        return _rdp_sgm_integer(q, sigma, int(alpha))
    lo, hi = math.floor(alpha), math.ceil(alpha)
    e_lo = _rdp_sgm_integer(q, sigma, int(lo)) if lo > 1 else 0.0
    e_hi = _rdp_sgm_integer(q, sigma, int(hi))
    w = alpha - lo
    return (1 - w) * e_lo + w * e_hi


def rdp_to_dp(rdp: float, alpha: float, delta: float) -> float:
    """Canonne-Kamath-Steinke (2020) conversion; tighter than the classic
    eps = rdp + log(1/delta)/(alpha-1)."""
    if alpha <= 1:
        return float("inf")
    return (
        rdp
        + math.log1p(-1.0 / alpha)
        - (math.log(delta) + math.log(alpha)) / (alpha - 1)
    )


@lru_cache(maxsize=100_000)
def epsilon_of(q: float, sigma: float, rounds: int, delta: float) -> float:
    """Total (eps, delta) spent after `rounds` compositions."""
    best = float("inf")
    for a in DEFAULT_ORDERS:
        e = rdp_to_dp(rounds * rdp_sgm(q, sigma, a), a, delta)
        best = min(best, e)
    return best


@lru_cache(maxsize=10_000)
def sigma_for_epsilon(
    target_eps: float, q: float, rounds: int, delta: float,
    lo: float = 0.05, hi: float = 5000.0, tol: float = 1e-4,
) -> float:
    """Smallest noise multiplier meeting the budget. epsilon_of is monotone
    decreasing in sigma, so a plain bisection is exact enough."""
    if not math.isfinite(target_eps):
        return 0.0
    if epsilon_of(q, hi, rounds, delta) > target_eps:
        raise ValueError(f"eps={target_eps} unreachable even at sigma={hi}")
    while hi - lo > tol:
        mid = (lo + hi) / 2
        if epsilon_of(q, mid, rounds, delta) > target_eps:
            lo = mid
        else:
            hi = mid
    return hi


def sigma_classic(target_eps: float, delta: float) -> float:
    """Textbook single-release Gaussian mechanism. Reference only."""
    if target_eps >= 1.0:
        # the sqrt(2 ln(1.25/delta)) form is only valid for eps < 1
        return math.sqrt(2 * math.log(1.25 / delta)) / target_eps
    return math.sqrt(2 * math.log(1.25 / delta)) / target_eps


# ---------------------------------------------------------------------------
# Mechanism applied to a client update
# ---------------------------------------------------------------------------

@dataclass
class DPConfig:
    epsilon: float = 1.0          # float('inf') disables noise
    delta: float = 1e-5
    clip_norm: float = 0.5        # L2 sensitivity S of one client's update
    mode: str = "local"           # 'local' | 'distributed' | 'off'
    rounds: int = 60
    sample_rate: float = 0.25     # fraction of clients per round (q)
    _sigma: float | None = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        if self.mode not in ("local", "distributed", "off"):
            raise ValueError(self.mode)

    @property
    def noise_multiplier(self) -> float:
        # Calibration is a bisection over ~150 Renyi orders; it is called once
        # per client per round, so memoising it is the difference between a
        # 40-second run and a 5-minute one.
        if self._sigma is None:
            object.__setattr__(self, "_sigma", self._calibrate())
        return self._sigma

    def _calibrate(self) -> float:
        """sigma such that noise ~ N(0, (sigma * clip_norm)^2) per coordinate."""
        if self.mode == "off" or not math.isfinite(self.epsilon):
            return 0.0
        if self.mode == "local":
            # every transmitted message must stand on its own -> q = 1, and a
            # client expects to be sampled rounds * q times.
            participations = max(1, round(self.rounds * self.sample_rate))
            return sigma_for_epsilon(self.epsilon, 1.0, participations, self.delta)
        return sigma_for_epsilon(self.epsilon, self.sample_rate, self.rounds, self.delta)

    def accounted_epsilon(self) -> float:
        s = self.noise_multiplier
        if s == 0.0:
            return float("inf")
        if self.mode == "local":
            return epsilon_of(1.0, s, max(1, round(self.rounds * self.sample_rate)), self.delta)
        return epsilon_of(self.sample_rate, s, self.rounds, self.delta)


def clip_update(delta_w: np.ndarray, clip_norm: float) -> tuple[np.ndarray, float]:
    """Project the update onto the L2 ball of radius `clip_norm`. This is what
    actually bounds the sensitivity -- without it the noise calibration is a
    statement about nothing."""
    norm = float(np.linalg.norm(delta_w))
    if norm > clip_norm:
        delta_w = delta_w * (clip_norm / norm)
    return delta_w, norm


def privatise(
    delta_w: np.ndarray, cfg: DPConfig, n_selected: int, rng: np.random.Generator
) -> tuple[np.ndarray, float]:
    """Clip, then add the client's share of Gaussian noise. Runs on the device,
    before anything touches the network."""
    clipped, pre_norm = clip_update(delta_w, cfg.clip_norm)
    sigma = cfg.noise_multiplier
    if sigma > 0:
        scale = sigma * cfg.clip_norm
        if cfg.mode == "distributed":
            scale /= math.sqrt(max(1, n_selected))
        clipped = clipped + rng.normal(0, scale, size=clipped.shape)
    return clipped.astype(np.float32), pre_norm


if __name__ == "__main__":
    print(f"{'mode':<12}{'eps':>6}{'sigma':>10}{'checked eps':>14}")
    for mode in ("local", "distributed"):
        for eps in (0.1, 0.5, 1.0, 2.0, 5.0, 10.0):
            c = DPConfig(epsilon=eps, mode=mode, rounds=60, sample_rate=0.25)
            print(f"{mode:<12}{eps:>6}{c.noise_multiplier:>10.3f}{c.accounted_epsilon():>14.4f}")
    print("\nclassic single-release sigma at eps=1.0, delta=1e-5:",
          round(sigma_classic(1.0, 1e-5), 3))
