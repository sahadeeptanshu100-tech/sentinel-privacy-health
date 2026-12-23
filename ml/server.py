"""
The aggregator. Deliberately dumb: it holds a weight vector and an arithmetic
mean, and it is designed so that compromising it leaks nothing useful.

Two separate aggregation paths, with two separate privacy budgets:

  1. Model path   -- FedAvg over DP-noised weight deltas (eps_model).
  2. Signal path  -- the public outbreak map, built from one randomised bit per
                     device per day (eps_signal). Randomised response, debiased
                     at the zone level, with small-zone suppression on top.

Keeping them separate matters: the map needs a fresh bit every day, while the
model only updates on federated rounds, so composing them under one budget would
either starve the map or over-spend on the model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .client import ClientUpdate


# ---------------------------------------------------------------------------
# 1. Model path
# ---------------------------------------------------------------------------

@dataclass
class RoundStats:
    round: int
    n_clients: int
    total_examples: int
    payload_bytes_up: int
    payload_bytes_down: int
    mean_pre_clip_norm: float
    mean_train_loss: float


class FedAvgServer:
    """W_{t+1} = W_t + sum_k (n_k / N) * delta_k   (McMahan et al., 2017)

    Aggregating *deltas* rather than absolute weights is what makes the DP
    accounting work: the sensitivity we clip is the contribution of one client,
    not the magnitude of the model."""

    def __init__(self, init_flat: np.ndarray, server_lr: float = 1.0):
        self.global_flat = init_flat.astype(np.float32).copy()
        self.server_lr = server_lr
        self.history: list[RoundStats] = []

    def broadcast_bytes(self, n_clients: int, fp16: bool = True) -> int:
        return self.global_flat.size * (2 if fp16 else 4) * n_clients

    def aggregate(self, updates: list[ClientUpdate], round_idx: int) -> RoundStats:
        if not updates:
            raise ValueError("federated round produced no updates")
        n = np.array([u.n_examples for u in updates], dtype=np.float64)
        w = n / n.sum()
        stacked = np.stack([u.dequantised() for u in updates])
        agg = (w[:, None] * stacked).sum(0)
        self.global_flat = (self.global_flat + self.server_lr * agg).astype(np.float32)

        stats = RoundStats(
            round=round_idx,
            n_clients=len(updates),
            total_examples=int(n.sum()),
            payload_bytes_up=sum(u.payload_bytes for u in updates),
            payload_bytes_down=self.broadcast_bytes(len(updates)),
            mean_pre_clip_norm=float(np.mean([u.pre_clip_norm for u in updates])),
            mean_train_loss=float(np.mean([u.train_loss for u in updates])),
        )
        self.history.append(stats)
        return stats


# ---------------------------------------------------------------------------
# 2. Signal path -- the public outbreak map
# ---------------------------------------------------------------------------

@dataclass
class RandomisedResponse:
    """Local DP for a single bit (Warner 1965), with unbiased debiasing.

    Each device reports its true anomaly flag with probability p = e^eps/(1+e^eps)
    and the opposite bit otherwise. A single report is plausibly deniable, and no
    trust in the server is required at any point.
    """

    epsilon: float = 2.0

    @property
    def p(self) -> float:
        e = math.exp(self.epsilon)
        return e / (1 + e)

    def randomise(self, bit: bool, rng: np.random.Generator) -> bool:
        return bool(bit) if rng.random() < self.p else (not bool(bit))

    def debias(self, observed_positives: int, n: int) -> float:
        """E[observed] = n*(q + (p-q)*true_rate); invert it."""
        if n == 0:
            return 0.0
        p, q = self.p, 1 - self.p
        return float((observed_positives / n - q) / (p - q))

    def stderr(self, n: int) -> float:
        """Standard error of the debiased rate -- the number that tells a public
        health officer whether a zone's rise is real or is noise."""
        if n == 0:
            return float("inf")
        p = self.p
        return float(math.sqrt(p * (1 - p)) / ((2 * p - 1) * math.sqrt(n)))


@dataclass
class ZoneEstimate:
    zone: str
    n_reports: int
    raw_positive_reports: int
    estimated_rate: float
    stderr: float
    suppressed: bool
    baseline_rate: float = 0.0

    @property
    def z_score(self) -> float:
        if self.stderr == 0 or not math.isfinite(self.stderr):
            return 0.0
        return (self.estimated_rate - self.baseline_rate) / self.stderr

    @property
    def risk_level(self) -> str:
        if self.suppressed:
            return "insufficient-data"
        z = self.z_score
        if z >= 3.0:
            return "elevated"
        if z >= 1.5:
            return "watch"
        return "baseline"


class SignalAggregator:
    """Turns randomised bits into a map, and refuses to draw a zone it cannot
    describe without exposing individuals."""

    def __init__(self, epsilon: float = 2.0, min_reports: int = 25):
        self.rr = RandomisedResponse(epsilon)
        self.min_reports = min_reports
        self.baseline: dict[str, float] = {}
        self._history: dict[str, list[float]] = field(default_factory=dict)
        self._history = {}

    def ingest(self, reports: list[tuple[str, bool]]) -> dict[str, ZoneEstimate]:
        """reports: (zone, randomised_bit) pairs. The server sees nothing else --
        no device id, no timestamp finer than the day, no coordinates."""
        zones: dict[str, list[bool]] = {}
        for z, b in reports:
            zones.setdefault(z, []).append(b)

        out = {}
        for z, bits in zones.items():
            n = len(bits)
            pos = int(sum(bits))
            suppressed = n < self.min_reports
            rate = 0.0 if suppressed else max(0.0, self.rr.debias(pos, n))
            est = ZoneEstimate(
                zone=z,
                n_reports=n,
                raw_positive_reports=pos,
                estimated_rate=rate,
                stderr=self.rr.stderr(n),
                suppressed=suppressed,
                baseline_rate=self.baseline.get(z, 0.0),
            )
            out[z] = est
            if not suppressed:
                self._history.setdefault(z, []).append(rate)
        return out

    def update_baseline(self, window: int = 14) -> None:
        """Rolling baseline so 'elevated' means elevated *for this zone*, not
        elevated relative to some national average."""
        for z, hist in self._history.items():
            ref = hist[-window - 1 : -1] if len(hist) > 1 else hist
            self.baseline[z] = float(np.median(ref)) if ref else 0.0
