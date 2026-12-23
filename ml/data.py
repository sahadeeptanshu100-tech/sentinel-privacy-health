"""
Synthetic cohort generator for federated, on-device health anomaly detection.

Design constraints this module respects:
  * Data is *never* pooled in the real system. This generator exists only to
    simulate what would live inside each browser's IndexedDB, so that we can
    benchmark the federated protocol offline.
  * Clients are non-IID and unbalanced (McMahan et al., 2017, Sec. 1): every
    user has their own physiological baseline, their own logging habits, and a
    different number of logged days.
  * Illness onsets are driven by a zone-level epidemic curve, so the aggregated
    anomaly signal has real spatial-temporal structure for the dashboard.

Feature vector (F = 6), one row per day:
    0 resting_hr        bpm
    1 sleep_hours       h
    2 temp_c            deg C
    3 cough_count       events/day
    4 sore_throat       0-3 self-report
    5 fatigue           0-3 self-report
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FEATURE_NAMES = [
    "resting_hr",
    "sleep_hours",
    "temp_c",
    "cough_count",
    "sore_throat",
    "fatigue",
]
N_FEATURES = len(FEATURE_NAMES)
WINDOW = 14  # days per training/inference window
CALIBRATION_DAYS = 21  # assumed-healthy warm-up used for on-device normalisation

# Minimum standard deviation per feature, in the feature's own physical units.
# Without this floor a user whose calibration period contains zero sore-throat
# reports gets sd ~ 0, and their first mild symptom becomes a z-score in the
# thousands -- which destabilises training and, worse, makes that one user's
# update dominate the federated average.
SD_FLOOR = np.array([1.0, 0.25, 0.05, 0.5, 0.4, 0.4])
CLIP_Z = 8.0  # winsorise on device; caps the influence of any single day


@dataclass
class ClientData:
    """Everything that would sit in one browser's IndexedDB."""

    client_id: int
    zone: str
    raw: np.ndarray  # (days, F) raw daily logs
    ill_day: np.ndarray  # (days,) bool, ground truth, never available on device
    unwell: np.ndarray = None  # (days,) noisy self-report: "I feel unwell today"
    confounded: np.ndarray = None  # (days,) bool, ground truth for analysis only
    mu: np.ndarray = field(default=None, repr=False)  # (F,) on-device normaliser
    sd: np.ndarray = field(default=None, repr=False)

    # ---- windowing ------------------------------------------------------
    def normalised(self) -> np.ndarray:
        return np.clip((self.raw - self.mu) / self.sd, -CLIP_Z, CLIP_Z)

    def windows(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (X, y) where X is (n, F, WINDOW) and y flags the *last* day ill."""
        z = self.normalised()
        n = len(z) - WINDOW + 1
        if n <= 0:
            return np.zeros((0, N_FEATURES, WINDOW), np.float32), np.zeros(0, bool)
        idx = np.arange(n)[:, None] + np.arange(WINDOW)[None, :]
        x = z[idx].transpose(0, 2, 1).astype(np.float32)  # (n, F, W)
        y = self.ill_day[idx[:, -1]]
        return x, y

    def training_windows(self) -> np.ndarray:
        """Windows the device believes are healthy -> the local training set.

        The device has no labels. Its proxy is the user's own answer to "do you
        feel unwell today?", which is how symptom-tracking apps actually work.
        The proxy is noisy in both directions, so some pre-symptomatic days leak
        into training exactly as they would in the field.

        Crucially this proxy does NOT exclude confounder days -- hard workouts,
        short-sleep nights, allergy flare-ups. Those are part of the user's
        normal life, so they belong in the training set, and learning them is
        precisely what separates a model from a magnitude threshold.
        """
        x, _ = self.windows()
        if len(x) == 0:
            return x
        return x[~self.unwell[WINDOW - 1 :]]


def _epidemic_curve(days: int, peak: int, width: float, height: float) -> np.ndarray:
    """Gaussian-shaped incidence bump: daily probability of a new infection."""
    t = np.arange(days)
    return height * np.exp(-0.5 * ((t - peak) / width) ** 2)


def _bump(length: int, peak_at: float, width: float) -> np.ndarray:
    t = np.linspace(0, 1, length)
    b = np.exp(-((t - peak_at) ** 2) / width)
    return b / (b.max() + 1e-9)


def _illness_profile(length: int, severity: float, rng: np.random.Generator) -> np.ndarray:
    """(length, F) illness trajectory with *staggered* per-system onset.

    The detectable structure here is temporal ordering, not amplitude:
    cardiovascular load (resting HR) and sleep disruption lead by 1-2 days,
    thermal and respiratory symptoms follow, fatigue resolves last. A detector
    that only sums magnitude cannot see this ordering; it is the thing a
    sequence model has to learn.
    """
    prof = np.zeros((length, N_FEATURES))
    prof[:, 0] = _bump(length, 0.18, 0.05) * severity * rng.uniform(5, 11)
    prof[:, 1] = -_bump(length, 0.22, 0.06) * severity * rng.uniform(0.6, 1.6)
    prof[:, 2] = _bump(length, 0.42, 0.05) * severity * rng.uniform(0.3, 1.1)
    prof[:, 3] = _bump(length, 0.50, 0.09) * severity * rng.uniform(3, 12)
    prof[:, 4] = _bump(length, 0.40, 0.07) * severity * rng.uniform(0.8, 2.0)
    prof[:, 5] = _bump(length, 0.62, 0.14) * severity * rng.uniform(0.8, 2.0)
    return prof


# ---------------------------------------------------------------------------
# Confounders: high-magnitude days that are NOT illness.
#
# These are the reason the task needs a model. Each produces a large excursion
# in z-space, so a magnitude threshold fires on it, but each has a distinct
# *shape* -- which features move, in which direction, together -- and they recur
# often enough to sit inside the training set. A model that learns the user's
# normal covariance structure absorbs them; a magnitude detector reports them
# as outbreaks.
# ---------------------------------------------------------------------------

def _workout_profile(rng: np.random.Generator) -> np.ndarray:
    """Hard training session. HR up and fatigue up -- but sleep is GOOD, and
    there is no thermal or respiratory component at all."""
    p = np.zeros((2, N_FEATURES))
    p[0, 0] = rng.uniform(6, 13)
    p[0, 1] = rng.uniform(0.1, 0.7)
    p[0, 5] = rng.uniform(1.0, 2.0)
    p[1, 0] = rng.uniform(2, 5)
    p[1, 5] = rng.uniform(0.0, 1.0)
    return p


def _short_sleep_profile(rng: np.random.Generator) -> np.ndarray:
    """Late night / travel / deadline. Sleep collapses and fatigue spikes with a
    mild HR rise -- but nothing respiratory and no fever."""
    p = np.zeros((2, N_FEATURES))
    p[0, 1] = -rng.uniform(2.0, 4.0)
    p[0, 0] = rng.uniform(2, 6)
    p[0, 5] = rng.uniform(1.0, 3.0)
    p[1, 1] = rng.uniform(0.2, 1.0)
    p[1, 5] = rng.uniform(0.0, 1.0)
    return p


def _allergy_profile(length: int, rng: np.random.Generator) -> np.ndarray:
    """Seasonal allergy. Cough and throat climb into illness territory with NO
    temperature rise and NO cardiovascular signature -- the single most useful
    discriminator in the dataset, and one that requires looking at feature
    relationships rather than totals."""
    b = _bump(length, 0.5, 0.25)
    p = np.zeros((length, N_FEATURES))
    p[:, 3] = b * rng.uniform(5, 16)
    p[:, 4] = b * rng.uniform(1.0, 2.2)
    p[:, 5] = b * rng.uniform(0.2, 0.8)
    return p


def make_client(
    client_id: int,
    zone: str,
    days: int,
    incidence: np.ndarray,
    rng: np.random.Generator,
) -> ClientData:
    # --- personal baseline: this is what makes the federation non-IID -----
    base = np.array(
        [
            rng.normal(62, 7.5),    # resting HR
            rng.normal(7.2, 0.9),   # sleep
            rng.normal(36.7, 0.16), # temp
            rng.gamma(1.5, 0.6),    # habitual cough
            0.0,
            rng.uniform(0, 0.4),    # habitual fatigue
        ]
    )
    scale = np.array(
        [rng.uniform(1.5, 4.0), rng.uniform(0.5, 1.2), rng.uniform(0.05, 0.14),
         rng.uniform(0.3, 1.2), 0.15, 0.3]
    )

    x = np.repeat(base[None, :], days, axis=0)
    x += rng.normal(0, 1, (days, N_FEATURES)) * scale
    # weekly rhythm: people sleep longer at weekends, HR dips
    dow = np.arange(days) % 7
    weekend = np.isin(dow, [5, 6]).astype(float)
    x[:, 1] += weekend * rng.uniform(0.3, 1.1)
    x[:, 0] -= weekend * rng.uniform(0.0, 1.2)
    # slow personal drift (fitness, season)
    x += np.linspace(0, 1, days)[:, None] * rng.normal(0, [1.5, 0.3, 0.05, 0.3, 0, 0.1])

    ill = np.zeros(days, bool)
    confounded = np.zeros(days, bool)

    # --- confounders first: these are part of normal life -------------------
    # Frequency matters as much as shape. A workout every few days is something
    # the model sees dozens of times in training; an illness it may see twice.
    workout_rate = rng.uniform(0.10, 0.30)
    shortsleep_rate = rng.uniform(0.05, 0.16)
    for d in range(2, days - 2):
        if rng.random() < workout_rate:
            x[d : d + 2] += _workout_profile(rng)
            confounded[d : d + 2] = True
        elif rng.random() < shortsleep_rate:
            x[d : d + 2] += _short_sleep_profile(rng)
            confounded[d : d + 2] = True

    for _ in range(int(rng.integers(0, 3))):
        length = int(rng.integers(6, 14))
        start = int(rng.integers(CALIBRATION_DAYS, max(CALIBRATION_DAYS + 1, days - length)))
        end = min(days, start + length)
        x[start:end] += _allergy_profile(length, rng)[: end - start]
        confounded[start:end] = True

    # --- illness ------------------------------------------------------------
    susceptibility = rng.uniform(0.5, 1.6)
    d = CALIBRATION_DAYS
    while d < days:
        if rng.random() < incidence[d] * susceptibility:
            length = int(rng.integers(6, 11))
            severity = rng.uniform(0.5, 1.4)
            end = min(days, d + length)
            x[d:end] += _illness_profile(length, severity, rng)[: end - d]
            ill[d:end] = True
            d = end + int(rng.integers(14, 40))
        else:
            d += 1

    # physiological floors / integer counts
    x[:, 1] = np.clip(x[:, 1], 2.5, 12)
    x[:, 3] = np.clip(np.round(x[:, 3]), 0, None)
    x[:, 4] = np.clip(np.round(x[:, 4]), 0, 3)
    x[:, 5] = np.clip(np.round(x[:, 5]), 0, 3)

    # Noisy self-report. Users under-report (they push through mild days) and
    # occasionally over-report (a rough night feels like getting sick).
    unwell = np.zeros(days, bool)
    report_p = rng.uniform(0.55, 0.85)
    unwell[ill] = rng.random(int(ill.sum())) < report_p
    unwell |= (~ill) & confounded & (rng.random(days) < 0.06)

    c = ClientData(client_id=client_id, zone=zone, raw=x, ill_day=ill,
                   unwell=unwell, confounded=confounded)
    # On-device normalisation: computed from the local calibration window only.
    # These statistics never leave the browser.
    c.mu = x[:CALIBRATION_DAYS].mean(0)
    c.sd = np.maximum(x[:CALIBRATION_DAYS].std(0), SD_FLOOR)
    return c


def make_cohort(
    n_clients: int = 120,
    days: int = 160,
    n_zones: int = 6,
    outbreak_zones: tuple[int, ...] = (0, 1),
    seed: int = 7,
) -> list[ClientData]:
    """Build a federation. Outbreak zones get a sharp incidence spike; the rest
    get low background transmission."""
    rng = np.random.default_rng(seed)
    zones = [f"ZONE-{i:02d}" for i in range(n_zones)]
    curves = {}
    for i, z in enumerate(zones):
        if i in outbreak_zones:
            curves[z] = _epidemic_curve(days, peak=int(days * 0.62), width=days * 0.07,
                                        height=0.085) + 0.003
        else:
            curves[z] = np.full(days, 0.0035)

    clients = []
    for cid in range(n_clients):
        z = zones[cid % n_zones]
        # unbalanced: logging discipline varies a lot between users
        d = int(np.clip(rng.normal(days * 0.85, days * 0.12), WINDOW + CALIBRATION_DAYS + 5, days))
        clients.append(make_client(cid, z, d, curves[z][:d], rng))
    return clients


def split_clients(clients: list[ClientData], train_frac: float = 0.75, seed: int = 7):
    """Hold out whole *clients* (not windows) so evaluation measures how well the
    global model generalises to a device it has never trained on."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(clients))
    cut = int(len(clients) * train_frac)
    train = [clients[i] for i in order[:cut]]
    test = [clients[i] for i in order[cut:]]
    return train, test


if __name__ == "__main__":
    cohort = make_cohort()
    xs = [c.windows()[0].shape[0] for c in cohort]
    ill = np.concatenate([c.windows()[1] for c in cohort])
    print(f"clients={len(cohort)} windows/client min={min(xs)} max={max(xs)}")
    print(f"total windows={ill.size}  ill windows={ill.sum()} ({ill.mean():.1%})")
    for z in sorted({c.zone for c in cohort}):
        sub = [c for c in cohort if c.zone == z]
        rate = np.mean([c.ill_day.mean() for c in sub])
        print(f"  {z}: {len(sub)} clients, mean ill-day rate {rate:.1%}")
