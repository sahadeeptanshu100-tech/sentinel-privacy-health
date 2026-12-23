"""
Control baselines. Run these before believing any accuracy number in this repo.

Why this file exists
--------------------
The federated pipeline reached F1 = 0.845 on held-out clients, which looked like
a result until these controls were run. They showed that a randomly-initialised
autoencoder, and a detector with no model at all, score the same. The learned
model was contributing nothing measurable; the detection was being done by the
per-user z-normalisation, the recency weighting, and the personal threshold --
all of which are arithmetic, not learning.

The cause is in the data generator, not the model: `_illness_profile` adds a
positive bump to all six features at once, so illness is a pure magnitude shift
in z-space and any magnitude detector finds it. A real respiratory illness is
partly a *decoupling* -- elevated resting HR while sleep duration and reported
symptoms stay in their normal range -- and that is the structure a model would
need to learn and a magnitude detector would miss.

Until the generator produces anomalies that the `no_model` baseline cannot
catch, no claim of the form "the autoencoder detects outbreaks" is supported by
this repo. Treat these three numbers as a gate:

    trained  >>  untrained  >=  no_model      -> the model is earning its keep
    trained  ~=  untrained  ~=  no_model      -> the task is magnitude-only

    python -m ml.benchmarks.baselines
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from ..data import WINDOW, make_cohort, split_clients
from ..model import ConvAutoencoder
from ..train_federated import evaluate, tune_threshold

GAMMA = 0.7
_W = GAMMA ** np.arange(WINDOW - 1, -1, -1)
_W = _W / _W.sum()


# ---------------------------------------------------------------------------
# Baseline 0: no model at all
# ---------------------------------------------------------------------------

def _magnitude_scores(x: np.ndarray) -> np.ndarray:
    """Recency-weighted mean squared z-score. Three lines, no parameters,
    nothing to train, nothing to federate, nothing to protect with DP."""
    if len(x) == 0:
        return np.zeros(0)
    return ((x**2).mean(axis=1) * _W).sum(axis=1)


def no_model_baseline(seed: int, n_clients: int = 120) -> dict:
    cohort = make_cohort(n_clients=n_clients, seed=seed)
    tr, te = split_clients(cohort, seed=seed)

    def sc(c):
        x, y = c.windows()
        return _magnitude_scores(x), y

    def hs(c):
        return _magnitude_scores(c.training_windows())

    best_f1, best_k = -1.0, 3.0
    for k in np.arange(1.5, 7.01, 0.25):
        tp = fp = fn = 0
        for c in tr:
            s, y = sc(c)
            h = hs(c)
            if len(s) == 0 or len(h) == 0:
                continue
            p = s > h.mean() + k * h.std()
            tp += int((p & y).sum()); fp += int((p & ~y).sum()); fn += int((~p & y).sum())
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        if f1 > best_f1:
            best_f1, best_k = f1, float(k)

    tp = fp = fn = 0
    S, Y = [], []
    for c in te:
        s, y = sc(c)
        h = hs(c)
        if len(s) == 0 or len(h) == 0:
            continue
        p = s > h.mean() + best_k * h.std()
        tp += int((p & y).sum()); fp += int((p & ~y).sum()); fn += int((~p & y).sum())
        S.append((s - s.mean()) / (s.std() + 1e-9)); Y.append(y)
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return {
        "f1": 2 * pr * rc / (pr + rc) if pr + rc else 0.0,
        "precision": pr,
        "recall": rc,
        "auroc": float(roc_auc_score(np.concatenate(Y), np.concatenate(S))),
        "threshold_k": best_k,
    }


# ---------------------------------------------------------------------------
# Baseline 1: model architecture, random weights
# ---------------------------------------------------------------------------

def untrained_baseline(seed: int, n_clients: int = 120) -> dict:
    """Isolates what the architecture gives you before any learning. A random
    conv autoencoder is a random projection, and reconstruction error under a
    random projection tracks input magnitude -- which is exactly the signal a
    magnitude-shift anomaly produces."""
    cohort = make_cohort(n_clients=n_clients, seed=seed)
    tr, te = split_clients(cohort, seed=seed)
    torch.manual_seed(seed)
    m = ConvAutoencoder().eval()
    k = tune_threshold(m, tr)
    r = evaluate(m, te, ("zscore", k))
    return {"f1": r.f1, "precision": r.precision, "recall": r.recall,
            "auroc": r.auroc, "threshold_k": k}


def run(seeds=(7, 8, 9), n_clients: int = 120) -> dict:
    out = {"no_model": [], "untrained": []}
    for s in seeds:
        out["no_model"].append(no_model_baseline(s, n_clients))
        out["untrained"].append(untrained_baseline(s, n_clients))
    summary = {}
    for k, rows in out.items():
        summary[k] = {
            m: {"mean": float(np.mean([r[m] for r in rows])),
                "sd": float(np.std([r[m] for r in rows]))}
            for m in ("f1", "auroc", "precision", "recall")
        }
    return {"per_seed": out, "summary": summary, "seeds": list(seeds)}


def verdict(summary: dict, trained_f1: float, tol: float = 0.05) -> str:
    nm = summary["no_model"]["f1"]["mean"]
    ut = summary["untrained"]["f1"]["mean"]
    if trained_f1 - max(nm, ut) > tol:
        return (f"PASS: trained model beats the best control by "
                f"{trained_f1 - max(nm, ut):+.3f} F1.")
    return (
        f"FAIL: trained F1 {trained_f1:.3f} vs no-model {nm:.3f} / untrained {ut:.3f}. "
        "The learned model is not contributing. Do not report model accuracy as a "
        "result until the task is made harder than a magnitude shift."
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/baselines.json")
    ap.add_argument("--trained-f1", type=float, default=0.845,
                    help="federated no-DP F1 to compare against")
    a = ap.parse_args()

    res = run()
    res["verdict"] = verdict(res["summary"], a.trained_f1)
    json.dump(res, open(a.out, "w"), indent=2)

    print(f"{'baseline':<24}{'F1':>16}{'AUROC':>16}")
    for name in ("no_model", "untrained"):
        s = res["summary"][name]
        print(f"{name:<24}{s['f1']['mean']:>10.3f} +-{s['f1']['sd']:<4.3f}"
              f"{s['auroc']['mean']:>10.3f} +-{s['auroc']['sd']:<4.3f}")
    print(f"{'federated (trained)':<24}{a.trained_f1:>10.3f}")
    print("\n" + res["verdict"])
