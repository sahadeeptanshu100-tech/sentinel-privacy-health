"""
Federated training driver.

Runs the full protocol offline so that every number in the benchmark section is
reproducible from one command:

    python -m sentinel.ml.train_federated --epsilon 1.0 --dp-mode local

Evaluation is deliberately strict:
  * held-out *clients*, never held-out windows -- the model is judged on devices
    it has never trained on, which is the only realistic deployment question;
  * thresholds are personal and calibrated on-device from that user's own
    healthy history, so no global label information leaks into the decision;
  * AUROC/AUPRC are reported alongside F1 because F1 at a fixed percentile
    conflates model quality with threshold placement.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from .client import ClientUpdate, calibrate_threshold, local_train, score_windows
from .data import make_cohort, split_clients
from .model import ConvAutoencoder, get_flat, model_size_report, set_flat
from .privacy import DPConfig
from .server import FedAvgServer


@dataclass
class EvalResult:
    precision: float
    recall: float
    f1: float
    auroc: float
    auprc: float
    n_positive: int
    n_windows: int
    mean_score_healthy: float
    mean_score_ill: float
    threshold_k: float = 0.0


def tune_threshold(model: ConvAutoencoder, clients, ks=np.arange(1.5, 7.01, 0.25)) -> float:
    """Pick the one global scalar k in the decision rule, using *training*
    clients only. Fitting it on the test split would quietly leak the answer
    and inflate every F1 in the benchmark table."""
    best_k, best_f1 = 3.0, -1.0
    cached = [(score_windows(model, c), model_healthy_scores(model, c)) for c in clients]
    for k in ks:
        tp = fp = fn = 0
        for (s, y), hs in cached:
            hs = hs[np.isfinite(hs)]
            if len(s) == 0 or len(hs) == 0:
                continue
            pred = np.isfinite(s) & (s > (hs.mean() + k * hs.std()))
            tp += int(np.sum(pred & y)); fp += int(np.sum(pred & ~y)); fn += int(np.sum(~pred & y))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        if f1 > best_f1:
            best_f1, best_k = f1, float(k)
    return best_k


def model_healthy_scores(model: ConvAutoencoder, c) -> np.ndarray:
    x = c.training_windows()
    if len(x) == 0:
        return np.zeros(0)
    with torch.no_grad():
        return model.anomaly_score(torch.as_tensor(x)).cpu().numpy()


def evaluate(model: ConvAutoencoder, clients, rule: tuple[str, float] = ("zscore", 3.0)) -> EvalResult:
    """Under heavy DP noise the global model can genuinely diverge. That is a
    real outcome, not an error, so evaluation degrades gracefully: non-finite
    scores are treated as 'no detection' rather than crashing the sweep."""
    model.eval()
    tp = fp = fn = tn = 0
    all_scores, all_labels = [], []
    for c in clients:
        s, y = score_windows(model, c)
        if len(s) == 0:
            continue
        thr = calibrate_threshold(model, c, rule)
        pred = np.isfinite(s) & np.isfinite(thr) & (s > thr)
        tp += int(np.sum(pred & y))
        fp += int(np.sum(pred & ~y))
        fn += int(np.sum(~pred & y))
        tn += int(np.sum(~pred & ~y))
        # per-client rank normalisation makes the pooled AUROC meaningful across
        # users whose score scales differ
        rank = (s - s.mean()) / (s.std() + 1e-9)
        rank = np.nan_to_num(rank, nan=0.0, posinf=0.0, neginf=0.0)
        all_scores.append(rank)
        all_labels.append(y)

    scores = np.concatenate(all_scores)
    labels = np.concatenate(all_labels)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return EvalResult(
        precision=prec,
        recall=rec,
        f1=f1,
        auroc=float(roc_auc_score(labels, scores)) if labels.any() else 0.5,
        auprc=float(average_precision_score(labels, scores)) if labels.any() else 0.0,
        n_positive=int(labels.sum()),
        n_windows=int(labels.size),
        mean_score_healthy=float(scores[~labels].mean()),
        mean_score_ill=float(scores[labels].mean()) if labels.any() else 0.0,
        threshold_k=float(rule[1]),
    )


def run_federated(
    *,
    epsilon: float = 1.0,
    dp_mode: str = "local",
    clip_norm: float = 0.5,
    rounds: int = 60,
    sample_rate: float = 0.25,
    local_epochs: int = 3,
    batch_size: int = 16,
    lr: float = 0.02,
    n_clients: int = 120,
    seed: int = 7,
    eval_every: int = 10,
    verbose: bool = True,
) -> dict:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    cohort = make_cohort(n_clients=n_clients, seed=seed)
    train_clients, test_clients = split_clients(cohort, seed=seed)

    dp = DPConfig(
        epsilon=epsilon,
        clip_norm=clip_norm,
        mode=dp_mode,
        rounds=rounds,
        sample_rate=sample_rate,
    )
    sigma = dp.noise_multiplier

    model = ConvAutoencoder()
    server = FedAvgServer(get_flat(model))

    curve, wall = [], time.perf_counter()
    best_cal_f1, best_state, best_k, best_round = -1.0, server.global_flat.copy(), 3.0, 0
    n_per_round = max(1, int(round(sample_rate * len(train_clients))))

    for r in range(1, rounds + 1):
        chosen = rng.choice(len(train_clients), size=n_per_round, replace=False)
        updates: list[ClientUpdate] = []
        for i in chosen:
            u = local_train(
                train_clients[i],
                server.global_flat,
                epochs=local_epochs,
                batch_size=batch_size,
                lr=lr,
                dp=dp,
                n_selected=n_per_round,
                rng=rng,
                seed=seed * 1000 + r,
            )
            if u is not None:
                updates.append(u)
        stats = server.aggregate(updates, r)

        if r % eval_every == 0 or r == rounds:
            set_flat(model, server.global_flat)
            # Model selection uses the calibration cohort ONLY (see module
            # docstring): an autoencoder trained past its optimum starts
            # reconstructing anomalies, so "last round" is the wrong snapshot
            # and "best test round" would be cheating.
            k = tune_threshold(model, train_clients)
            cal = evaluate(model, train_clients, ("zscore", k))
            res = evaluate(model, test_clients, ("zscore", k))
            if cal.f1 > best_cal_f1:
                best_cal_f1, best_state, best_k, best_round = cal.f1, server.global_flat.copy(), k, r
            curve.append(
                {"round": r, **asdict(res), "cal_f1": cal.f1, "train_loss": stats.mean_train_loss}
            )
            if verbose:
                print(
                    f"  round {r:>3}  loss={stats.mean_train_loss:.4f}  "
                    f"cal_F1={cal.f1:.3f}  test_F1={res.f1:.3f}  AUROC={res.auroc:.3f}  "
                    f"|delta|={stats.mean_pre_clip_norm:.3f}"
                )

    server.global_flat = best_state
    set_flat(model, best_state)
    k_star = best_k
    final = evaluate(model, test_clients, ("zscore", k_star))
    up = sum(s.payload_bytes_up for s in server.history)
    down = sum(s.payload_bytes_down for s in server.history)

    return {
        "config": {
            "epsilon": epsilon,
            "dp_mode": dp_mode,
            "clip_norm": clip_norm,
            "rounds": rounds,
            "sample_rate": sample_rate,
            "local_epochs": local_epochs,
            "batch_size": batch_size,
            "lr": lr,
            "n_clients": n_clients,
            "seed": seed,
        },
        "privacy": {
            "noise_multiplier": sigma,
            "accounted_epsilon": dp.accounted_epsilon(),
            "delta": dp.delta,
            "unit": "user-level",
        },
        "model": model_size_report(model),
        "final": asdict(final),
        "curve": curve,
        "communication": {
            "clients_per_round": n_per_round,
            "uplink_bytes_per_client_per_round": server.global_flat.size * 2,
            "uplink_kb_total": round(up / 1024, 1),
            "downlink_kb_total": round(down / 1024, 1),
            "total_mb": round((up + down) / 1024 / 1024, 3),
        },
        "selection": {"best_round": best_round, "cal_f1": best_cal_f1, "threshold_k": k_star},
        "wall_clock_s": round(time.perf_counter() - wall, 1),
        "_state": server.global_flat,
    }


def centralised_baseline(
    *, n_clients: int = 120, seed: int = 7, epochs: int = 30, lr: float = 0.02
) -> dict:
    """Upper bound: what we could do if we ignored privacy entirely and pooled
    every user's raw logs on one server. The gap to this number is the true
    price of the architecture."""
    torch.manual_seed(seed)
    cohort = make_cohort(n_clients=n_clients, seed=seed)
    train_clients, test_clients = split_clients(cohort, seed=seed)
    x = np.concatenate([c.training_windows() for c in train_clients])
    xb = torch.as_tensor(x)

    model = ConvAutoencoder()
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-2)
    for _ in range(epochs):
        perm = torch.randperm(len(xb))
        for i in range(0, len(perm) - 16 + 1, 16):
            b = xb[perm[i : i + 16]]
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(b + torch.randn_like(b) * 0.3), b)
            loss.backward()
            opt.step()
    k = tune_threshold(model, train_clients)
    return {"final": asdict(evaluate(model, test_clients, ("zscore", k))), "epochs": epochs}


def main():
    ap = argparse.ArgumentParser(description="Federated + DP training run")
    ap.add_argument("--epsilon", type=float, default=1.0, help="inf disables DP noise")
    ap.add_argument("--dp-mode", choices=["local", "distributed", "off"], default="local")
    ap.add_argument("--clip-norm", type=float, default=0.5)
    ap.add_argument("--rounds", type=int, default=60)
    ap.add_argument("--sample-rate", type=float, default=0.25)
    ap.add_argument("--local-epochs", type=int, default=3)
    ap.add_argument("--n-clients", type=int, default=120)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--save-weights", type=str, default=None)
    a = ap.parse_args()

    print(f"federated run: eps={a.epsilon} mode={a.dp_mode} rounds={a.rounds}")
    res = run_federated(
        epsilon=a.epsilon,
        dp_mode=a.dp_mode,
        clip_norm=a.clip_norm,
        rounds=a.rounds,
        sample_rate=a.sample_rate,
        local_epochs=a.local_epochs,
        n_clients=a.n_clients,
        seed=a.seed,
    )
    state = res.pop("_state")
    print(json.dumps({k: v for k, v in res.items() if k != "curve"}, indent=2))

    if a.save_weights:
        m = ConvAutoencoder()
        set_flat(m, state)
        torch.save(m.state_dict(), a.save_weights)
        print("weights ->", a.save_weights)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=2)
        print("metrics ->", a.out)


if __name__ == "__main__":
    main()
