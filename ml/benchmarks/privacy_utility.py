"""
Benchmark 1 -- the privacy/utility tradeoff.

Sweeps the privacy budget across both DP modes and records detection quality on
held-out clients. Results stream to JSON as they complete so a long sweep can be
inspected (or resumed) mid-flight.

    python -m sentinel.ml.benchmarks.privacy_utility --seeds 3
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from ..privacy import DPConfig
from ..train_federated import centralised_baseline, run_federated

EPSILONS = [0.5, 1.0, 2.0, 5.0, 10.0, float("inf")]
MODES = ["local", "distributed"]


def run(out_path: str, seeds: list[int], rounds: int, n_clients: int, clip_norm: float,
        budget_s: float = float('inf')):
    results = []
    if os.path.exists(out_path):
        results = json.load(open(out_path)).get("runs", [])
    done = {(r["mode"], r["epsilon"], r["seed"]) for r in results}

    jobs = []
    for seed in seeds:
        for mode in MODES:
            for eps in EPSILONS:
                if eps == float("inf") and mode == "distributed":
                    continue  # no-noise run is identical in both modes
                jobs.append((mode, eps, seed))

    t0 = time.perf_counter()
    for i, (mode, eps, seed) in enumerate(jobs, 1):
        key = (mode, "inf" if eps == float("inf") else eps, seed)
        if key in done:
            continue
        r = run_federated(
            epsilon=eps,
            dp_mode="off" if eps == float("inf") else mode,
            clip_norm=clip_norm,
            rounds=rounds,
            n_clients=n_clients,
            seed=seed,
            eval_every=10,
            verbose=False,
        )
        r.pop("_state")
        row = {
            "mode": mode,
            "epsilon": "inf" if eps == float("inf") else eps,
            "seed": seed,
            "noise_multiplier": r["privacy"]["noise_multiplier"],
            "best_round": r["selection"]["best_round"],
            **{k: r["final"][k] for k in ("f1", "precision", "recall", "auroc", "auprc")},
        }
        results.append(row)
        json.dump({"runs": results, "clip_norm": clip_norm, "rounds": rounds},
                  open(out_path, "w"), indent=2)
        el = time.perf_counter() - t0
        print(
            f"[{i}/{len(jobs)}] {mode:<12} eps={str(eps):<5} seed={seed} "
            f"sigma={row['noise_multiplier']:.2f} F1={row['f1']:.3f} "
            f"AUROC={row['auroc']:.3f}  ({el/60:.1f} min elapsed)",
            flush=True,
        )

    print("all federated jobs complete; fitting centralised upper bound", flush=True)
    base = centralised_baseline(n_clients=n_clients, seed=seeds[0])
    payload = {
        "runs": results,
        "clip_norm": clip_norm,
        "rounds": rounds,
        "centralised_no_privacy": base["final"],
    }
    json.dump(payload, open(out_path, "w"), indent=2)
    return payload


def summarise(path: str) -> str:
    d = json.load(open(path))
    runs = d["runs"]
    lines = [f"{'mode':<13}{'eps':>6}{'sigma':>9}{'F1':>17}{'AUROC':>15}{'recall':>9}"]
    seen = []
    for mode in MODES:
        for eps in ["inf", 10.0, 5.0, 2.0, 1.0, 0.5, 0.1]:
            sel = [r for r in runs if r["mode"] == mode and r["epsilon"] == eps]
            if not sel or (mode, eps) in seen:
                continue
            seen.append((mode, eps))
            f1 = np.array([r["f1"] for r in sel])
            au = np.array([r["auroc"] for r in sel])
            rc = np.array([r["recall"] for r in sel])
            sg = sel[0]["noise_multiplier"]
            lines.append(
                f"{mode:<13}{str(eps):>6}{sg:>9.2f}"
                f"{f1.mean():>10.3f} +-{f1.std():<5.3f}"
                f"{au.mean():>8.3f} +-{au.std():<5.3f}{rc.mean():>9.3f}"
            )
    if "centralised_no_privacy" in d:
        c = d["centralised_no_privacy"]
        lines.append(f"{'centralised':<13}{'n/a':>6}{'0.00':>9}{c['f1']:>10.3f}"
                     f"{'':>7}{c['auroc']:>8.3f}{'':>7}{c['recall']:>9.3f}")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/privacy_utility.json")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=60)
    ap.add_argument("--n-clients", type=int, default=120)
    ap.add_argument("--clip-norm", type=float, default=0.5)
    ap.add_argument("--budget-s", type=float, default=float("inf"))
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    r = run(a.out, list(range(7, 7 + a.seeds)), a.rounds, a.n_clients, a.clip_norm, a.budget_s)
    if not r.get("incomplete"):
        print("\n" + summarise(a.out))
