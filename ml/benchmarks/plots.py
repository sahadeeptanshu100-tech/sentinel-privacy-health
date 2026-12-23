"""
Turn the benchmark JSON into the three figures the write-up needs.

    python -m ml.benchmarks.plots
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, DIM, LINE = "#1b1f27", "#6b7686", "#d8dee7"
LOCAL, DIST, REF = "#c0392b", "#1f77a8", "#5a6575"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.edgecolor": LINE,
    "axes.labelcolor": INK,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "xtick.color": DIM,
    "ytick.color": DIM,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})


def _agg(runs, mode, key="f1"):
    eps, mu, sd = [], [], []
    for e in [0.5, 1.0, 2.0, 5.0, 10.0]:
        sel = [r[key] for r in runs if r["mode"] == mode and r["epsilon"] == e]
        if sel:
            eps.append(e)
            mu.append(np.mean(sel))
            sd.append(np.std(sel))
    return np.array(eps), np.array(mu), np.array(sd)


def fig_privacy_utility(path_in: str, path_out: str):
    d = json.load(open(path_in))
    runs = d["runs"]
    nodp = [r["f1"] for r in runs if r["epsilon"] == "inf"]
    nodp_au = [r["auroc"] for r in runs if r["epsilon"] == "inf"]

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    for ax, key, label in [(axes[0], "f1", "F1"), (axes[1], "auroc", "AUROC")]:
        ref = np.mean(nodp if key == "f1" else nodp_au)
        ax.axhline(ref, color=REF, ls="--", lw=1, zorder=1)
        ax.text(0.52, ref, f" federated, no DP = {ref:.3f}", va="bottom", ha="left",
                fontsize=7.5, color=REF)
        for mode, c, lab in [("local", LOCAL, "Local DP (per-message)"),
                             ("distributed", DIST, "Distributed DP (secure agg.)")]:
            e, m, s = _agg(runs, mode, key)
            ax.errorbar(e, m, yerr=s, marker="o", ms=4.5, lw=1.6, capsize=3,
                        color=c, label=lab, zorder=3)
        ax.set_xscale("log")
        ax.set_xlabel("privacy budget ε  (user-level, δ=1e-5)")
        ax.set_ylabel(label)
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y", color=LINE, lw=0.6, alpha=0.7, zorder=0)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    axes[0].set_title("Detection quality vs privacy budget", loc="left")
    axes[1].set_title("Ranking quality is preserved longer than F1", loc="left")
    fig.text(0.5, -0.04,
             "Mean ± sd over 2 seeds, 75 federated rounds, 120 clients, held-out clients. "
             "Local DP does not reach usable F1 at any budget tested; distributed DP recovers by ε≈10.",
             ha="center", fontsize=7.5, color=DIM)
    fig.tight_layout()
    fig.savefig(path_out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path_out


def fig_noise_scale(path_in: str, path_out: str):
    """Why local DP fails, in one panel: per-coordinate noise against the
    per-coordinate signal it has to survive."""
    d = json.load(open(path_in))
    runs = d["runs"]
    clip = d.get("clip_norm", 0.5)
    n_params = 5322
    m = 30  # clients per round
    signal = clip / np.sqrt(n_params)  # RMS per-coordinate update magnitude

    eps = np.array([0.5, 1.0, 2.0, 5.0, 10.0])
    sig_local, sig_dist = [], []
    for e in eps:
        sl = [r["noise_multiplier"] for r in runs if r["mode"] == "local" and r["epsilon"] == e]
        sd_ = [r["noise_multiplier"] for r in runs if r["mode"] == "distributed" and r["epsilon"] == e]
        sig_local.append(sl[0] * clip / np.sqrt(m))   # noise on the mean: 1/sqrt(m)
        sig_dist.append(sd_[0] * clip / m)            # noise on the sum, then /m: 1/m

    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    ax.plot(eps, sig_local, "o-", color=LOCAL, ms=4.5, lw=1.6, label="Local DP noise (÷√m)")
    ax.plot(eps, sig_dist, "o-", color=DIST, ms=4.5, lw=1.6, label="Distributed DP noise (÷m)")
    ax.axhline(signal, color=INK, lw=1.4, label="signal (RMS per coordinate)")
    ax.fill_between(eps, signal, np.array(sig_local), color=LOCAL, alpha=0.07)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("privacy budget ε")
    ax.set_ylabel("magnitude per coordinate (log)")
    ax.set_title("The mechanism, not the tuning", loc="left")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(color=LINE, lw=0.6, alpha=0.7)
    fig.text(0.02, -0.06,
             f"Update clipped to L2={clip} over {n_params:,} coordinates, m={m} clients/round.\n"
             "Local DP noise stays orders of magnitude above the signal at every budget.",
             ha="left", fontsize=7.5, color=DIM)
    fig.tight_layout()
    fig.savefig(path_out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path_out


def fig_cost(path_in: str, path_out: str):
    d = json.load(open(path_in))
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))

    rows = d["compression"]
    names = [r["format"].split(" (")[0] for r in rows]
    kb = [r["kb"] for r in rows]
    bars = axes[0].barh(names[::-1], kb[::-1], color=[DIST, "#3d8fb8", "#7fb4cc"][::-1], height=0.55)
    for b, v in zip(bars, kb[::-1]):
        axes[0].text(v + 0.4, b.get_y() + b.get_height() / 2, f"{v:.2f} KB",
                     va="center", fontsize=8, color=INK)
    axes[0].set_xlabel("uplink per client per round (KB)")
    axes[0].set_title("Wire cost of one update", loc="left")
    axes[0].set_xlim(0, max(kb) * 1.28)
    axes[0].grid(axis="x", color=LINE, lw=0.6, alpha=0.7)

    inf = d["inference"]
    b = [str(r["batch"]) for r in inf]
    lat = [r["latency_ms"] for r in inf]
    axes[1].bar(b, lat, color=DIST, width=0.55)
    for i, v in enumerate(lat):
        axes[1].text(i, v + 0.03, f"{v:.2f}", ha="center", fontsize=8, color=INK)
    axes[1].set_xlabel("batch size (windows)")
    axes[1].set_ylabel("latency (ms)")
    axes[1].set_title("Scoring latency, reference CPU", loc="left")
    axes[1].grid(axis="y", color=LINE, lw=0.6, alpha=0.7)

    lt = d["local_training"]
    fig.text(0.5, -0.05,
             f"Local training: {lt['train_ms_mean']} ms mean / {lt['train_ms_p95']} ms p95 "
             f"for {lt['local_epochs']} epochs on ~{lt['mean_windows_per_client']:.0f} windows. "
             "Browser-measured figures in web/bench.js.",
             ha="center", fontsize=7.5, color=DIM)
    fig.tight_layout()
    fig.savefig(path_out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path_out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.results, "figures"), exist_ok=True)
    f = os.path.join(a.results, "figures")
    print(fig_privacy_utility(os.path.join(a.results, "privacy_utility.json"),
                              os.path.join(f, "privacy_utility.png")))
    print(fig_noise_scale(os.path.join(a.results, "privacy_utility.json"),
                          os.path.join(f, "noise_vs_signal.png")))
    print(fig_cost(os.path.join(a.results, "communication.json"),
                   os.path.join(f, "cost.png")))
