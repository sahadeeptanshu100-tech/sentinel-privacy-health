"""
Benchmark 2 -- communication overhead and compute cost per federated round.

Measures what a real deployment actually spends: bytes on the wire per client
per round, and wall-clock time for the local training step and for inference.

A note on what is NOT measured here
-----------------------------------
The project brief asks for battery drain. That number cannot be obtained from a
web page: the Battery Status API was removed from Chrome/Firefox for
fingerprinting reasons and was never in Safari. Rather than quote a figure we
cannot source, this benchmark reports the two quantities battery drain is
actually a function of -- total CPU/GPU work (ms) and bytes transferred -- and
the browser harness in web/bench.js reports the same figures measured in situ.
Any battery claim in the write-up should be labelled as a proxy.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from ..client import local_train, quantise_fp16
from ..data import make_cohort, split_clients
from ..model import ConvAutoencoder, get_flat, model_size_report
from ..privacy import DPConfig


def compression_table(flat: np.ndarray) -> list[dict]:
    """What each wire format costs, and what it costs in fidelity.

    FP16 is the default. It is not a tradeoff here: the update is already
    dominated by DP noise several orders of magnitude larger than FP16's
    quantisation error, so the second column is free.
    """
    rows = []
    for name, arr in [
        ("fp32 (baseline)", flat.astype(np.float32)),
        ("fp16", quantise_fp16(flat)),
        ("int8 (per-tensor scale)", None),
    ]:
        if name.startswith("int8"):
            scale = np.abs(flat).max() / 127.0
            q = np.clip(np.round(flat / scale), -127, 127).astype(np.int8)
            deq = q.astype(np.float32) * scale
            nbytes = q.nbytes + 4
            err = float(np.abs(deq - flat).max())
        else:
            nbytes = arr.nbytes
            err = float(np.abs(arr.astype(np.float32) - flat).max())
        rows.append(
            {
                "format": name,
                "bytes": int(nbytes),
                "kb": round(nbytes / 1024, 2),
                "max_abs_error": err,
            }
        )
    return rows


def measure_local_training(n_reps: int = 5, local_epochs: int = 3, seed: int = 7) -> dict:
    """Wall-clock for one client's local training step. This is the number that
    has to stay under the brief's 2,000 ms budget on a phone; a server CPU is a
    generous stand-in, so the browser harness re-measures it on real hardware."""
    cohort = make_cohort(n_clients=30, seed=seed)
    train_clients, _ = split_clients(cohort, seed=seed)
    model = ConvAutoencoder()
    flat = get_flat(model)
    dp = DPConfig(epsilon=2.0, mode="distributed", rounds=30, sample_rate=0.25)
    _ = dp.noise_multiplier  # warm the accountant cache before timing
    rng = np.random.default_rng(seed)

    times, sizes, n_windows = [], [], []
    for i in range(n_reps):
        c = train_clients[i % len(train_clients)]
        t0 = time.perf_counter()
        u = local_train(c, flat, epochs=local_epochs, dp=dp, n_selected=30, rng=rng, seed=seed)
        dt = (time.perf_counter() - t0) * 1000
        if u is None:
            continue
        times.append(dt)
        sizes.append(u.payload_bytes)
        n_windows.append(u.n_examples)

    t = np.array(times)
    return {
        "local_epochs": local_epochs,
        "reps": len(t),
        "mean_windows_per_client": float(np.mean(n_windows)),
        "train_ms_mean": round(float(t.mean()), 1),
        "train_ms_p50": round(float(np.percentile(t, 50)), 1),
        "train_ms_p95": round(float(np.percentile(t, 95)), 1),
        "uplink_bytes": int(np.mean(sizes)),
    }


def measure_inference(batch_sizes=(1, 8, 32, 128), n_reps: int = 50) -> list[dict]:
    """Scoring latency. Batch 1 is the realistic interactive case: the user logs
    today's entry and wants a score back immediately."""
    model = ConvAutoencoder().eval()
    out = []
    for b in batch_sizes:
        x = torch.randn(b, 6, 14)
        for _ in range(5):
            model.anomaly_score(x)  # warm-up
        t0 = time.perf_counter()
        for _ in range(n_reps):
            model.anomaly_score(x)
        dt = (time.perf_counter() - t0) * 1000 / n_reps
        out.append(
            {
                "batch": b,
                "latency_ms": round(dt, 3),
                "per_window_ms": round(dt / b, 4),
            }
        )
    return out


def round_budget(n_clients_per_round: int, rounds: int, param_count: int) -> dict:
    """Bytes for a full training campaign, and the per-user monthly cost -- the
    number that decides whether this is deployable on a metered mobile plan."""
    up_fp16 = param_count * 2
    down_fp16 = param_count * 2
    per_client_round = up_fp16 + down_fp16
    return {
        "params": param_count,
        "uplink_kb_per_client_round": round(up_fp16 / 1024, 2),
        "downlink_kb_per_client_round": round(down_fp16 / 1024, 2),
        "total_kb_per_client_round": round(per_client_round / 1024, 2),
        "server_mb_per_round": round(per_client_round * n_clients_per_round / 1024 / 1024, 3),
        "campaign_mb_server": round(
            per_client_round * n_clients_per_round * rounds / 1024 / 1024, 2
        ),
        "client_kb_per_month_daily_rounds": round(per_client_round * 30 / 1024, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/communication.json")
    a = ap.parse_args()

    model = ConvAutoencoder()
    flat = get_flat(model)
    size = model_size_report(model)

    payload = {
        "model": size,
        "compression": compression_table(flat),
        "local_training": measure_local_training(),
        "inference": measure_inference(),
        "budget": round_budget(30, 30, size["parameters"]),
        "platform": "server CPU reference; see web/bench.js for in-browser figures",
    }
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(payload, open(a.out, "w"), indent=2)

    print(f"model: {size['parameters']:,} params  fp16 payload {size['fp16_kb']} KB\n")
    print(f"{'format':<26}{'KB':>8}{'max abs err':>14}")
    for r in payload["compression"]:
        print(f"{r['format']:<26}{r['kb']:>8.2f}{r['max_abs_error']:>14.2e}")
    lt = payload["local_training"]
    print(f"\nlocal training ({lt['local_epochs']} epochs, "
          f"~{lt['mean_windows_per_client']:.0f} windows): "
          f"mean {lt['train_ms_mean']} ms, p95 {lt['train_ms_p95']} ms")
    print("\ninference:")
    for r in payload["inference"]:
        print(f"  batch {r['batch']:>4}: {r['latency_ms']:>8.3f} ms "
              f"({r['per_window_ms']:.4f} ms/window)")
    b = payload["budget"]
    print(f"\nper client per round: {b['total_kb_per_client_round']} KB "
          f"(up {b['uplink_kb_per_client_round']} / down {b['downlink_kb_per_client_round']})")
    print(f"per client per month (daily rounds): {b['client_kb_per_month_daily_rounds']} KB")
    print(f"server, {30}-round campaign at 30 clients/round: {b['campaign_mb_server']} MB")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
