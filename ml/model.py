"""
1D convolutional autoencoder for on-device health anomaly detection.

The model has to survive three hard constraints at once:
  1. It must fit in a mobile browser's memory alongside the page (target < 5 MB;
     we land at ~25 KB).
  2. Its *entire parameter vector* is the federated payload, so every parameter
     costs bandwidth on every round for every client.
  3. It must train, not just infer, inside the browser -- so the backward pass
     has to be cheap too.

Trained only on windows the device believes are healthy. At inference the
per-window reconstruction MSE is the anomaly score; a window whose score exceeds
the device's personal threshold raises a local Anomaly Event.
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn

from .data import N_FEATURES, WINDOW


class ConvAutoencoder(nn.Module):
    def __init__(
        self,
        n_features: int = N_FEATURES,
        window: int = WINDOW,
        latent: int = 4,
        recency_gamma: float = 0.7,
    ):
        super().__init__()
        self.n_features, self.window, self.latent = n_features, window, latent
        self.pooled = (window + 1) // 2  # stride-2 conv output length

        self.enc = nn.Sequential(
            nn.Conv1d(n_features, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(32, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(16 * self.pooled, latent),
        )
        self.dec_fc = nn.Linear(latent, 16 * self.pooled)
        self.dec = nn.Sequential(
            nn.ReLU(),
            nn.ConvTranspose1d(16, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.Conv1d(32, n_features, kernel_size=3, padding=1),
        )

        # Buffer, not a parameter: it is a fixed part of the scoring rule, so it
        # is never trained, never transmitted, and travels inside the .onnx file.
        w = recency_gamma ** torch.arange(window - 1, -1, -1, dtype=torch.float32)
        self.register_buffer("recency_w", w / w.sum())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.enc(x)
        h = self.dec_fc(z).view(-1, 16, self.pooled)
        out = self.dec(h)
        return out[..., : self.window]

    # -- anomaly score ----------------------------------------------------
    @torch.no_grad()
    def anomaly_score(self, x: torch.Tensor) -> torch.Tensor:
        """Per-window reconstruction error, weighted toward recent days.

        A flat MSE over 14 days answers "was this fortnight unusual?". The
        question that matters for outbreak detection is "is *today* unusual?",
        and on day one of an illness 13 of the 14 days are still healthy, so a
        flat mean dilutes the signal by an order of magnitude. Weighting by
        gamma^(age in days) recovers it while still using the full window as
        context for the reconstruction.
        """
        recon = self(x)
        err = ((recon - x) ** 2).mean(dim=1)  # (B, W), averaged over features
        return (err * self.recency_w).sum(dim=1)


# ---------------------------------------------------------------------------
# Flat-vector helpers. The federated protocol only ever moves a flat float
# vector, which keeps client/server serialisation trivial and framework-free.
# ---------------------------------------------------------------------------

def get_flat(model: nn.Module) -> np.ndarray:
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()]).cpu().numpy()


def set_flat(model: nn.Module, flat: np.ndarray) -> None:
    t = torch.as_tensor(flat, dtype=torch.float32)
    i = 0
    with torch.no_grad():
        for p in model.parameters():
            n = p.numel()
            p.copy_(t[i : i + n].view_as(p))
            i += n
    assert i == t.numel(), f"parameter length mismatch: {i} vs {t.numel()}"


def param_shapes(model: nn.Module) -> "OrderedDict[str, tuple]":
    return OrderedDict((n, tuple(p.shape)) for n, p in model.named_parameters())


def model_size_report(model: nn.Module) -> dict:
    n = sum(p.numel() for p in model.parameters())
    return {
        "parameters": n,
        "fp32_bytes": n * 4,
        "fp16_bytes": n * 2,
        "fp32_kb": round(n * 4 / 1024, 2),
        "fp16_kb": round(n * 2 / 1024, 2),
    }


if __name__ == "__main__":
    m = ConvAutoencoder()
    rep = model_size_report(m)
    print(f"parameters : {rep['parameters']:,}")
    print(f"fp32 payload: {rep['fp32_kb']} KB   fp16 payload: {rep['fp16_kb']} KB")
    x = torch.randn(4, N_FEATURES, WINDOW)
    print("forward     :", tuple(m(x).shape))
    print("scores      :", m.anomaly_score(x).numpy().round(3))
    for k, v in param_shapes(m).items():
        print(f"  {k:<16} {v}")
