"""
The client half of the protocol -- the Python mirror of what web/app.js runs
inside the browser.

Everything in this file is what a device does with data that never leaves it:
train on local IndexedDB windows, calibrate a personal anomaly threshold,
clip + noise the resulting update, quantise it, hand it to the socket.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .data import ClientData
from .model import ConvAutoencoder, get_flat, set_flat
from .privacy import DPConfig, privatise


@dataclass
class ClientUpdate:
    client_id: int
    delta_fp16: np.ndarray  # what actually goes on the wire
    n_examples: int
    pre_clip_norm: float
    train_loss: float

    @property
    def payload_bytes(self) -> int:
        return self.delta_fp16.nbytes

    def dequantised(self) -> np.ndarray:
        return self.delta_fp16.astype(np.float32)


def quantise_fp16(x: np.ndarray) -> np.ndarray:
    """Halve the payload. The update is already dominated by DP noise, so the
    ~1e-3 relative error FP16 introduces is far below the noise floor -- this is
    free bandwidth, not a tradeoff."""
    return x.astype(np.float16)


def local_train(
    data: ClientData,
    global_flat: np.ndarray,
    *,
    epochs: int = 3,
    batch_size: int = 16,
    lr: float = 0.02,
    weight_decay: float = 1e-2,
    input_noise: float = 0.3,
    dp: DPConfig,
    n_selected: int,
    rng: np.random.Generator,
    seed: int = 0,
    device: str = "cpu",
) -> ClientUpdate | None:
    """One client's contribution to one federated round."""
    x = data.training_windows()
    if len(x) < batch_size:
        return None  # too little local history to contribute meaningfully

    torch.manual_seed(seed)
    model = ConvAutoencoder().to(device)
    set_flat(model, global_flat)
    # Strong L2 is load-bearing, not a formality. Without it the autoencoder
    # eventually learns to reconstruct fever days as faithfully as healthy ones
    # and the anomaly gap collapses (AUROC 0.97 -> 0.87 in our ablation).
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    xb_all = torch.as_tensor(x, device=device)

    model.train()
    last = 0.0
    for _ in range(epochs):
        perm = torch.randperm(len(xb_all), device=device)
        for i in range(0, len(perm) - batch_size + 1, batch_size):
            xb = xb_all[perm[i : i + batch_size]]
            # Denoising objective: forces the model onto the healthy manifold
            # rather than toward an identity map.
            inp = xb + torch.randn_like(xb) * input_noise if input_noise else xb
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(inp), xb)
            loss.backward()
            # Per-batch gradient norm clipping keeps a single pathological
            # client from dominating the round before DP clipping even applies.
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            last = float(loss.detach())

    delta = get_flat(model) - global_flat
    noised, pre_norm = privatise(delta, dp, n_selected, rng)
    return ClientUpdate(
        client_id=data.client_id,
        delta_fp16=quantise_fp16(noised),
        n_examples=len(x),
        pre_clip_norm=pre_norm,
        train_loss=last,
    )


# ---------------------------------------------------------------------------
# On-device inference + personal threshold
# ---------------------------------------------------------------------------

def calibrate_threshold(
    model: ConvAutoencoder,
    data: ClientData,
    rule: tuple[str, float] = ("zscore", 3.0),
    device: str = "cpu",
) -> float:
    """Personal decision boundary, computed from this user's own healthy windows.

    A global threshold cannot work: a marathon runner's resting-HR variance and
    a shift worker's sleep variance produce completely different score scales.
    Because normalisation and thresholding both happen locally, the server never
    needs to know either.

    rule:
      ("zscore", k)      mean + k * sd of the user's healthy scores. Default.
                         Smooth with the ~60-140 calibration windows a real user
                         has; a high percentile is dominated by its single most
                         extreme sample at that sample size.
      ("percentile", p)  non-parametric alternative, kept for ablation.

    The single scalar k is the *only* piece of global information in the
    decision path. It is fitted on training clients and shipped with the model,
    so it carries no individual's data.
    """
    x = data.training_windows()
    if len(x) == 0:
        return float("inf")
    with torch.no_grad():
        s = model.anomaly_score(torch.as_tensor(x, device=device)).cpu().numpy()
    s = s[np.isfinite(s)]
    if len(s) == 0:
        return float("inf")
    kind, v = rule
    if kind == "percentile":
        return float(np.percentile(s, v))
    if kind == "zscore":
        return float(s.mean() + v * s.std())
    raise ValueError(f"unknown threshold rule {kind!r}")


def score_windows(model: ConvAutoencoder, data: ClientData, device: str = "cpu"):
    x, y = data.windows()
    if len(x) == 0:
        return np.zeros(0), np.zeros(0, bool)
    with torch.no_grad():
        s = model.anomaly_score(torch.as_tensor(x, device=device)).cpu().numpy()
    return s, y


def local_anomaly_flag(
    model: ConvAutoencoder,
    data: ClientData,
    day_index: int = -1,
    rule: tuple[str, float] = ("zscore", 3.0),
    device: str = "cpu",
) -> bool:
    """Does *today* look anomalous on this device? The only bit that will ever
    be reported upward -- and even that bit gets randomised (see server.py)."""
    s, _ = score_windows(model, data, device)
    if len(s) == 0:
        return False
    return bool(s[day_index] > calibrate_threshold(model, data, rule, device=device))
