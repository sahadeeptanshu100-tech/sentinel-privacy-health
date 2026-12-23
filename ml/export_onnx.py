"""
Export the trained autoencoder for the browser and prove the export is faithful.

Two artefacts come out of this:

  sentinel_ae.onnx        inference graph (scoring only, dynamic batch)
  sentinel_ae_meta.json   everything the client needs to interpret a score:
                          window length, feature order, SD floors, clip level,
                          recency weights, and the global threshold scalar k.

The parity check is the point of this module. A silently-wrong export is the
worst failure mode in this project: the model would still produce plausible
scores in the browser, just not the ones we benchmarked, and every accuracy
number in the report would be fiction. So we assert agreement to 1e-4 on real
cohort windows and refuse to write the artefacts otherwise.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from .data import CLIP_Z, FEATURE_NAMES, N_FEATURES, SD_FLOOR, WINDOW
from .model import ConvAutoencoder, set_flat


class ScoringModule(torch.nn.Module):
    """Wraps the autoencoder so the exported graph returns the anomaly score
    directly. Doing the reduction in-graph keeps the JS side to a single tensor
    read -- no chance of the browser and the benchmark disagreeing about how the
    reconstruction error is weighted."""

    def __init__(self, ae: ConvAutoencoder):
        super().__init__()
        self.ae = ae

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        recon = self.ae(x)
        err = ((recon - x) ** 2).mean(dim=1)
        return (err * self.ae.recency_w).sum(dim=1)


def export(
    weights: str | None,
    out_dir: str,
    threshold_k: float = 4.5,
    opset: int = 17,
) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    ae = ConvAutoencoder()
    if weights:
        ae.load_state_dict(torch.load(weights, map_location="cpu"))
    ae.eval()

    wrapper = ScoringModule(ae).eval()
    dummy = torch.randn(1, N_FEATURES, WINDOW)
    onnx_path = os.path.join(out_dir, "sentinel_ae.onnx")

    torch.onnx.export(
        wrapper,
        (dummy,),
        onnx_path,
        input_names=["window"],
        output_names=["anomaly_score"],
        dynamic_axes={"window": {0: "batch"}, "anomaly_score": {0: "batch"}},
        opset_version=opset,
        do_constant_folding=True,
        dynamo=False,
    )

    parity = validate_parity(wrapper, onnx_path)
    if parity["max_abs_diff"] > 1e-4:
        os.remove(onnx_path)
        raise RuntimeError(
            f"ONNX export diverges from PyTorch (max |diff| = {parity['max_abs_diff']:.2e}). "
            "Artefacts not written -- shipping this would invalidate every benchmark."
        )

    meta = {
        "window": WINDOW,
        "features": FEATURE_NAMES,
        "n_features": N_FEATURES,
        "calibration_days": 21,
        "sd_floor": SD_FLOOR.tolist(),
        "clip_z": CLIP_Z,
        "recency_weights": ae.recency_w.tolist(),
        "threshold_k": threshold_k,
        "threshold_rule": "score > mean(healthy) + k * sd(healthy)",
        "input_name": "window",
        "output_name": "anomaly_score",
        "input_shape": ["batch", N_FEATURES, WINDOW],
        "opset": opset,
        "parity": parity,
        "note": (
            "Normalisation, thresholding and scoring all happen client-side. "
            "The server never receives any field described in this file."
        ),
    }
    meta_path = os.path.join(out_dir, "sentinel_ae_meta.json")
    json.dump(meta, open(meta_path, "w"), indent=2)

    size = os.path.getsize(onnx_path)
    return {
        "onnx_path": onnx_path,
        "meta_path": meta_path,
        "onnx_bytes": size,
        "onnx_kb": round(size / 1024, 2),
        **parity,
    }


def validate_parity(wrapper: torch.nn.Module, onnx_path: str, n: int = 256) -> dict:
    """Compare PyTorch and ONNX Runtime on real cohort windows, not just noise.
    Random inputs can hide bugs that only appear on the data manifold (e.g. a
    mis-transposed axis that happens to be symmetric under N(0,1))."""
    import onnxruntime as ort

    from .data import make_cohort

    cohort = make_cohort(n_clients=8, seed=101)
    xs = [c.windows()[0] for c in cohort]
    x = np.concatenate([a for a in xs if len(a)])[:n]
    if len(x) < n:  # top up with noise if the small cohort is short
        x = np.concatenate([x, np.random.randn(n - len(x), N_FEATURES, WINDOW).astype(np.float32)])

    with torch.no_grad():
        torch_out = wrapper(torch.as_tensor(x)).numpy()

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    onnx_out = sess.run(["anomaly_score"], {"window": x})[0]

    diff = np.abs(torch_out - onnx_out)
    denom = np.maximum(np.abs(torch_out), 1e-8)
    return {
        "n_compared": int(len(x)),
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "max_rel_diff": float((diff / denom).max()),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None, help="state_dict from train_federated --save-weights")
    ap.add_argument("--out-dir", default="web/public/model")
    ap.add_argument("--threshold-k", type=float, default=4.5)
    a = ap.parse_args()

    r = export(a.weights, a.out_dir, a.threshold_k)
    print(f"onnx        : {r['onnx_path']} ({r['onnx_kb']} KB)")
    print(f"meta        : {r['meta_path']}")
    print(f"parity      : max|diff|={r['max_abs_diff']:.2e} over {r['n_compared']} real windows")
    print("export validated against PyTorch reference")
