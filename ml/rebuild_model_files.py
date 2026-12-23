"""Rebuild results/global_model.pt from its exact text copy.

The trained weights are stored in results/global_model_weights_part*.json as
plain numbers that round-trip exactly to float32. This script turns them back
into the PyTorch state_dict; ml/export_onnx.py then produces the browser model.

    python -m ml.rebuild_model_files
    python -m ml.export_onnx --weights results/global_model.pt --out-dir web/public/model --threshold-k 2.75
"""
import json
from pathlib import Path

import torch

from .model import ConvAutoencoder

ROOT = Path(__file__).resolve().parent.parent


def main():
    state = {}
    for part in sorted((ROOT / "results").glob("global_model_weights_part*.json")):
        for name, v in json.loads(part.read_text()).items():
            state[name] = torch.tensor(v["values"], dtype=torch.float32).reshape(v["shape"])
    model = ConvAutoencoder()
    model.load_state_dict(state)  # fails loudly if any tensor is missing or mis-shaped
    out = ROOT / "results" / "global_model.pt"
    torch.save(model.state_dict(), out)
    print(f"{len(state)} tensors, {sum(t.numel() for t in state.values())} values -> {out}")


if __name__ == "__main__":
    main()
