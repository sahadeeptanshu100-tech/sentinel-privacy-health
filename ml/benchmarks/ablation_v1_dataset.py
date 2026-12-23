"""Reproduce the V1 ('magnitude-shift only') generator and re-run the controls.

Monkeypatches the two functions that differ between V1 and V2, leaving every
other part of the pipeline identical, so the comparison isolates the data.
"""
import numpy as np, torch, json, sys
import ml.data as D

# --- V1 illness: all features bump together, single shared envelope ---------
def v1_illness(length, severity, rng):
    t = np.linspace(0, 1, length)
    shape = np.exp(-((t - 0.25) ** 2) / 0.06); shape = shape / shape.max()
    p = np.zeros((length, D.N_FEATURES))
    p[:, 0] = shape * severity * rng.uniform(8, 20)
    p[:, 1] = -shape * severity * rng.uniform(0.8, 2.5)
    p[:, 2] = shape * severity * rng.uniform(0.4, 2.0)
    p[:, 3] = shape * severity * rng.uniform(4, 25)
    p[:, 4] = shape * severity * rng.uniform(1.0, 3.0)
    p[:, 5] = shape * severity * rng.uniform(1.0, 3.0)
    return p

_zero2 = lambda rng: np.zeros((2, D.N_FEATURES))
_zeroL = lambda length, rng: np.zeros((length, D.N_FEATURES))

D._illness_profile = v1_illness
D._workout_profile = _zero2          # V1 had no confounders
D._short_sleep_profile = _zero2
D._allergy_profile = _zeroL

from ml.benchmarks.baselines import no_model_baseline, untrained_baseline
from ml.train_federated import run_federated

out = {"no_model": [], "untrained": [], "trained": []}
for seed in (7, 8, 9):
    out["no_model"].append(no_model_baseline(seed, 120))
    out["untrained"].append(untrained_baseline(seed, 120))
    print(f"  seed {seed}: no_model F1={out['no_model'][-1]['f1']:.3f}  "
          f"untrained F1={out['untrained'][-1]['f1']:.3f}", flush=True)

for seed in (7, 8):
    r = run_federated(epsilon=float("inf"), dp_mode="off", rounds=30,
                      n_clients=120, seed=seed, eval_every=10, verbose=False)
    r.pop("_state")
    out["trained"].append(r["final"])
    print(f"  seed {seed}: TRAINED F1={r['final']['f1']:.3f} "
          f"AUROC={r['final']['auroc']:.3f} (best round {r['selection']['best_round']})", flush=True)

summ = {k: {m: {"mean": float(np.mean([x[m] for x in v])),
                "sd": float(np.std([x[m] for x in v]))}
            for m in ("f1", "auroc", "precision", "recall")}
        for k, v in out.items()}
json.dump({"variant": "v1_magnitude_shift_only", "per_seed": out, "summary": summ},
          open(sys.argv[1], "w"), indent=2)
print()
for k, s in summ.items():
    print(f"{k:12s} F1={s['f1']['mean']:.3f}+-{s['f1']['sd']:.3f}  "
          f"AUROC={s['auroc']['mean']:.3f}+-{s['auroc']['sd']:.3f}")
