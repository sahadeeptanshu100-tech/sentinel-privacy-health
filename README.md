# Sentinel — privacy-preserving on-device health anomaly detection

Federated learning + differential privacy for community-level illness signals.
Raw health logs never leave the device.

A working PWA, a FastAPI aggregator, a Rényi DP accountant, and a benchmark
suite whose controls are run before any accuracy claim is made.


## What's in this repository

| Folder | Contents |
|---|---|
| `paper/` | The research paper (Markdown, and PDF), the architecture figure, and the reference list |
| `slides/` | 11-slide presentation (`.pptx`, with speaker notes) and the script that builds it |
| `data/` | The three synthetic cohorts used in the paper as CSV (seeds 7, 8, 9; ~16,000 rows each) and the exporter |
| `results/` | Every benchmark output as JSON, the trained weights (as exact text and as `.pt`), and figures |
| `ml/` | Data generator, model, privacy accountant, federated training, ONNX export, benchmarks |
| `server/` | FastAPI aggregation server with WebSocket coordination |
| `web/` | Browser app (log, score, contribute) and the community dashboard |

**All data in this repository is computer-generated. No real person's health data was used.**


---

## Results

All figures are mean ± sd over 2 seeds, 75 federated rounds, 120 non-IID
clients, evaluated on **held-out clients** — devices the model never trained on.

### Does the model earn its keep?

The first thing to check, and the check that reshaped this project. If a
randomly-initialised network scores the same as a trained one, the "AI" is
decoration.

| detector | F1 | AUROC | precision |
|---|---|---|---|
| no model at all (recency-weighted mean z²) | 0.424 ± 0.022 | 0.876 | 0.44 |
| model architecture, **random untrained weights** | 0.428 ± 0.019 | 0.876 | 0.45 |
| **federated, trained, no DP** | **0.642** | 0.886 | **0.71** |

**PASS — the trained model beats the best control by +0.214 F1.**

The gain is concentrated in **precision (0.71 vs 0.44)**, which is exactly where
it should be. Confounders — hard workouts, short-sleep nights, allergy flares —
are what make a magnitude threshold fire falsely. Learning to ignore them is the
job the network is doing.

Run `python -m ml.benchmarks.baselines` before believing any other number here.

### Privacy vs utility

| ε | local DP | distributed DP |
|---|---|---|
| 0.5 | 0.000 ± 0.000 | 0.253 ± 0.019 |
| 1.0 | 0.136 ± 0.021 | 0.186 ± 0.044 |
| 2.0 | 0.210 ± 0.042 | 0.115 ± 0.020 |
| 5.0 | 0.251 ± 0.017 | **0.521 ± 0.048** |
| 10.0 | 0.203 ± 0.039 | **0.602 ± 0.036** |
| ∞ (no DP) | **0.605 ± 0.036** | — |
| centralised, no privacy | 0.564 | — |

**Local DP does not work at this scale.** It peaks at F1 0.251 and never
approaches the 0.605 no-privacy baseline. **Distributed DP recovers essentially
all utility by ε = 10** (0.602 vs 0.605) — but needs a weak budget to do it.

Note the federated model *beats* the centralised one (0.605 vs 0.564). Federated
averaging over many partial fits acts as a regulariser here, and for anomaly
detection an under-fit autoencoder separates better than a fully-converged one.

![privacy-utility](results/figures/privacy_utility.png)

### Cost

| metric | value |
|---|---|
| parameters | 5,322 |
| payload fp32 / **fp16** / int8 | 20.8 / **10.4** / 5.2 KB |
| per client per round (up+down) | **20.8 KB** |
| per client per month (daily rounds) | 624 KB |
| inference, batch 1 | **0.33 ms** |
| local training, 3 epochs (~95 windows) | 353 ms mean / 1,242 ms p95 |
| ONNX size | 24.1 KB |
| ONNX ↔ PyTorch parity (256 real windows) | max abs diff **2.86e-06** |

Reference CPU figures. Model is ~200× under the 5 MB brief target.

---

## Two findings worth reading before the code

### 1. The original synthetic data was too easy, and it hid the problem

The first version of this project looked finished. Then the controls above were
run. Reproduced cleanly on the original generator (`ml/benchmarks/ablation_v1_dataset.py`),
all three detectors are indistinguishable — and the trained model is marginally
the *worst* of them:

| detector | V1 cohort F1 | V1 cohort AUROC |
|---|---|---|
| no model (arithmetic) | 0.820 ± 0.015 | 0.975 |
| untrained random weights | 0.821 ± 0.017 | 0.975 |
| trained federated model | 0.811 ± 0.012 | 0.974 |

The federation worked perfectly and contributed nothing.

The cause was in the data generator, not the model. Illness was implemented as a
positive bump on all six features simultaneously — a pure **magnitude shift** in
z-space. Reconstruction error under any projection, learned or random, tracks
magnitude, so every detector found it and none needed to learn anything.

The fix was to make the world realistic rather than to change the model:

- **Confounders that are not illness but look like it.** Hard workouts (HR up,
  fatigue up, but sleep *improves*, no fever). Short-sleep nights (sleep
  collapses, no respiratory signs). Allergy flares (cough and throat climb into
  illness range with *no* temperature rise and no cardiovascular signature).
- **Staggered illness onset.** Resting HR and sleep disruption lead by 1–2 days;
  fever and cough follow; fatigue resolves last. The signal is temporal
  *ordering*, invisible to a magnitude detector.
- **Confounders are frequent** (~1–2 workouts/week), so they sit inside the
  training set. A model learns them as normal; a threshold cannot.

Controls dropped to **0.424 / 0.428** while the trained model held at **0.642**
(single best configuration) or **0.605 ± 0.036** on matched 2-seed runs. The task
now requires the model, and the margin is concentrated in precision (0.71 vs 0.44).

### 2. Local DP fails for structural reasons, not tuning

- A client update is clipped to L2 norm **0.5** across **5,322** coordinates
  → ~**0.007** of signal per coordinate (RMS).
- Local DP at ε = 1.0 needs **σ = 17.63** → per-coordinate noise sd ≈ **8.8**.
- Averaging *m* = 30 clients divides local noise by **√m ≈ 5.5** → ≈ **1.6**.

Noise remains ~230× above signal. Local-DP noise falls as 1/√m, so closing that
gap needs on the order of **10⁵ clients per round**. Distributed DP puts noise on
the *sum*, so after division by *m* it falls as **1/m** — that exponent is the
entire difference.

![noise vs signal](results/figures/noise_vs_signal.png)

**Consequence for the architecture.** The brief's premise — that on-device noise
alone gives both privacy and utility — does not hold. You need **secure
aggregation underneath the DP layer** so the server only ever sees a sum.
Sentinel's `distributed` mode assumes exactly that, and **it is not implemented**.

Note also the non-monotonicity at ε ≤ 2.0 in both modes. Heavy noise pushes the
model back toward its initialisation, and the initialisation is already a
competent magnitude detector (F1 0.428). The curve's floor is the untrained
model's score, not zero — which is only interpretable because the controls exist.

---

## Architecture

```
Browser (PWA)                                  Server (FastAPI)
─────────────────────────────────────          ──────────────────────────
raw daily log ──> IndexedDB                    never receives raw data
      │                                                  │
      ├─ personal normalisation (μ, σ, floors)           │
      ├─ ONNX Runtime Web (WebGPU → WASM)                │
      ├─ personal threshold  mean + k·sd                 │
      │                                                  │
      ├─ local training (3 epochs)                       │
      ├─ clip to L2 ≤ C  ─┐                              │
      ├─ + Gaussian noise │ DP                           │
      └─ FP16 quantise ───┴──── 10.4 KB ────────>  FedAvg (re-clips)
                                                         │
      └─ anomaly bit ─> randomised response ──> debias + suppress
                                                         │
                                                  zone risk map
```

**What the server can never derive:** raw logs, any normalised form of them,
per-user scores or thresholds, persistent device identifiers, or any geography
finer than an operator-configured zone.

**Two separate budgets.** The model path (ε_model, Rényi-accounted over rounds)
and the map path (ε_signal, randomised response) are accounted separately: the
map needs a fresh bit daily while the model updates per round, so one shared
budget would either starve the map or overspend on the model.

Verified end-to-end: true zone rates of 0.42/0.30 were recovered as 0.35/0.32
from randomised bits, outbreak zones flagged `elevated`, and an 8-report zone
correctly `suppressed`.

---

## Privacy accounting

- **Unit: user-level.** An adversary learning "user 4207 sent a fever-shaped
  update" has already learned the sensitive fact, so per-example DP would be the
  wrong granularity.
- **Accountant:** Rényi DP with the Sampled Gaussian Mechanism bound
  (Mironov–Talwar–Zhang 2019), composed over rounds, converted via
  Canonne–Kamath–Steinke 2020. Round-trip verified to 4 decimal places.
- The textbook `σ = S·√(2 ln(1.25/δ))/ε` appears in `ml/privacy.py` for reference
  **only** — it is a single-release bound, far too loose to compose over 75
  rounds. At ε = 1.0 it gives σ = 4.85 where correct composition needs σ = 17.63.
- Client-side noise uses `crypto.getRandomValues`, not `Math.random`, whose
  output is predictable from observed state and would let an attacker subtract
  the noise back off.

---

## Running it

```bash
pip install torch onnx onnxruntime fastapi "uvicorn[standard]" scikit-learn matplotlib

# 1. controls first — they gate every other number
python -m ml.benchmarks.baselines --trained-f1 0.642
python ml/benchmarks/ablation_v1_dataset.py results/ablation_v1_dataset.json

# 2. train (75 rounds; the optimum on this data)
python -m ml.train_federated --epsilon inf --dp-mode off --rounds 75 \
       --save-weights results/global_model.pt

# 3. benchmarks (privacy_utility is resumable — streams to JSON, skips completed runs)
python -m ml.benchmarks.privacy_utility --seeds 2 --rounds 75
python -m ml.benchmarks.communication
python -m ml.benchmarks.plots
python data/export_cohort.py          # CSV copies of the cohorts
python slides/build_slides.py          # rebuild the deck

# 4. export for the browser (parity-gated: refuses to write if it diverges)
python -m ml.export_onnx --weights results/global_model.pt \
       --out-dir web/public/model --threshold-k 2.75

# 5. serve — PWA at /index.html, dashboard at /dashboard.html
uvicorn server.main:app --port 8000
```

In the PWA: **Load 60 demo days** → a score appears → **Send today's bit**. For
the map, seed several zones then POST `/api/signal/aggregate`.

---

### Rebuilding the binary files

To keep the repository diffable, some binary files are rebuilt from text
sources rather than edited directly:

```bash
python -m ml.rebuild_model_files      # results/global_model.pt from the exact-text weights
python -m ml.export_onnx --weights results/global_model.pt --out-dir web/public/model --threshold-k 2.75
python web/public/make_icons.py       # app icons
python -m ml.benchmarks.plots         # results/figures/*.png from results/*.json
python data/export_cohort.py          # data/*.csv (deterministic; same bytes every run)
python slides/build_slides.py         # slides/sentinel_slides.pptx
```

## Layout

```
ml/data.py                    synthetic non-IID cohort + confounders
ml/model.py                   1D conv autoencoder, 5,322 params
ml/privacy.py                 RDP accountant, clipping, Gaussian mechanism
ml/client.py                  local training, DP, FP16 — mirrors web/sentinel.js
ml/server.py                  FedAvg + randomised-response signal aggregation
ml/train_federated.py         driver, evaluation, model selection
ml/export_onnx.py             export + parity gate
ml/benchmarks/baselines.py    control gate — run this first
ml/benchmarks/ablation_v1_dataset.py   reproduces the V1 (magnitude-only) comparison
ml/benchmarks/privacy_utility.py   ε sweep, resumable
ml/benchmarks/communication.py     bandwidth + latency
ml/benchmarks/plots.py
server/main.py                FastAPI + WebSocket aggregator
web/index.html, app.js        PWA
web/sentinel.js               client library (IndexedDB, ORT, DP, FP16 codec)
web/dashboard.html            Leaflet community map
web/sw.js, manifest.webmanifest
results/                      JSON + figures
```

---

## Methodology

- **Held-out clients, not held-out windows.** The model is judged on devices it
  never trained on.
- **Model selection on the calibration cohort only.** An autoencoder trained past
  its optimum starts reconstructing anomalies faithfully, so "last round" is the
  wrong snapshot and "best test round" would be cheating. The threshold scalar
  *k* is fitted the same way.
- **Personal thresholds.** Fitted on each user's own healthy history; the only
  global quantity in the decision path is *k*.
- **Training labels are a proxy** (the user's own "do I feel unwell today?"),
  noisy in both directions, so pre-symptomatic days leak into training as they
  would in the field.
- **Divergence is a result, not a crash.** Under heavy noise the global model
  genuinely diverges; evaluation treats non-finite scores as "no detection".

### Bugs found and fixed

1. **Exploding z-scores.** Users with no symptoms during calibration got σ ≈ 0,
   making their first mild symptom a z-score in the thousands and letting one
   client dominate the federated average. Fixed with per-feature variance floors
   and winsorisation at ±8.
2. **Signal dilution.** Flat 14-day MSE answers "was this fortnight unusual?"
   when the question is "is *today* unusual?". Recency weighting (γ = 0.7):
   F1 0.54 → 0.81 on the original data.
3. **Autoencoder learning to reconstruct anomalies.** AUROC *degraded* with more
   training (0.97 → 0.87). Weight decay 1e-2 fixed it.
4. **A 7× performance bug.** `DPConfig.noise_multiplier` re-ran a bisection over
   ~150 Rényi orders on every client, every round: 272 s → 37 s once memoised.
5. **Silent model-selection leak.** Threshold *k* was being fitted on the test
   split.
6. **The data generator itself** — see Finding 1.

---

## Known limitations

Stated plainly because a reviewer will find them anyway.

- **The "Join training round" button does not train.** It exercises the real
  clip → noise → quantise → upload path, but sends a synthetic delta rather than
  a real backward pass: ONNX Runtime Web's training API is not enabled in this
  build. The privacy machinery is genuine; in-browser backprop is not.
- **Secure aggregation is assumed, not implemented.** Without it only the `local`
  numbers describe a real deployment — and those show the detector doesn't work.
- **All data is synthetic.** The confounders are informed guesses at real
  physiology, not measured distributions. No claim here transfers to real users
  without validation on real data.
- **Battery drain is not measured.** No web API exposes it — the Battery Status
  API was removed from Chrome and Firefox for fingerprinting reasons and was
  never in Safari. Compute-ms and bytes are reported as proxies; treat any
  battery figure as unmeasured.
- **2 seeds** is thin, especially at the noisier ε points.
- **No Sybil defence.** The server cannot distinguish one client from many, so a
  well-resourced adversary can bias the model or the map.
- **Zones are operator-configured**; nothing prevents an operator defining a zone
  containing one household.
- Cross-device heterogeneity is simulated, not measured on real phones.

## Next steps

1. Implement secure aggregation, making `distributed` a deployment rather than an
   assumption.
2. Enable ONNX Runtime Web training so the client genuinely trains on-device.
3. Validate against real data (FluWatchers, Google Symptoms, or a wearable
   cohort).
4. Adaptive clipping (Andrew et al. 2021) — the clip norm is fixed at 0.5 and
   untuned, and it directly sets the signal-to-noise ratio.
5. Empirical attack evaluation (membership inference, gradient inversion) to
   measure the guarantee rather than trusting the accountant alone.
6. More seeds, and a wider ε grid between 2 and 10 where the distributed curve
   turns.

---

## References

- McMahan et al. (2017), *Communication-Efficient Learning of Deep Networks from
  Decentralized Data* — FedAvg.
- Abadi et al. (2016), *Deep Learning with Differential Privacy* — DP-SGD,
  moments accountant.
- Mironov, Talwar & Zhang (2019), *Rényi Differential Privacy of the Sampled
  Gaussian Mechanism*.
- Canonne, Kamath & Steinke (2020), *The Discrete Gaussian for Differential
  Privacy* — RDP→DP conversion.
- Warner (1965) — randomised response.
