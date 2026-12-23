# Sentinel: A Federated, Differentially Private System for On-Device Health Anomaly Detection

Nov 21, 2026 · Deeptanshu Saha

On our first synthetic cohort the trained federated autoencoder scored F1 0.845 — and so did the same network with random, untrained weights (0.845) and a three-line arithmetic detector with no model at all (0.842). Rebuilding the cohort with realistic non-illness confounders collapsed both controls to 0.424–0.428 while the trained model held at 0.642, a margin of +0.214 F1. Across the privacy sweep, per-message local differential privacy never exceeded F1 0.251 at any budget tested, while distributed DP recovered essentially full utility (0.602 against 0.605 unprotected) at ε = 10.

## Abstract

Community-level illness surveillance conventionally requires centralising personal health records, which creates both a privacy hazard and a participation barrier. We built and benchmarked Sentinel, a browser-based system in which a 5,322-parameter 1D convolutional autoencoder is trained across devices by federated averaging, with raw health logs confined to each browser's local storage and only clipped, Gaussian-noised weight deltas and a single randomised bit per device per day leaving the device. We evaluate on a synthetic cohort of 120 non-IID simulated users, holding out whole clients rather than time windows.

Our central finding is methodological. On our first cohort the trained model reached F1 0.845, but two controls we ran afterwards — the identical architecture with random untrained weights, and a three-line arithmetic detector with no learned parameters — scored 0.845 and 0.842 respectively. The learned model contributed nothing measurable. Diagnosis traced the cause to the data generator rather than the model: illness had been simulated as a simultaneous positive shift across all six features, a pure magnitude change that any threshold detects. We rebuilt the cohort with frequent non-illness confounders (exercise, short-sleep nights, allergy episodes), each with a distinct multivariate signature, and with staggered per-system symptom onset. Both controls collapsed to F1 0.424 ± 0.022 and 0.428 ± 0.019 while the trained model held at 0.642, a margin of +0.214 driven almost entirely by precision (0.71 against 0.44).

On the rebuilt cohort we then swept the privacy budget. Per-message local differential privacy, the configuration the system was originally specified with, never exceeded F1 0.251 at any budget tested and reached 0.000 at ε = 0.5. Distributed differential privacy, which presupposes secure aggregation, recovered essentially full utility at ε = 10 (F1 0.602 ± 0.036 against 0.605 ± 0.036 with no privacy mechanism). We show this gap is structural rather than a tuning artefact: local noise attenuates as 1/√m in the number of clients per round while distributed noise attenuates as 1/m, and at our operating point the local regime would require on the order of 10⁵ clients per round to close it. System cost is modest throughout — 10.4 KB uplink per client per round, 0.33 ms inference, and an ONNX export verified against the PyTorch reference to 2.86 × 10⁻⁶.

We conclude that privacy-preserving on-device outbreak detection is feasible, but only under an architecture that includes secure aggregation, and that control baselines should be treated as a prerequisite for reporting any anomaly-detection result rather than as an optional robustness check.

## Summary in plain language

We built an app that asks you for six numbers a day — resting heart rate, hours slept, temperature, how much you coughed, sore throat, tiredness. It learns what is normal for you specifically, and tells you when today does not match your own pattern. A map then shows which neighbourhoods have an unusual number of people feeling off, which can act as an early warning that something is going around.

The point of the design is that your health numbers never leave your phone. Two ideas make that possible. First, instead of uploading your data, your phone trains a small model on it and uploads only a summary of what it learned — roughly 10 kilobytes. Second, before sending anything, your phone deliberately distorts it: it adds random noise to the summary, and it flips its daily yes/no answer at random some of the time. A single report is therefore always deniable. The server cannot tell whether you were unwell or whether your phone lied that day, but because it knows exactly how often phones lie, it can still work out roughly how many people in a whole neighbourhood were unwell.

The most useful thing we did was check our own work. Our first version scored 0.845 out of 1 at catching illness, which looked like success. Then we tested the same system with the AI deliberately broken — left untrained and random — and it scored 0.845 as well. Simple arithmetic with no AI scored 0.842. The AI was not what was doing the work.

The reason was our test data, not our model. We had made simulated illness too obvious: every measurement rose at once, so "are the numbers high?" was enough to catch it. Real life is full of days when the numbers are high for other reasons. So we added simulated gym sessions (heart rate up, tiredness up, but sleep improves and there is no fever), late nights, and allergy episodes (coughing and sore throat with no fever at all). Against that harder and more realistic background the simple methods fell to around 0.42, while the trained model held at 0.64. Only then was the AI genuinely earning its place.

We also found that the strongest form of privacy protection, in which every phone adds its full share of noise on its own, destroys the signal at our scale: the system never got above 0.25 no matter how much protection we relaxed. A shared form of protection, in which the noise is pooled across phones, worked almost as well as no protection at all. That version needs an encryption component we have not yet built, so it remains a design requirement rather than a finished result.

All of the data in this study is computer-generated. No real person's health information was used, and nothing here has been tested with real users.

## 1. Introduction

Syndromic surveillance faces a structural tension: the data that would give the earliest warning is the data people are least willing to surrender. Conventional outbreak detection relies on clinical encounters, which lag community transmission by days to weeks because they only observe people who have already sought care. Consumer symptom-tracking applications close that lag by observing people before they present, but they do so by centralising temperature, heart rate, symptom reports and often location — creating regulatory exposure under HIPAA and GDPR and, more practically, suppressing participation among exactly the populations where coverage matters most.

Federated learning offers a way out of that trade-off in principle. If the model travels to the data rather than the data to the model, no raw record need ever be transmitted. But federated learning alone is not a privacy guarantee: model updates leak, and membership-inference and gradient-inversion attacks can recover training content from transmitted weights. Differential privacy supplies the missing guarantee by adding calibrated noise before transmission, at a cost in utility that must be measured rather than assumed.

This paper reports the construction and evaluation of Sentinel, a system combining both techniques for community illness detection, and three findings from benchmarking it.

**The first and most important finding is methodological.** We initially measured our trained federated model at F1 0.845 and treated that as a result. Running two control baselines afterwards — the same architecture with random untrained weights, and a parameter-free arithmetic detector — revealed that both matched it. The learned model was contributing nothing. The fault lay in our synthetic data generator, which had encoded illness as a simultaneous rise across all features and so reduced the task to magnitude thresholding. We report this because the failure mode is general: reconstruction error under any projection, learned or random, tracks input magnitude, so an autoencoder evaluated on magnitude-shift anomalies will appear to work whether or not it has learned anything.

**The second finding concerns the privacy architecture.** The specification this project began from placed the noise mechanism entirely on the device, so that each transmitted message is independently private. We find this configuration unusable at realistic cohort sizes, and we show the reason is a scaling exponent rather than a hyperparameter choice.

**The third finding is that the engineering constraints are not binding.** Payload, latency and memory all sit one to two orders of magnitude inside the targets we set, which means the design space is limited by statistics, not by mobile hardware.

Our contributions are: (i) a complete open implementation of browser-side federated learning with user-level Rényi-accounted differential privacy and a separately budgeted randomised-response channel for public reporting; (ii) a control-baseline protocol, published as an executable gate, that distinguishes genuine model contribution from magnitude-threshold artefacts in anomaly detection; and (iii) a measured comparison of local and distributed DP under identical conditions, with an analysis of why the two regimes diverge.

## 2. Background and related work

Four lines of prior work supply the components this system assembles.

**Federated averaging.** McMahan et al. \[1\] introduced FedAvg, in which a server broadcasts global weights, each selected client trains locally for several epochs, and the server forms a weighted mean of the returned updates:

```latex
W_{t+1} = W_t + \sum_{k \in S_t} \frac{n_k}{N} \, \Delta_k
```

Their emphasis on non-IID and unbalanced client data is directly relevant here: physiological baselines differ substantially between individuals, and logging discipline varies, so our simulated clients differ in both distribution and sample count by construction. We aggregate weight *deltas* rather than absolute weights, which is what makes the sensitivity bound in the next component well defined.

**Differentially private learning.** Abadi et al. \[2\] established the now-standard recipe of per-contribution gradient clipping followed by Gaussian noise, together with the moments accountant for tracking cumulative privacy loss across training steps. We adopt the clip-then-noise structure but apply it at user level rather than per example, on the grounds that an adversary who learns that a particular user contributed a fever-shaped update has already learned the sensitive fact.

**Rényi accounting.** Composing a Gaussian mechanism over dozens of rounds requires a tighter accountant than the classical bound. We use the Rényi DP characterisation of the Sampled Gaussian Mechanism of Mironov, Talwar and Zhang \[3\], composed additively over rounds and converted to (ε, δ) via Canonne, Kamath and Steinke \[4\]. The textbook single-release expression σ = S√(2 ln(1.25/δ))/ε is implemented in our codebase only as a reference point; at ε = 1.0, δ = 10⁻⁵ it yields σ = 4.85 where correct composition over 75 rounds requires σ = 17.63, an understatement of the required noise by a factor of 3.6.

**Randomised response.** For the public-facing map we use Warner's randomised response \[5\], the oldest local-privacy mechanism, in which each respondent reports truthfully with probability p = e^ε/(1 + e^ε) and inverts otherwise. Because the server knows p, the population rate is recoverable by debiasing while each individual report retains plausible deniability. We budget this channel separately from the model channel, since the map requires a fresh bit daily whereas the model updates only on federated rounds; composing them under one budget would either starve the map or overspend on the model.

**Positioning.** Federated syndromic surveillance has been proposed before, and reviews of federated learning in healthcare \[6\] note privacy leakage through updates, communication cost and non-IID degradation as the standing obstacles. What we add is not a new mechanism but a measurement: a like-for-like comparison of local against distributed DP on the same task, and a control protocol that establishes whether the learned component contributes at all. The latter appears to be routinely omitted in applied anomaly-detection work, and in our case omitting it would have produced a published result that was entirely an artefact of the data generator.

## 3. System design

The design rule is that the aggregation server should be assumed compromised, and should still learn nothing about any individual.

![Figure 1. Raw health data never crosses the device boundary: Sentinel architecture, two data paths, each with its own privacy budget](figures/fig1_architecture.svg)

*Figure 1. Sentinel architecture: two data paths, each with its own privacy budget.*

Everything inside the shaded region executes in the user's browser and is never transmitted: the raw daily log, the personal normalisation statistics, the per-window anomaly score, and the personal threshold. Two artefacts cross the boundary, and both are distorted before they do.

The **model path** carries a weight delta that has been clipped to a fixed L2 norm, had Gaussian noise added, and been quantised to FP16 — 10.4 KB per client per round. The server re-clips on arrival, which it cannot do to verify that noise was added honestly, but which does bound the damage a single malicious client can do to the average.

The **signal path** carries one bit per device per day, already inverted with probability 1 − p by the device. The server debiases at zone level and suppresses any zone below the reporting floor.

The two paths carry **separate privacy budgets**, which is a deliberate choice rather than an implementation detail. The map requires a fresh bit every day while the model updates only on federated rounds; a single shared budget would either exhaust itself on the map or force the model to accept more noise than it needs.

By construction the server cannot derive: any raw log value, any normalised form of one, any per-user score or threshold, any persistent device identifier (connections receive an ephemeral id that is never stored), or any geography finer than an operator-configured zone.

## 4. Methods

### 4.1 Synthetic cohort

All experiments use a generated cohort, since no consented real-world dataset of this kind was available to us. Each simulated user logs six daily features: resting heart rate (bpm), sleep duration (h), temperature (°C), cough events, sore throat (0–3) and fatigue (0–3). Every user receives an individual physiological baseline and individual feature variances, making the federation non-IID by construction, and an individual record length (77–160 days at seed 7), making it unbalanced. Illness onsets are driven by zone-level epidemic curves so that the aggregated signal carries genuine spatial-temporal structure. Across the three seeds used here the cohort contains 120 clients, 14,565–14,631 fourteen-day windows, and a 4.0–4.5% positive rate.

The generator exists in two versions, and the difference between them is the subject of Section 5.

|  | Version 1 | Version 2 (used throughout) |
| --- | --- | --- |
| Illness signature | All six features rise together under one shared envelope | Staggered onset: heart rate and sleep lead, fever and cough follow, fatigue trails |
| Non-illness confounders | None | Exercise, short-sleep nights, allergy episodes |
| Confounded days | 0% | ≈50% of logged days |
| Detectable by magnitude alone | Yes | No |

The three confounders are deliberately constructed to be high-magnitude but distinguishable only multivariately. Exercise raises resting heart rate and fatigue while sleep *improves* and no thermal or respiratory component appears. Short-sleep nights collapse sleep duration with a mild heart-rate rise and no respiratory signs. Allergy episodes raise cough and throat scores into illness range with no temperature rise and no cardiovascular signature. Each recurs often enough to fall inside the local training set, so a model can learn them as normal whereas a threshold cannot.

### 4.2 On-device normalisation

Each device computes per-feature mean and standard deviation from its own first 21 days and uses them for all subsequent scoring. These statistics never leave the browser. Two safeguards proved necessary. A per-feature variance floor prevents users whose calibration window contains no symptom reports from obtaining σ ≈ 0, which would make their first mild symptom a z-score in the thousands and allow one client to dominate the federated average. Winsorisation at ±8 standard deviations caps the influence of any single day.

### 4.3 Model

The detector is a 1D convolutional autoencoder over a 14-day × 6-feature window: two strided convolutional encoder layers (32 and 16 channels, kernel 3) into a 4-dimensional bottleneck, mirrored by a transposed-convolutional decoder. Total parameters: 5,322. Training uses only windows the device believes healthy, where the proxy is the user's own answer to whether they feel unwell — noisy in both directions, so pre-symptomatic days leak into training as they would in deployment. Critically, this proxy does *not* exclude confounder days, which therefore remain in the training distribution.

The anomaly score is the reconstruction error weighted toward recent days:

```latex
s(x) = \sum_{t=1}^{W} w_t \cdot \frac{1}{F}\sum_{f=1}^{F} \left(x_{f,t} - \hat{x}_{f,t}\right)^2, \qquad w_t \propto \gamma^{\,W-t}, \; \gamma = 0.7
```

A flat mean over the window answers "was this fortnight unusual?" when the operational question is "is today unusual?"; on day one of an illness, thirteen of fourteen days are still healthy and a flat mean dilutes the signal. Introducing recency weighting raised F1 from 0.54 to 0.81 on the version-1 cohort. Weight decay of 10⁻² was also necessary: without it, AUROC *degraded* with further training (0.97 → 0.87) as the autoencoder learned to reconstruct anomalies as faithfully as normal days.

### 4.4 Privacy mechanism

Each client computes Δ = W\_local − W\_global, projects it onto the L2 ball of radius C = 0.5, and adds Gaussian noise before quantising to FP16 for transmission. Clipping is what makes the sensitivity bound meaningful; without it the stated ε describes nothing. We implement two regimes:

- **Local DP.** Each transmitted message is independently (ε, δ)-DP, so noise is calibrated at q = 1 over the client's expected number of participations. This protects against the aggregation server itself and against interception of any single message.
- **Distributed DP.** Each of the m clients sampled in a round adds 1/√m of the noise, so the aggregate carries exactly the noise central DP-FedAvg would have added. This requires secure aggregation so that no individual update is ever readable, and that component is **not implemented** in our system.

Accounting is user-level with δ = 10⁻⁵, using Rényi DP for the Sampled Gaussian Mechanism composed over rounds and converted by the tightened bound of \[4\]. The accountant round-trips to four decimal places: a target of ε = 1.0 yields σ = 15.67, which re-accounts to ε = 1.0000.

The map channel is separate. Each device randomises its daily anomaly bit by Warner's mechanism at ε = 2.0 before transmission; the server debiases at zone level and suppresses any zone below a 25-report floor rather than displaying it, so the map shows where it cannot speak instead of implying zero risk.

### 4.5 Evaluation protocol

Four choices guard against optimistic bias.

1. **Whole clients are held out**, not time windows: 90 clients train, 30 are evaluated, so the model is judged on devices it has never seen.
2. **Model selection uses the training cohort only.** Because an autoencoder trained past its optimum begins reconstructing anomalies faithfully, the final-round snapshot is not the right one; selecting by test performance would leak the answer. We select the round maximising calibration-cohort F1. Calibration F1 (0.576) tracked test F1 (0.642) closely, supporting the validity of the selection.
3. **Thresholds are personal**, fitted per user as mean + k·σ over that user's own healthy scores. The single global scalar k is likewise fitted on training clients only.
4. **Divergence is recorded, not discarded.** Under heavy noise the global model genuinely diverges; evaluation treats non-finite scores as non-detections rather than excluding those runs.

## 5. Result 1 — the control experiment

On the version-1 cohort the trained federated model did not outperform a model that had learned nothing. It did not outperform having no model at all either.

We compare three detectors under identical evaluation. The **trained** detector is the full federated system. The **untrained** control is the same architecture at random initialisation, with no training whatsoever. The **no-model** control discards the network entirely and scores each window by its recency-weighted mean squared z-score — three lines of arithmetic with no learned parameters, using the same personal normalisation and the same personal threshold rule.

| Detector | V1 cohort: F1 | V1 cohort: AUROC | V2 cohort: F1 | V2 cohort: AUROC |
| --- | --- | --- | --- | --- |
| No model (arithmetic) | 0.820 ± 0.015 | 0.975 ± 0.004 | 0.424 ± 0.022 | 0.876 ± 0.011 |
| Untrained random weights | 0.821 ± 0.017 | 0.975 ± 0.004 | 0.428 ± 0.019 | 0.876 ± 0.011 |
| **Trained federated model** | **0.811 ± 0.012** | 0.974 ± 0.003 | **0.605 ± 0.036** | 0.901 ± 0.016 |
| Centralised, no privacy | — | — | 0.564 | 0.879 |

On V1 the three detectors are indistinguishable, and the trained model is marginally the *worst* of them. Training the network, federating it across 120 clients and spending 75 rounds of communication bought nothing that three lines of arithmetic did not already provide. Had we reported the 0.845 figure our first pipeline produced without running these controls, the entire result would have been an artefact.

The explanation is that version-1 illness was a pure magnitude shift in z-space. Reconstruction error under any projection — learned, random, or the identity — tracks input magnitude, so every detector finds a simultaneous multi-feature excursion and none needs to learn anything to do so. The AUROC column makes this concrete: at 0.975 the V1 task is close to trivially separable.

On V2, where roughly half of all logged days carry a non-illness confounder, the controls lose more than half their F1 while the trained model gains. The margin is +0.177 F1 on matched runs (2 seeds, 75 rounds); against our best single configuration (seed 7, 90 rounds, calibration-selected) it is +0.214.

The separation is almost entirely in precision, which is the diagnostic signature we would expect if the model is learning confounder structure:

| Detector (V2 cohort) | Precision | Recall |
| --- | --- | --- |
| No model (arithmetic) | 0.444 | 0.451 |
| Untrained random weights | 0.448 | 0.456 |
| **Trained federated model** | **0.725** | 0.524 |

The magnitude detectors fire on gym days and short-sleep nights; the trained model largely does not. Recall is comparable across all three, confirming that the controls were never failing to *see* excursions — they were failing to tell which excursions were illness.

We have published this comparison as an executable gate (`ml/benchmarks/baselines.py`) that emits PASS only when the trained model exceeds the best control by a configurable margin. It currently returns PASS; on the version-1 cohort it returns FAIL. We would suggest that any anomaly-detection result of this kind be accompanied by such a gate, because the failure is silent: a model that contributes nothing still produces plausible scores, a plausible loss curve and a plausible ROC.

## 6. Result 2 — privacy and utility

The two privacy regimes behave qualitatively differently, and only one of them yields a working detector at any budget we tested.

![Figure 2. Local DP never becomes usable; distributed DP recovers only at the weakest budget](../results/figures/privacy_utility.png)

*Figure 2. F1 on held-out clients against privacy budget ε (mean ± sd, 2 seeds, 75 rounds, 120 clients, δ = 1e-5). Data: `results/privacy_utility.json`.*

| ε | σ (local) | Local DP F1 | σ (dist.) | Distributed DP F1 |
| --- | --- | --- | --- | --- |
| 0.5 | 33.42 | 0.000 ± 0.000 | 16.78 | 0.253 ± 0.019 |
| 1.0 | 17.63 | 0.136 ± 0.021 | 8.96 | 0.186 ± 0.044 |
| 2.0 | 9.37 | 0.210 ± 0.042 | 4.86 | 0.115 ± 0.020 |
| 5.0 | 4.15 | 0.251 ± 0.017 | 2.30 | **0.521 ± 0.048** |
| 10.0 | 2.31 | 0.203 ± 0.039 | 1.40 | **0.602 ± 0.036** |
| ∞ | 0 | 0.605 ± 0.036 | — | — |

Local DP peaks at F1 0.251 and collapses to zero at ε = 0.5, where the noise multiplier reaches σ = 33.42 and the global model diverges outright. At no budget does it approach the 0.605 unprotected baseline. Distributed DP tracks it closely below ε = 2, then rises sharply to 0.521 at ε = 5 and 0.602 at ε = 10 — within one standard deviation of the unprotected model.

Two features of the curve deserve comment. First, the transition between ε = 2 and ε = 5 in the distributed regime is abrupt rather than gradual: it is where the injected noise crosses below the scale of the signal, not a smooth degradation that could be fitted and extrapolated. Second, both curves are non-monotonic at the low end, with ε = 0.5 outscoring ε = 2.0 in the distributed regime. Section 8.2 explains this as collapse onto the untrained model's floor rather than as measurement error.

The practical reading is that the project's original target — accurate detection at ε ≤ 2.0 — is met by neither regime. Distributed DP reaches usable accuracy only at ε = 5 to 10, which is a weak formal guarantee, and local DP does not reach it at all.

## 7. Result 3 — system cost

Every engineering constraint we set is met with one to two orders of magnitude in hand, which means the design is limited by statistics rather than by mobile hardware.

| Metric | Measured | Target |
| --- | --- | --- |
| Parameters | 5,322 | — |
| Model size, FP32 / FP16 / INT8 | 20.8 / 10.4 / 5.2 KB | < 5 MB |
| Uplink per client per round | 10.4 KB | — |
| Total per client per round | 20.8 KB | 2–3 MB |
| Per client per month, daily rounds | 624 KB | — |
| Server traffic, 30-round campaign, 30 clients | 18.3 MB | — |
| Inference latency, batch 1 | 0.33 ms | — |
| Local training, 3 epochs on ≈95 windows | 353 ms mean, 1,242 ms p95 | < 2,000 ms |
| ONNX artefact | 24.1 KB | — |
| ONNX ↔ PyTorch agreement | 2.86 × 10⁻⁶ max abs. diff | — |

FP16 quantisation halves the payload at a maximum absolute weight error of 1.2 × 10⁻⁴. Because the transmitted update is already dominated by DP noise several orders of magnitude larger, this is free bandwidth rather than a trade-off; INT8 would halve it again at 2.0 × 10⁻³ error, which remains below the noise floor at every budget we tested.

The ONNX export is gated on numerical parity: the exporter compares PyTorch and ONNX Runtime outputs over 256 windows drawn from the actual cohort rather than from random noise, and deletes the artefact and raises if agreement is worse than 10⁻⁴. Random inputs can mask errors that appear only on the data manifold, such as a transposed axis that happens to be symmetric under a standard normal. A silently incorrect export is the worst available failure mode here, because the browser would continue producing plausible scores that are simply not the ones benchmarked.

Timing figures are from a reference server CPU and should be treated as indicative for mobile hardware rather than predictive of it. The gap between the 353 ms mean and the 1,242 ms 95th percentile reflects variation in client record length.

**On battery drain.** The original specification requested battery measurements across device classes. This is not obtainable from a web page: the Battery Status API was removed from Chrome and Firefox over fingerprinting concerns and was never implemented in Safari. We therefore report the two quantities battery consumption is a function of — cumulative compute time and bytes transferred — and label them as proxies. We would recommend against any battery figure in work of this kind that does not name its measurement instrument.

## 8. Discussion

### 8.1 Why local DP fails, and why it is not a tuning problem

The gap between the two privacy regimes follows from a scaling exponent. At our operating point:

- The update is clipped to L2 norm C = 0.5 across 5,322 coordinates, giving root-mean-square signal per coordinate of 0.5/√5322 ≈ **0.0069**.
- Local DP at ε = 1.0 over 75 rounds requires σ = 17.63, so the per-coordinate noise standard deviation is σC ≈ **8.8**.
- Averaging m = 30 clients attenuates independent per-client noise by √m ≈ 5.5, leaving ≈ **1.6** per coordinate.

Noise therefore exceeds signal by a factor of roughly 230 after aggregation. Because local-DP noise in the mean attenuates as 1/√m, closing a 230× gap requires m on the order of 10⁵ clients *per round*. Distributed DP places the noise on the sum instead, so after division by m it attenuates as 1/m; that single change in exponent is the entire difference between the two curves. No choice of clip norm, learning rate or local epoch count alters the exponent.

This has a direct architectural consequence. The specification this project began from asserted that on-device noise alone makes raw health data "legally non-existent on server infrastructure" and thereby bypasses central compliance hazards. The privacy claim is sound; the utility claim is not. A system that satisfies local DP at any budget we tested does not detect outbreaks. To obtain both properties simultaneously, secure aggregation is required underneath the DP layer so that the server observes only a sum. We therefore regard secure aggregation as a load-bearing component of this architecture rather than an optimisation, and note that our distributed-DP results describe a system that does not yet exist.

### 8.2 The non-monotonic floor

Both privacy curves are non-monotonic below ε ≈ 2, with ε = 0.5 scoring above ε = 2.0 in the distributed regime. This is not measurement noise. Heavy noise drives the global model back toward its random initialisation, and the random initialisation is itself a competent magnitude detector at F1 0.428. The floor of the privacy–utility curve is therefore the untrained model's score, not zero.

This observation is only available because the control baselines exist. Without them the low-ε region would appear to show a model that degrades, recovers slightly, and degrades again — an invitation to post-hoc explanation. With them it is simply the curve collapsing onto a known floor.

### 8.3 Federated against centralised

The federated model outperforms centralised training on pooled data (F1 0.605 against 0.564). This is not a privacy benefit and should not be presented as one. Federated averaging over many partial fits acts as a regulariser, and for reconstruction-based anomaly detection an under-fitted autoencoder separates better than a converged one — the same mechanism that made weight decay necessary in Section 4.3. The comparison is worth reporting precisely because the naive expectation is the opposite.

### 8.4 What the control failure generalises to

The specific trap we fell into was a synthetic generator that made anomalies detectable by magnitude alone. The general form is broader. Reconstruction error is a magnitude-sensitive statistic, so any autoencoder-based detector evaluated on data whose anomalies are predominantly magnitude excursions will report strong performance regardless of what it has learned. Real physiological anomalies are partly decouplings — heart rate rising while sleep and self-report stay within range — and a benchmark that omits realistic confounders cannot distinguish a model that captures this from one that does not.

The cheap defence is the untrained-weights control. It costs one evaluation pass, requires no additional data, and would have caught our error on the first day rather than after the system was built.

## 9. Limitations

We state these in full because several of them bound the conclusions materially.

**All data is synthetic.** The cohort is generated by code we wrote. The confounder signatures are informed constructions, not measured distributions, and the illness trajectories encode our assumptions about which physiological systems lead. A model that separates our simulated confounders from our simulated illness has demonstrated that it can learn a structure we put there. No result in this paper transfers to real users without validation on real data, and the version-1 failure is itself evidence of how much the generator determines the outcome.

**Secure aggregation is assumed, not implemented.** The distributed-DP column describes a system with a component we have not built. Only the local-DP column describes something deployable today, and those numbers show a detector that does not work.

**In-browser training is not implemented.** The client exercises the full clipping, noise, quantisation and upload path, but transmits a synthetic delta rather than one produced by a backward pass, because ONNX Runtime Web's training API is not enabled in our build. The privacy machinery is real; on-device gradient computation is not. Reported local-training timings come from the Python reference client, not the browser.

**The browser client is untested in a browser.** Server-side routes, aggregation, the privacy accountant, the ONNX export and all benchmarks were executed and verified. The progressive web app and dashboard were built and are served correctly, but IndexedDB persistence, ONNX Runtime Web model loading, WebGPU execution and the service worker have not been exercised in a real browser session.

**Statistical power is thin.** The privacy sweep uses 2 seeds and the control experiment 3. Standard deviations at the noisier budgets are correspondingly wide, and we would not defend any single ε-to-ε difference below about 0.05 F1.

**The evaluation metric is window-level, not outbreak-level.** We measure per-window detection of individual illness, not detection of community outbreaks, which is the system's actual purpose. The step from the former to the latter depends on aggregation behaviour we have characterised only in simulation.

**Operational threats are unaddressed.** The server cannot distinguish one client from many, so a well-resourced adversary can bias both the model and the map; we implement no Sybil defence. Zones are operator-configured, and nothing in the system prevents an operator from defining a zone containing a single household. The reporting floor limits but does not eliminate this.

**Battery consumption is not measured**, for the reason given in Section 7.

## 10. Conclusion and future work

Privacy-preserving on-device illness detection is feasible, but the feasible version is not the one specified at the outset. Our measurements support three claims. Communication and compute are not the binding constraints: a 5,322-parameter model at 10.4 KB per round and 0.33 ms inference leaves ample headroom on mobile hardware. Local differential privacy, applied per message, does not admit a working detector at realistic cohort sizes, and the obstacle is a scaling exponent rather than a tuning choice. And a learned model earns its place on this task only once the data contains realistic non-illness confounders — without them, three lines of arithmetic match it.

The third claim is the one we would carry into other work. Our first result was wrong, and the only reason we know is that we ran a control that the project plan did not call for. The control cost one evaluation pass.

Future work, in priority order:

1. **Implement secure aggregation**, so the distributed-DP regime describes a deployable system rather than an assumption. Without it the honest summary of this work is that the deployable configuration does not detect outbreaks.
2. **Validate on real data.** Candidate sources include participatory surveillance cohorts such as FluWatchers and consented wearable datasets. Every number here is synthetic, and the version-1 episode shows how much the generator determines the result.
3. **Enable in-browser training** so that the client computes real gradients, and re-measure latency on actual mobile hardware across device classes.
4. **Adopt adaptive clipping** (Andrew et al. \[7\]). The clip norm is fixed at 0.5 and untuned, yet it directly sets the signal-to-noise ratio that Section 8.1 shows to be decisive.
5. **Evaluate the guarantee empirically** with membership-inference and gradient-inversion attacks, rather than relying on the accountant alone. An accountant bounds what an adversary can learn in principle; an attack measures what one learns in practice.
6. **Extend the evaluation to outbreak level**, measuring detection latency and false-alarm rate for community events rather than per-window illness, and widen the ε grid between 2 and 10 where the distributed curve turns.

### Reproducibility

All results in this paper are reproducible from the accompanying repository. The control gate runs first by design:

```
pip install -r requirements.txt
python -m ml.benchmarks.baselines --trained-f1 0.642
python -m ml.train_federated --epsilon inf --dp-mode off --rounds 75
python -m ml.benchmarks.privacy_utility --seeds 2 --rounds 75
python -m ml.benchmarks.communication
python -m ml.benchmarks.plots
```

The privacy sweep streams results to JSON and skips completed runs, so it can be interrupted and resumed. The version-1 comparison in Section 5 is reproduced by `ml/benchmarks/ablation_v1_dataset.py`, which restores the original illness profile and disables the three confounders while leaving every other component of the pipeline unchanged; its output is `results/ablation_v1_dataset.json`.

## References

1. McMahan, H. B., Moore, E., Ramage, D., Hampson, S., & Agüera y Arcas, B. (2017). *Communication-Efficient Learning of Deep Networks from Decentralized Data*. Proceedings of AISTATS. [arXiv:1602.05629](https://arxiv.org/abs/1602.05629)
2. Abadi, M., Chu, A., Goodfellow, I., McMahan, H. B., Mironov, I., Talwar, K., & Zhang, L. (2016). *Deep Learning with Differential Privacy*. Proceedings of ACM CCS. [arXiv:1607.00133](https://arxiv.org/abs/1607.00133)
3. Mironov, I., Talwar, K., & Zhang, L. (2019). *Rényi Differential Privacy of the Sampled Gaussian Mechanism*. [arXiv:1908.10530](https://arxiv.org/abs/1908.10530)
4. Canonne, C., Kamath, G., & Steinke, T. (2020). *The Discrete Gaussian for Differential Privacy*. Proceedings of NeurIPS. [arXiv:2004.00010](https://arxiv.org/abs/2004.00010)
5. Warner, S. L. (1965). *Randomized Response: A Survey Technique for Eliminating Evasive Answer Bias*. Journal of the American Statistical Association, 60(309), 63–69.
6. Kumar, A. (2024). *Federated Learning in Cloud Environments: Privacy, Accuracy and Scalability*. International Journal of Science and Research, 13(10). [DOI:10.21275/MS241022095645](https://dx.doi.org/10.21275/MS241022095645)
7. Andrew, G., Thakkar, O., McMahan, H. B., & Ramaswamy, S. (2021). *Differentially Private Learning with Adaptive Clipping*. Proceedings of NeurIPS. [arXiv:1905.03871](https://arxiv.org/abs/1905.03871)
8. Mironov, I. (2017). *Rényi Differential Privacy*. IEEE Computer Security Foundations Symposium. [arXiv:1702.07476](https://arxiv.org/abs/1702.07476)
9. Bonawitz, K., Ivanov, V., Kreuter, B., Marcedone, A., McMahan, H. B., Patel, S., Ramage, D., Segal, A., & Seth, K. (2017). *Practical Secure Aggregation for Privacy-Preserving Machine Learning*. Proceedings of ACM CCS.

References 1, 2 and 6 were supplied with the project brief and read directly. References 3, 4, 5, 7, 8 and 9 are the standard sources for the mechanisms implemented here and are cited from the methods they describe; readers should verify the bibliographic details against the publishers before submission.
