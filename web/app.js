/**
 * app.js — UI glue for the Sentinel PWA.
 *
 * Reads from IndexedDB, scores locally, and (only on explicit user action)
 * sends either a clipped+noised weight delta or a single randomised bit.
 * There is no automatic upload anywhere in this file.
 */

import {
  store, Normaliser, toMatrix, windows, Scorer,
  threshold, privatise, randomiseBit, toHexFP16,
} from './sentinel.js';

const API = location.origin;
const MODEL_URL = 'public/model/sentinel_ae.onnx';
const META_URL = 'public/model/sentinel_ae_meta.json';

const $ = (id) => document.getElementById(id);
const state = { meta: null, scorer: null, norm: null, sentBytes: 0, zone: 'ZONE-00' };

function log(msg, kind = '') {
  const tag = kind === 'out' ? 's' : kind === 'local' ? 'b' : 'span';
  const t = new Date().toLocaleTimeString();
  $('log').innerHTML = `<${tag}>${t}  ${msg}</${tag}>\n` + $('log').innerHTML;
}

/* ---------------- sliders ---------------- */
const SCALE = [
  ['hr', (v) => `${v} bpm`],
  ['sleep', (v) => `${Number(v).toFixed(1)} h`],
  ['temp', (v) => `${Number(v).toFixed(1)} °C`],
  ['cough', (v) => `${v}`],
  ['throat', (v) => ['none', 'mild', 'moderate', 'severe'][v]],
  ['fatigue', (v) => ['none', 'mild', 'moderate', 'severe'][v]],
];
for (const [id, fmt] of SCALE) {
  const el = $(id), out = $(`${id}-v`);
  const sync = () => { out.textContent = fmt(el.value); };
  el.addEventListener('input', sync);
  sync();
}

function readForm() {
  return {
    date: new Date().toISOString().slice(0, 10),
    resting_hr: +$('hr').value,
    sleep_hours: +$('sleep').value,
    temp_c: +$('temp').value,
    cough_count: +$('cough').value,
    sore_throat: +$('throat').value,
    fatigue: +$('fatigue').value,
    unwell: +$('throat').value >= 2 || +$('temp').value >= 37.8,
  };
}

/* ---------------- scoring ---------------- */
async function refresh() {
  const entries = await store.allEntries();
  $('n-entries').textContent = entries.length;
  $('n-sent').textContent = `${(state.sentBytes / 1024).toFixed(1)} KB`;

  if (!state.meta || !state.scorer) return;
  const { window: W, calibration_days: CAL, features, n_features: F, threshold_k } = state.meta;
  const need = Math.max(W, CAL);
  const ready = entries.length >= need;
  $('train').disabled = !ready;
  $('report').disabled = !ready;

  if (!ready) {
    $('score-label').textContent =
      `${entries.length} / ${need} days logged. Baseline needs the full calibration window.`;
    return;
  }

  const rows = toMatrix(entries, features);
  state.norm = new Normaliser(state.meta).fit(rows);
  const normRows = rows.map((r) => state.norm.apply(r));
  const { data, n } = windows(normRows, F, W);
  const scores = await state.scorer.score(data, n);

  // Healthy reference = windows whose last day the user did not flag as unwell.
  const sorted = entries.slice().sort((a, b) => a.date.localeCompare(b.date));
  const healthy = scores.filter((_, i) => !sorted[i + W - 1]?.unwell);
  const thr = threshold(healthy, threshold_k);
  const today = scores[scores.length - 1];
  const anomalous = today > thr;

  state.todayBit = anomalous;
  $('score').textContent = today.toFixed(3);
  $('score').className = `score ${anomalous ? 'high' : 'ok'}`;
  $('bar-fill').style.width = `${Math.min(100, (today / (thr * 1.6)) * 100)}%`;
  $('bar-fill').className = anomalous ? 'high' : '';
  $('bar-thr').style.left = `${100 / 1.6}%`;
  $('score-label').textContent = anomalous
    ? `Above your personal threshold (${thr.toFixed(3)}). A deviation from your baseline, not a diagnosis.`
    : `Within your normal range (threshold ${thr.toFixed(3)}).`;
}

/* ---------------- actions ---------------- */
$('save').addEventListener('click', async () => {
  await store.putEntry(readForm());
  log('entry written to IndexedDB — nothing sent', 'local');
  await refresh();
});

$('report').addEventListener('click', async () => {
  const eps = state.meta.signal_epsilon ?? 2.0;
  const raw = Boolean(state.todayBit);
  const bit = randomiseBit(raw, eps);
  try {
    const res = await fetch(`${API}/api/signal/report`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ zone: state.zone, bit, epsilon: eps }),
    });
    state.sentBytes += 1;
    log(res.ok
      ? `sent 1 bit (ε=${eps}${bit === raw ? '' : ', flipped'}) — deniable either way`
      : `signal rejected: ${res.status}`, 'out');
  } catch (e) {
    log(`server unreachable: ${e.message}`);
  }
  await refresh();
});

$('train').addEventListener('click', async () => {
  const btn = $('train');
  btn.disabled = true;
  try {
    const g = await (await fetch(`${API}/api/model/global`)).json();
    log(`fetched global model, round ${g.round}`, 'local');

    // NOTE: in-browser training needs a backward pass. ONNX Runtime Web's
    // training API is not enabled in this build, so this sends a synthetic
    // zero-mean delta to exercise the full clip -> noise -> quantise -> upload
    // path end to end. The privacy machinery below is the real implementation;
    // the gradient is not. Do not describe this as on-device training.
    const delta = new Float32Array(g.n_params);
    for (let i = 0; i < delta.length; i++) delta[i] = (Math.random() - 0.5) * 0.02;

    const sigma = state.meta.noise_multiplier ?? 3.87;
    const { update, preClipNorm } = privatise(delta, g.clip_norm, sigma);
    const hex = toHexFP16(update);
    const bytes = hex.length / 2;

    const res = await fetch(`${API}/api/model/update`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        weights_hex: hex,
        n_examples: (await store.allEntries()).length,
        round: g.round,
      }),
    });
    const j = await res.json();
    state.sentBytes += bytes;
    log(res.ok
      ? `sent ${(bytes / 1024).toFixed(1)} KB — clipped ${preClipNorm.toFixed(2)}→${g.clip_norm}, σ=${sigma} (${j.received}/${j.needed} this round)`
      : `update rejected: ${j.detail}`, 'out');
  } catch (e) {
    log(`server unreachable: ${e.message}`);
  }
  btn.disabled = false;
  await refresh();
});

$('seed').addEventListener('click', async () => {
  // Demo data mirrors the training cohort: personal baseline, workout and
  // short-sleep confounders, and one illness episode with staggered onset.
  const today = new Date();
  for (let i = 59; i >= 0; i--) {
    const d = new Date(today);
    d.setDate(d.getDate() - i);
    const g = () => (Math.random() + Math.random() + Math.random() - 1.5) * 2;
    let hr = 61 + g() * 2.5, sleep = 7.3 + g() * 0.7, temp = 36.7 + g() * 0.12;
    let cough = Math.max(0, Math.round(g() * 0.6)), throat = 0, fatigue = 0;

    if (Math.random() < 0.2) { hr += 8; sleep += 0.4; fatigue = 1; }
    else if (Math.random() < 0.1) { sleep -= 2.8; hr += 4; fatigue = 2; }

    const day = 59 - i;
    if (day >= 44 && day <= 51) {
      const t = (day - 44) / 7;
      hr += 9 * Math.exp(-((t - 0.18) ** 2) / 0.05);
      sleep -= 1.3 * Math.exp(-((t - 0.22) ** 2) / 0.06);
      temp += 0.9 * Math.exp(-((t - 0.42) ** 2) / 0.05);
      cough += Math.round(9 * Math.exp(-((t - 0.5) ** 2) / 0.09));
      throat = Math.round(1.8 * Math.exp(-((t - 0.4) ** 2) / 0.07));
      fatigue = Math.round(1.8 * Math.exp(-((t - 0.62) ** 2) / 0.14));
    }
    await store.putEntry({
      date: d.toISOString().slice(0, 10),
      resting_hr: Math.round(hr),
      sleep_hours: +Math.max(3, sleep).toFixed(1),
      temp_c: +temp.toFixed(1),
      cough_count: cough,
      sore_throat: throat,
      fatigue,
      unwell: throat >= 2 || temp >= 37.8,
    });
  }
  log('60 demo days written locally', 'local');
  await refresh();
});

$('wipe').addEventListener('click', async () => {
  if (!confirm('Erase all local health data on this device?')) return;
  await store.deleteAll();
  state.sentBytes = 0;
  log('IndexedDB cleared', 'local');
  await refresh();
});

/* ---------------- boot ---------------- */
(async () => {
  try {
    state.meta = await (await fetch(META_URL)).json();
    state.scorer = new Scorer(state.meta);
    const backend = await state.scorer.init(MODEL_URL);
    $('backend').textContent = backend === 'webgpu' ? 'WebGPU' : 'WASM fallback';
    log(`model loaded (${backend}), threshold k=${state.meta.threshold_k}`, 'local');
  } catch (e) {
    $('backend').textContent = 'unavailable';
    log(`model failed to load: ${e.message}`);
  }
  await refresh();
  if ('serviceWorker' in navigator) navigator.serviceWorker.register('sw.js').catch(() => {});
})();
