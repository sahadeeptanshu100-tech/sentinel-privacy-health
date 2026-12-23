/**
 * Sentinel client.
 *
 * Everything in this file runs in the browser and is written on the assumption
 * that the user should be able to read it and verify the claim on the tin.
 *
 * The rule the code enforces: `fetch` and the WebSocket are called in exactly
 * three places, and each one sends only (a) a weight delta that was clipped and
 * noised locally, or (b) a single randomised bit. Raw logs are written to
 * IndexedDB and read back for training and scoring; there is no code path that
 * puts them on the network.
 */

const DB_NAME = 'sentinel';
const DB_VERSION = 1;
const STORE = 'entries';
const KV = 'kv';

/* ------------------------------------------------------------------ */
/* IndexedDB: the only place raw health data ever lives                */
/* ------------------------------------------------------------------ */

function openDB() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE)) {
        db.createObjectStore(STORE, { keyPath: 'date' });
      }
      if (!db.objectStoreNames.contains(KV)) {
        db.createObjectStore(KV);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function tx(store, mode, fn) {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const t = db.transaction(store, mode);
    const s = t.objectStore(store);
    const out = fn(s);
    t.oncomplete = () => resolve(out.result !== undefined ? out.result : out);
    t.onerror = () => reject(t.error);
  });
}

export const store = {
  putEntry: (e) => tx(STORE, 'readwrite', (s) => s.put(e)),
  allEntries: () => tx(STORE, 'readonly', (s) => s.getAll()),
  deleteAll: async () => {
    await tx(STORE, 'readwrite', (s) => s.clear());
    await tx(KV, 'readwrite', (s) => s.clear());
  },
  get: (k) => tx(KV, 'readonly', (s) => s.get(k)),
  set: (k, v) => tx(KV, 'readwrite', (s) => s.put(v, k)),
};

/* ------------------------------------------------------------------ */
/* Normalisation: personal, local, never transmitted                   */
/* ------------------------------------------------------------------ */

export class Normaliser {
  constructor(meta) {
    this.meta = meta;
    this.mu = null;
    this.sd = null;
  }

  /**
   * Fit on the user's first `calibration_days` of logs. The SD floor matters:
   * a user with no symptoms during calibration would otherwise get sd ~ 0 and
   * their first mild symptom would score as a z of several thousand.
   */
  fit(rows) {
    const n = Math.min(rows.length, this.meta.calibration_days);
    const F = this.meta.n_features;
    const mu = new Float32Array(F);
    const sd = new Float32Array(F);
    for (let f = 0; f < F; f++) {
      let s = 0;
      for (let i = 0; i < n; i++) s += rows[i][f];
      mu[f] = s / n;
      let v = 0;
      for (let i = 0; i < n; i++) v += (rows[i][f] - mu[f]) ** 2;
      sd[f] = Math.max(Math.sqrt(v / n), this.meta.sd_floor[f]);
    }
    this.mu = mu;
    this.sd = sd;
    return this;
  }

  apply(row) {
    const c = this.meta.clip_z;
    return row.map((v, f) =>
      Math.max(-c, Math.min(c, (v - this.mu[f]) / this.sd[f]))
    );
  }
}

/* ------------------------------------------------------------------ */
/* Windowing                                                           */
/* ------------------------------------------------------------------ */

export function toMatrix(entries, features) {
  return entries
    .slice()
    .sort((a, b) => a.date.localeCompare(b.date))
    .map((e) => features.map((f) => Number(e[f] ?? 0)));
}

/** Build (n, F, W) as a flat Float32Array in NCW order, matching the ONNX graph. */
export function windows(normRows, F, W) {
  const n = normRows.length - W + 1;
  if (n <= 0) return { data: new Float32Array(0), n: 0 };
  const data = new Float32Array(n * F * W);
  for (let i = 0; i < n; i++) {
    for (let f = 0; f < F; f++) {
      for (let t = 0; t < W; t++) {
        data[i * F * W + f * W + t] = normRows[i + t][f];
      }
    }
  }
  return { data, n };
}

/* ------------------------------------------------------------------ */
/* Scoring via ONNX Runtime Web                                        */
/* ------------------------------------------------------------------ */

export class Scorer {
  constructor(meta) {
    this.meta = meta;
    this.session = null;
    this.backend = null;
  }

  /** Prefer WebGPU, fall back to WASM. The fallback is not a nicety: WebGPU is
   *  still absent from many iOS builds, and a health tool that only works on
   *  new Android hardware is not a public health tool. */
  async init(modelUrl) {
    const providers = [];
    if ('gpu' in navigator) providers.push('webgpu');
    providers.push('wasm');
    for (const ep of providers) {
      try {
        this.session = await ort.InferenceSession.create(modelUrl, {
          executionProviders: [ep],
          graphOptimizationLevel: 'all',
        });
        this.backend = ep;
        return ep;
      } catch (err) {
        console.warn(`execution provider ${ep} unavailable:`, err.message);
      }
    }
    throw new Error('No usable ONNX execution provider in this browser.');
  }

  async score(flat, n) {
    const { n_features: F, window: W, input_name, output_name } = this.meta;
    const tensor = new ort.Tensor('float32', flat, [n, F, W]);
    const out = await this.session.run({ [input_name]: tensor });
    return Array.from(out[output_name].data);
  }
}

/* ------------------------------------------------------------------ */
/* Local decision: personal threshold                                  */
/* ------------------------------------------------------------------ */

export function healthyMask(entries) {
  // The device has no labels. Proxy: days with no meaningful self-report.
  return entries.map(
    (e) => Number(e.cough_count) < 3 && Number(e.sore_throat) < 1 && Number(e.fatigue) < 1
  );
}

export function threshold(healthyScores, k) {
  if (!healthyScores.length) return Infinity;
  const m = healthyScores.reduce((a, b) => a + b, 0) / healthyScores.length;
  const v =
    healthyScores.reduce((a, b) => a + (b - m) ** 2, 0) / healthyScores.length;
  return m + k * Math.sqrt(v);
}

/* ------------------------------------------------------------------ */
/* Differential privacy, client side                                   */
/* ------------------------------------------------------------------ */

/** Cryptographically seeded Gaussian. Math.random() is not suitable for a
 *  privacy mechanism: its output is predictable from a small amount of
 *  observed state, which would let an attacker subtract the noise back off. */
function gaussPair() {
  const buf = new Uint32Array(2);
  crypto.getRandomValues(buf);
  const u1 = (buf[0] + 1) / 4294967297;
  const u2 = (buf[1] + 1) / 4294967297;
  const r = Math.sqrt(-2 * Math.log(u1));
  return [r * Math.cos(2 * Math.PI * u2), r * Math.sin(2 * Math.PI * u2)];
}

export function gaussianNoise(size, scale) {
  const out = new Float32Array(size);
  for (let i = 0; i < size; i += 2) {
    const [a, b] = gaussPair();
    out[i] = a * scale;
    if (i + 1 < size) out[i + 1] = b * scale;
  }
  return out;
}

/** Clip to L2 ball of radius C, then add N(0, (sigma*C)^2). Clipping first is
 *  what makes the noise scale meaningful -- without it, sensitivity is
 *  unbounded and the epsilon is a decoration. */
export function privatise(delta, clipNorm, sigma) {
  let sq = 0;
  for (let i = 0; i < delta.length; i++) sq += delta[i] * delta[i];
  const norm = Math.sqrt(sq);
  const out = new Float32Array(delta.length);
  const factor = norm > clipNorm ? clipNorm / norm : 1;
  for (let i = 0; i < delta.length; i++) out[i] = delta[i] * factor;
  if (sigma > 0) {
    const noise = gaussianNoise(delta.length, sigma * clipNorm);
    for (let i = 0; i < out.length; i++) out[i] += noise[i];
  }
  return { update: out, preClipNorm: norm };
}

/** Randomised response for the one bit that reaches the public map. */
export function randomiseBit(bit, epsilon) {
  const p = Math.exp(epsilon) / (1 + Math.exp(epsilon));
  const buf = new Uint32Array(1);
  crypto.getRandomValues(buf);
  const u = buf[0] / 4294967296;
  return u < p ? Boolean(bit) : !bit;
}

/* ------------------------------------------------------------------ */
/* Wire format                                                         */
/* ------------------------------------------------------------------ */

export function toHexFP16(f32) {
  const half = new Uint16Array(f32.length);
  for (let i = 0; i < f32.length; i++) half[i] = f32ToF16(f32[i]);
  const bytes = new Uint8Array(half.buffer);
  let s = '';
  for (const b of bytes) s += b.toString(16).padStart(2, '0');
  return s;
}

export function fromHexFP16(hex) {
  const bytes = new Uint8Array(hex.length / 2);
  for (let i = 0; i < bytes.length; i++) {
    bytes[i] = parseInt(hex.substr(i * 2, 2), 16);
  }
  const half = new Uint16Array(bytes.buffer);
  const out = new Float32Array(half.length);
  for (let i = 0; i < half.length; i++) out[i] = f16ToF32(half[i]);
  return out;
}

const _f32 = new Float32Array(1);
const _u32 = new Uint32Array(_f32.buffer);

function f32ToF16(val) {
  _f32[0] = val;
  const x = _u32[0];
  const sign = (x >>> 16) & 0x8000;
  let exp = (x >>> 23) & 0xff;
  let man = x & 0x7fffff;
  if (exp === 0xff) return sign | 0x7c00 | (man ? 0x200 : 0); // Inf / NaN
  exp = exp - 127 + 15;
  if (exp >= 0x1f) return sign | 0x7c00; // overflow -> Inf
  if (exp <= 0) {
    if (exp < -10) return sign;
    man = (man | 0x800000) >>> (1 - exp);
    return sign | ((man + 0x1000) >>> 13);
  }
  return sign | (exp << 10) | ((man + 0x1000) >>> 13);
}

function f16ToF32(h) {
  const sign = (h & 0x8000) << 16;
  const exp = (h >>> 10) & 0x1f;
  const man = h & 0x3ff;
  if (exp === 0) {
    if (man === 0) {
      _u32[0] = sign;
      return _f32[0];
    }
    let e = -1, m = man;
    do { e++; m <<= 1; } while (!(m & 0x400));
    _u32[0] = sign | ((127 - 15 - e) << 23) | ((m & 0x3ff) << 13);
    return _f32[0];
  }
  if (exp === 0x1f) {
    _u32[0] = sign | 0x7f800000 | (man << 13);
    return _f32[0];
  }
  _u32[0] = sign | ((exp - 15 + 127) << 23) | (man << 13);
  return _f32[0];
}
