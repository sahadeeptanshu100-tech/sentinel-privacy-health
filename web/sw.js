/**
 * Service worker.
 *
 * Caches the shell and the ONNX model so the app works offline. Note what is
 * NOT here: no background sync of health data, no push registration, no fetch
 * interception of API endpoints. Uploads happen only when the user taps a
 * button in the foreground, so there is no code path that ships data while the
 * app is closed.
 */
const CACHE = 'sentinel-v1';
const SHELL = [
  './', './index.html', './app.js', './sentinel.js',
  './manifest.webmanifest',
  './public/model/sentinel_ae.onnx',
  './public/model/sentinel_ae_meta.json',
];

self.addEventListener('install', (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(SHELL)).then(() => self.skipWaiting()));
});

self.addEventListener('activate', (e) => {
  e.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', (e) => {
  const url = new URL(e.request.url);
  // Never cache API traffic: a stale global model would be trained against,
  // and a replayed signal report would corrupt the zone estimate.
  if (url.pathname.startsWith('/api/')) return;
  e.respondWith(
    caches.match(e.request).then((hit) => hit || fetch(e.request).then((res) => {
      if (res.ok && e.request.method === 'GET') {
        const copy = res.clone();
        caches.open(CACHE).then((c) => c.put(e.request, copy));
      }
      return res;
    }).catch(() => caches.match('./index.html')))
  );
});
