/* Auralis AI service worker — caches the PWA SHELL only.
   Patient data (WebSocket audio, /api/* requests) is NEVER cached. */
const CACHE = "auralis-shell-v7";
const SHELL = ["/", "/static/manifest.json", "/static/icon-192.png",
               "/static/icon-512.png"];

self.addEventListener("install", e => {
  e.waitUntil(caches.open(CACHE).then(c => c.addAll(SHELL)));
  self.skipWaiting();
});

self.addEventListener("activate", e => {
  e.waitUntil(caches.keys().then(keys =>
    Promise.all(keys.filter(k => k !== CACHE).map(k => caches.delete(k)))));
  self.clients.claim();
});

self.addEventListener("fetch", e => {
  const url = new URL(e.request.url);
  // never intercept API or WebSocket traffic — patient text must not be cached
  if (url.pathname.startsWith("/api/") || url.pathname.startsWith("/ws/")) return;
  if (e.request.method !== "GET") return;
  // network-first for the shell: always serve the latest code when online,
  // fall back to cache only when offline (no manual reload/unregister needed)
  e.respondWith(
    fetch(e.request).then(resp => {
      if (resp.ok && SHELL.includes(url.pathname)) {
        const copy = resp.clone();
        caches.open(CACHE).then(c => c.put(e.request, copy));
      }
      return resp;
    }).catch(() => caches.match(e.request).then(hit => hit || caches.match("/")))
  );
});
