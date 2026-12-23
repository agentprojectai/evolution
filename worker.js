// Minimal Worker entry point: serves the static dashboard in ./docs
// (bound as the ASSETS asset store via wrangler.toml). Unknown extensionless
// paths fall back to index.html; real files (dashboard_data.json, app.js,
// ...) are served as-is. This makes the plain `wrangler deploy` command —
// Cloudflare's Workers Builds default — work with zero build settings.
export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const res = await env.STATIC_ASSETS.fetch(request);
    if (res.status === 404 && !url.pathname.includes(".")) {
      return env.STATIC_ASSETS.fetch(new Request(new URL("/index.html", url.origin), request));
    }
    return res;
  },
};
