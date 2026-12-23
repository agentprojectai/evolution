#!/usr/bin/env python3
"""Live observer server for the evolution sandbox.

Serves the dashboard and lets you *step the real simulation* from the page:
  python3 server.py [--port 8000] [--host 0.0.0.0]

Stdlib only — no dependencies.  State is loaded from world/world_state.json
(or a fresh generation-0 world of pure single cells) and every step/reset is
persisted back through the same snapshot writer the GitHub Actions
aggregator uses, so the live preview and the Actions world stay one world.
"""
import argparse
import json
import mimetypes
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from evolution.engine import World, load_config
from evolution.report import append_trace, build_dashboard_data, write_snapshot
from evolution_v2.report import build_v2_dashboard
from evolution_v2.sandbox import WorldV2

ROOT = os.path.dirname(os.path.abspath(__file__))
STATE = os.path.join(ROOT, "world", "world_state.json")
LOCK = threading.Lock()
CONFIG = load_config(os.path.join(ROOT, "world_config.json"))


def load_world() -> World:
    if os.path.exists(STATE):
        with open(STATE) as fh:
            state = json.load(fh)
        return World.from_state(state, seed=int(CONFIG.get("seed", 42)) + state.get("generation", 0))
    return World(CONFIG, int(CONFIG.get("seed", 42)))


WORLD = load_world()


def dashboard_payload():
    with LOCK:
        return build_dashboard_data(WORLD.to_state())


def v2_payload():
    """Same-page v2 panel data, built from the committed v2 world state."""
    path = os.path.join(ROOT, "v2_world", "state.json")
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        world2 = WorldV2.from_state(json.load(fh), seed=42)
    return build_v2_dashboard(world2)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # keep console quiet-ish
        pass

    def _send(self, code, body: bytes, ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj).encode(), "application/json")

    def _file(self, path):
        if not os.path.isfile(path):
            self._json({"error": "not found", "path": path}, 404)
            return
        ctype, _ = mimetypes.guess_type(path)
        with open(path, "rb") as fh:
            self._send(200, fh.read(), ctype or "application/octet-stream")

    def do_GET(self):
        routes = {
            "/": "dashboard/index.html",
            "/index.html": "dashboard/index.html",
            "/app.js": "dashboard/app.js",
            "/style.css": "dashboard/style.css",
        }
        if self.path in routes:
            self._file(os.path.join(ROOT, routes[self.path]))
        elif self.path == "/api/state":
            self._json(dashboard_payload())
        elif self.path == "/api/history":
            with LOCK:
                self._json({"history": WORLD.history})
        elif self.path == "/healthz":
            with LOCK:
                self._json({"ok": True, "generation": WORLD.generation, "pop": len(WORLD.organisms)})
        elif self.path in ("/world/dashboard_data.json", "/dashboard_data.json"):
            self._json(dashboard_payload())
        elif self.path == "/v2_data.json":
            payload2 = v2_payload()
            if payload2 is None:
                self._json({"error": "no v2 world yet"}, 404)
            else:
                self._json(payload2)
        elif self.path.startswith("/world/") and ".." not in self.path:
            self._file(os.path.join(ROOT, self.path.lstrip("/")))
        else:
            self._json({"error": "not found", "path": self.path}, 404)

    def do_POST(self):
        global WORLD
        length = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except Exception:
            body = {}
        if self.path == "/api/step":
            n = max(1, min(20, int(body.get("generations", 1))))
            with LOCK:
                rows = WORLD.run_generations(n)
                state = WORLD.to_state()
                write_snapshot(ROOT, state)
                append_trace(ROOT, rows)
                payload = build_dashboard_data(state)
            self._json({"rows": rows, "data": payload})
        elif self.path == "/api/reset":
            seed = int(body.get("seed", CONFIG.get("seed", 42)))
            cfg = dict(CONFIG); cfg["seed"] = seed
            with LOCK:
                WORLD = World(cfg, seed)
                trace = os.path.join(ROOT, "world", "history.jsonl")
                if os.path.exists(trace):
                    os.remove(trace)
                write_snapshot(ROOT, WORLD.to_state())
                payload = build_dashboard_data(WORLD.to_state())
            self._json({"data": payload})
        else:
            self._json({"error": "not found", "path": self.path}, 404)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Evolution observer on http://{args.host}:{args.port} "
          f"(generation {WORLD.generation}, pop {len(WORLD.organisms)})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
