# Copyright 2026 Igor Kriusov
# Licensed under the Apache License, Version 2.0
"""Interactive browser studio for Golden Stream (upload your own photo + live QMC raytracing)."""

from __future__ import annotations

import base64
import io
import json
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

from .galois import load_image_array, make_comparison_strip, make_demo_image, run_stream_experiment
from .raytrace import run_raytrace_comparison

_UI_HTML = Path(__file__).with_name("ui.html")


def _arr_to_png_b64(arr: np.ndarray) -> str:
    im = Image.fromarray((np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _pil_to_png_b64(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send_json(self, obj: dict, code: int = 200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = _UI_HTML.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_error(404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(n) if n > 0 else b"{}"
        try:
            req = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            return self._send_json({"error": str(exc)}, 400)

        try:
            if self.path == "/api/stream":
                t0 = time.perf_counter()
                size = max(32, min(256, int(req.get("size", 128))))
                loss_pct = max(5.0, min(97.0, float(req.get("loss_pct", 90.0))))
                mode = str(req.get("mode", "first"))
                img_b64 = req.get("image_b64")
                if img_b64:
                    img = load_image_array(io.BytesIO(base64.b64decode(img_b64)), max_side=size)
                else:
                    img = make_demo_image(size, size)
                exp = run_stream_experiment(img, loss_pct=loss_pct, mode=mode)
                strip = make_comparison_strip(exp)
                panels = []
                for key in ("raw", "block", "random", "galois_rad", "galois_morton"):
                    v = exp["results"][key]
                    panels.append({
                        "key": key,
                        "label": v["label"],
                        "psnr": v["psnr"],
                        "rmse": v["rmse"],
                        "max_hole_r": v["max_hole_r"],
                        "image_b64": _arr_to_png_b64(v["image"]),
                    })
                return self._send_json({
                    "width": exp["width"],
                    "height": exp["height"],
                    "keep_pct": exp["keep_pct"],
                    "original_b64": _arr_to_png_b64(exp["original"]),
                    "strip_b64": _pil_to_png_b64(strip),
                    "panels": panels,
                    "ms": (time.perf_counter() - t0) * 1000.0,
                })

            if self.path == "/api/raytrace":
                w = max(80, min(400, int(req.get("width", 240))))
                h = max(60, min(300, int(req.get("height", 160))))
                spp = max(4, min(128, int(req.get("spp", 16))))
                spp_r = max(4, min(128, int(req.get("spp_random", spp))))
                spp_g = max(4, min(128, int(req.get("spp_grid", spp))))
                spp_gold = max(4, min(128, int(req.get("spp_golden", spp))))
                res = run_raytrace_comparison(
                    w=w,
                    h=h,
                    spp=spp,
                    ref_spp=max(128, max(spp_r, spp_g, spp_gold) * 2),
                    spp_random=spp_r,
                    spp_grid=spp_g,
                    spp_golden=spp_gold,
                )
                r = res["results"]
                gain = r["random"]["rmse"] / max(r["golden"]["rmse"], 1e-12)
                panels = []
                for key in ("random", "grid", "golden"):
                    v = r[key]
                    panels.append({
                        "key": key,
                        "label": v["label"],
                        "spp": v["spp"],
                        "psnr": v["psnr"],
                        "rmse": v["rmse"],
                        "ms": v["ms"],
                        "image_b64": _arr_to_png_b64(v["image"]),
                    })
                return self._send_json({
                    "width": res["width"],
                    "height": res["height"],
                    "ref_spp": res["ref_spp"],
                    "ref_b64": _arr_to_png_b64(res["reference"]),
                    "panels": panels,
                    "gain": gain,
                    "eq_random_spp": res["eq_random_spp"],
                    "eq_random_ms": res["eq_random_ms"],
                    "speedup_eq": res["speedup_eq"],
                })
        except Exception as exc:
            return self._send_json({"error": str(exc)}, 500)

        self.send_error(404)


def serve_ui(host: str = "127.0.0.1", port: int = 8780, open_browser: bool = True) -> None:
    srv = ThreadingHTTPServer((host, port), _Handler)
    url = f"http://{host}:{port}"
    print(f"Golden Stream Studio running at {url}  (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
