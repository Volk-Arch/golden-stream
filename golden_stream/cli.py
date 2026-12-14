# Copyright 2026 Igor Kriusov
# Licensed under the Apache License, Version 2.0
"""CLI entry point: interactive browser UI, custom image test, raytracing, and benchmark."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from .app import serve_ui
from .galois import (
    build_keep_mask,
    galois_order_1d,
    load_image_array,
    make_comparison_strip,
    make_demo_image,
    run_stream_experiment,
)
from .raytrace import run_raytrace_comparison


def _run_1d_bench(n: int = 2048) -> None:
    t = np.linspace(0.0, 1.0, n, endpoint=False)
    sig = (
        0.55 * np.sin(2.0 * math.pi * 3.0 * t)
        + 0.30 * np.cos(2.0 * math.pi * 11.0 * t + 0.7)
        + 0.15 * np.sin(2.0 * math.pi * 23.0 * t)
    )
    rng = np.random.default_rng(42)
    b = 32
    block = np.argsort((np.arange(n) % b) * (n // b) + (np.arange(n) // b))
    orders = {"raw": np.arange(n), "block": block, "random": rng.permutation(n), "galois": galois_order_1d(n)}
    print(f"=== 1D Signal Benchmark (N={n}, plain np.interp, 0% parity) ===")
    for name, loss, mode in [
        ("50% blackout", 50.0, "blackout"),
        ("75% blackout", 75.0, "blackout"),
        ("90% blackout", 90.0, "blackout"),
        ("Jammer T=32 (50%)", 50.0, "jammer"),
    ]:
        km = build_keep_mask(n, loss_pct=loss, mode=mode, jam_period=32)
        parts = []
        for k, order in orders.items():
            keep_phys = np.zeros(n, dtype=bool)
            keep_phys[order[km]] = True
            idx = np.flatnonzero(keep_phys)
            rec = np.interp(np.arange(n), idx, sig[idx])
            rmse = float(np.sqrt(np.mean((rec - sig) ** 2)))
            psnr = 20.0 * math.log10(2.0 / max(rmse, 1e-12))
            max_gap = int(np.diff(np.concatenate([[-1], idx, [n]])).max() - 1)
            parts.append(f"{k}={max_gap:4d} ({psnr:4.1f}dB)")
        print(f"  {name:18s}: " + " | ".join(parts))


def main():
    p = argparse.ArgumentParser(description="Golden Stream — Galois Shadow Streaming & QMC Ray Tracing")
    sub = p.add_subparsers(dest="cmd")

    s_ui = sub.add_parser("ui", help="Launch interactive browser studio (upload your own photo + live raytracing)")
    s_ui.add_argument("--host", default="127.0.0.1")
    s_ui.add_argument("--port", type=int, default=8780)
    s_ui.add_argument("--no-browser", action="store_true")

    s_b = sub.add_parser("bench", help="Run full 1D + 2D + raytracing benchmark")
    s_b.add_argument("--size", type=int, default=128)
    s_b.add_argument("--spp", type=int, default=16)

    for alias in ("image", "stream"):
        s_img = sub.add_parser(alias, help="Test burst-loss image transmission on your own PNG/JPG or built-in demo")
        s_img.add_argument("path", nargs="?", default="", help="Optional path to PNG/JPG/WebP image")
        s_img.add_argument("--image", default="", help="Alternative flag for image path")
        s_img.add_argument("--drop", "--loss", dest="loss", type=float, default=90.0, help="Percent lost (default: 90)")
        s_img.add_argument("--mode", choices=["first", "prefix", "middle", "blackout", "jammer"], default="first")
        s_img.add_argument("--size", type=int, default=128, help="Max image side in pixels (default: 128)")
        s_img.add_argument("--out", default="galois_result.png", help="Output comparison PNG path")

    s_rt = sub.add_parser("raytrace", help="Compare Random MC, Grid, and Golden R2+Fibonacci soft-shadow ray tracing")
    s_rt.add_argument("--spp", type=int, default=16, help="Rays per pixel (default: 16)")
    s_rt.add_argument("--size", type=int, default=240, help="Image width (height = 2/3 width)")
    s_rt.add_argument("--out", default="", help="Optional output PNG path")

    args = p.parse_args()
    if args.cmd == "ui":
        serve_ui(host=args.host, port=args.port, open_browser=not args.no_browser)
        return

    if args.cmd == "bench":
        _run_1d_bench(2048)
        img = make_demo_image(args.size, args.size)
        for mode, loss in [("first", 92.0), ("middle", 88.0), ("blackout", 80.0)]:
            exp = run_stream_experiment(img, loss_pct=loss, mode=mode)
            print(f"\n=== 2D Image ({args.size}x{args.size}, mode={mode}, kept={exp['keep_pct']}%) ===")
            for k in ("raw", "block", "random", "galois_rad", "galois_morton"):
                v = exp["results"][k]
                print(f"  {v['label']:16s}: max_hole={v['max_hole_r']:6.2f} px  PSNR={v['psnr']:5.2f} dB")
        res = run_raytrace_comparison(w=240, h=160, spp=args.spp, ref_spp=128)
        r = res["results"]
        gain = r["random"]["rmse"] / max(r["golden"]["rmse"], 1e-12)
        print(f"\n=== 3D Raytracing (240x160, {args.spp} spp vs 128 spp ref) ===")
        for k in ("random", "grid", "golden"):
            v = r[k]
            print(f"  {v['label']:16s}: RMSE={v['rmse']:.4f}  PSNR={v['psnr']:5.2f} dB  ({v['ms']:.0f} ms)")
        print(f"  -> Golden vs Random: {gain:.2f}x lower RMSE (~{gain * gain:.1f}x fewer rays)")
        return

    if args.cmd == "raytrace":
        w = args.size
        h = max(40, int(round(w * 2 / 3)))
        res = run_raytrace_comparison(w=w, h=h, spp=args.spp)
        r = res["results"]
        gain = r["random"]["rmse"] / max(r["golden"]["rmse"], 1e-12)
        print(f"=== QMC Ray Tracing ({w}x{h}, {args.spp} spp vs {res['ref_spp']} spp ref) ===")
        for k in ("random", "grid", "golden"):
            v = r[k]
            print(f"  {v['label']:16s}: RMSE={v['rmse']:.4f}  PSNR={v['psnr']:5.2f} dB  ({v['ms']:.0f} ms)")
        print(f"  -> Golden vs Random: {gain:.2f}x lower RMSE (~{gain * gain:.1f}x fewer rays)")
        if args.out:
            from PIL import Image, ImageDraw
            pad, hdr = 8, 22
            panels = [("Ref", res["reference"]), ("Random MC", r["random"]["image"]), ("Grid", r["grid"]["image"]), ("Golden R2+Fib", r["golden"]["image"])]
            canvas = Image.new("RGB", (len(panels) * (w + pad) + pad, h + hdr + 2 * pad), (11, 15, 20))
            draw = ImageDraw.Draw(canvas)
            for i, (lbl, arr) in enumerate(panels):
                x0 = pad + i * (w + pad)
                draw.text((x0 + 2, pad + 3), lbl, fill=(245, 158, 11) if "Golden" in lbl else (215, 224, 236))
                canvas.paste(Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)), (x0, pad + hdr))
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            canvas.save(args.out)
            print(f"Saved raytrace strip -> {args.out}")
        return

    img_path = getattr(args, "path", "") or getattr(args, "image", "")
    loss = getattr(args, "loss", 90.0)
    mode = getattr(args, "mode", "first")
    if mode == "prefix":
        mode = "first"
    size = getattr(args, "size", 128)
    out = getattr(args, "out", "galois_result.png")

    if img_path and not Path(img_path).is_file():
        raise SystemExit(
            f"Image file not found: {img_path}\n"
            f"Pass an existing PNG/JPG/WebP path, or omit the path to run on the built-in demo:\n"
            f"  python run.py image --mode {mode} --drop {loss:g} --out {out}"
        )
    img = load_image_array(img_path, max_side=size) if img_path else make_demo_image(size, size)
    exp = run_stream_experiment(img, loss_pct=loss, mode=mode)
    print(f"=== Galois Shadow Streaming ({exp['width']}x{exp['height']}, mode={mode}, kept={exp['keep_pct']}%) ===")
    for k in ("raw", "block", "random", "galois_rad", "galois_morton"):
        v = exp["results"][k]
        print(f"  {v['label']:16s}: max_hole={v['max_hole_r']:6.2f} px  PSNR={v['psnr']:6.2f} dB")
    strip = make_comparison_strip(exp)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    strip.save(out)
    print(f"Saved comparison image -> {out}")


if __name__ == "__main__":
    main()
