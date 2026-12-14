# Copyright 2026 Igor Kriusov
# Licensed under the Apache License, Version 2.0
"""Galois Shadow Streaming: burst-resilient 1D & 2D transmission via |dx| * |dx'| >= 1."""

from __future__ import annotations

import functools
import math
import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import NearestNDInterpolator, griddata
from scipy.spatial import cKDTree

TAU = (1.0 + 5.0 ** 0.5) / 2.0
TAU_P = -1.0 / TAU
SQRT5 = 5.0 ** 0.5


@functools.lru_cache(maxsize=32)
def galois_shadow_1d(n: int) -> np.ndarray:
    """Exact Galois shadow coordinates c' = a + b*tau' for the first n points of 1D Z[tau]."""
    r = 1.0
    length = n * SQRT5 / (2.0 * r) * 1.12 + 4.0
    cs, cps = [], []
    b_lo = math.floor(-r / SQRT5) - 2
    b_hi = math.ceil((length + r) / SQRT5) + 3
    for b in range(b_lo, b_hi):
        alo = max(math.ceil(-b * TAU), math.ceil(-r - b * TAU_P))
        ahi = min(math.floor(length - b * TAU), math.floor(r - b * TAU_P))
        if ahi < alo:
            continue
        a = np.arange(alo, ahi + 1, dtype=np.float64)
        cs.append(a + b * TAU)
        cps.append(a + b * TAU_P)
    c = np.concatenate(cs)
    cp = np.concatenate(cps)
    idx = np.argsort(c)[:n]
    res = cp[idx]
    res.setflags(write=False)
    return res


def galois_order_1d(n: int) -> np.ndarray:
    """1D transmission permutation sorted by Galois shadow coordinate c'."""
    return np.argsort(galois_shadow_1d(n))


@functools.lru_cache(maxsize=16)
def galois_orders_2d(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    """Two 2D transmission orders derived from Z[tau]^2 shadow space:
      - ord_radius: sorted by shadow ball radius |s|^2 = sx^2 + sy^2 (optimal for progressive prefix)
      - ord_morton: 2D Morton Z-curve in shadow space (optimal for arbitrary mid-stream slices)
    """
    sy = galois_shadow_1d(h)
    sx = galois_shadow_1d(w)
    SY, SX = np.meshgrid(sy, sx, indexing="ij")
    ord_radius = np.argsort((SX * SX + SY * SY).ravel())

    ix = np.floor((SX.ravel() - SX.min()) / (SX.max() - SX.min() + 1e-12) * 1023.999).astype(np.uint32)
    iy = np.floor((SY.ravel() - SY.min()) / (SY.max() - SY.min() + 1e-12) * 1023.999).astype(np.uint32)
    morton = np.zeros_like(ix)
    for bit in range(10):
        morton |= ((ix >> bit) & 1) << (2 * bit)
        morton |= ((iy >> bit) & 1) << (2 * bit + 1)
    ord_morton = np.argsort(morton, kind="stable")
    ord_radius.setflags(write=False)
    ord_morton.setflags(write=False)
    return ord_radius, ord_morton


def make_demo_image(h: int = 160, w: int = 160) -> np.ndarray:
    """Built-in RGB test scene: ringed planet, moon, nebula gradient & fine waves."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64) / float(max(h, w))
    cx, cy = 0.50 * (w / max(h, w)), 0.48 * (h / max(h, w))
    r_main = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    r_moon = np.sqrt((xx - cx * 0.48) ** 2 + (yy - cy * 0.54) ** 2)

    dx, dy = xx - cx, yy - cy
    u = dx * 0.90 + dy * 0.44
    v = -dx * 0.44 + dy * 0.90
    r_ring = np.sqrt((u / 0.38) ** 2 + (v / 0.13) ** 2)
    ring = np.exp(-((r_ring - 1.0) / 0.11) ** 2)

    planet = 1.0 / (1.0 + np.exp((r_main - 0.20) / 0.008))
    shade = np.clip(0.35 + 0.85 * ((xx - cx * 0.76) * 1.9 - (yy - cy * 1.12) * 1.2), 0.12, 1.15)
    bands = 0.5 + 0.5 * np.sin(2.0 * math.pi * (yy * 14.0 + 0.25 * np.sin(2.0 * math.pi * xx * 3.0)))
    moon = 1.0 / (1.0 + np.exp((r_moon - 0.085) / 0.006))

    bg_r = 0.06 + 0.14 * np.exp(-((xx - 0.78) ** 2 + (yy - 0.22) ** 2) / 0.09)
    bg_g = 0.09 + 0.16 * np.exp(-((xx - 0.25) ** 2 + (yy - 0.78) ** 2) / 0.11)
    bg_b = 0.18 + 0.22 * (1.0 - yy) + 0.08 * np.sin(2.0 * math.pi * xx * 6.0) * np.cos(2.0 * math.pi * yy * 6.0)

    R = bg_r * (1 - planet) + planet * shade * (0.78 + 0.20 * bands)
    G = bg_g * (1 - planet) + planet * shade * (0.44 + 0.28 * bands)
    B = bg_b * (1 - planet) + planet * shade * (0.28 + 0.18 * (1 - bands))

    ring_vis = ring * np.where(v > 0, 1.0, 1.0 - planet)
    R = np.clip(R + ring_vis * 0.78, 0, 1)
    G = np.clip(G + ring_vis * 0.64, 0, 1)
    B = np.clip(B + ring_vis * 0.40, 0, 1)

    R = R * (1 - moon) + moon * 0.55
    G = G * (1 - moon) + moon * 0.85
    B = B * (1 - moon) + moon * 0.98
    return np.clip(np.stack([R, G, B], axis=-1), 0.0, 1.0)


def build_keep_mask(n: int, loss_pct: float, mode: str = "first", jam_period: int = 32) -> np.ndarray:
    """Return boolean mask of transmitted stream positions that SURVIVED the channel."""
    loss = float(loss_pct)
    if mode == "none" or loss <= 0.0:
        return np.ones(n, dtype=bool)
    keep_frac = max(0.015, min(1.0, 1.0 - loss / 100.0))
    k = max(8, int(round(keep_frac * n)))
    if k >= n:
        return np.ones(n, dtype=bool)
    idx = np.arange(n)
    if mode == "first":
        return idx < k
    if mode == "middle":
        start = max(0, (n - k) // 2)
        return (idx >= start) & (idx < start + k)
    if mode == "blackout":
        # Contiguous erasure in the middle; prefix + suffix survive
        drop = n - k
        start = max(0, (n - drop) // 2)
        return (idx < start) | (idx >= start + drop)
    if mode == "jammer":
        p = max(2, int(jam_period))
        keep_in_p = max(1, min(p - 1, int(round(keep_frac * p))))
        return (idx % p) < keep_in_p
    raise ValueError(f"Unknown mode: {mode}")


def reconstruct_2d(img: np.ndarray, order: np.ndarray, keep_tx_mask: np.ndarray) -> dict:
    """Reconstruct RGB image from surviving pixels using pure linear interpolation."""
    h, w, ch = img.shape
    n = h * w
    keep_phys = np.zeros(n, dtype=bool)
    keep_phys[order[keep_tx_mask]] = True

    yy, xx = np.mgrid[0:h, 0:w]
    pts_all = np.column_stack([yy.ravel(), xx.ravel()]).astype(np.float64)
    pts_k = pts_all[keep_phys]

    d_nn, _ = cKDTree(pts_k).query(pts_all, k=1)
    max_hole_r = float(d_nn.max())
    mean_hole_r = float(d_nn.mean())

    rec = np.empty((n, ch), dtype=np.float64)
    flat = img.reshape(n, ch)
    nn_interp = NearestNDInterpolator(pts_k, flat[keep_phys])
    for c_i in range(ch):
        v = griddata(pts_k, flat[keep_phys, c_i], pts_all, method="linear")
        nan = np.isnan(v)
        if nan.any():
            v[nan] = nn_interp(pts_all[nan])[:, c_i]
        rec[:, c_i] = np.clip(v, 0.0, 1.0)

    rec_img = rec.reshape(h, w, ch)
    rmse = float(np.sqrt(np.mean((rec_img - img) ** 2)))
    psnr = 20.0 * math.log10(1.0 / max(rmse, 1e-12))
    return {
        "image": rec_img,
        "max_hole_r": max_hole_r,
        "mean_hole_r": mean_hole_r,
        "rmse": rmse,
        "psnr": psnr,
        "kept": int(keep_phys.sum()),
        "total": n,
    }


def load_image_array(path_or_file, max_side: int = 160) -> np.ndarray:
    """Load any user image (PNG/JPG/WebP/BMP) as float64 RGB [0, 1], scaled to max_side."""
    im = Image.open(path_or_file).convert("RGB")
    w, h = im.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        im = im.resize((max(16, int(round(w * scale))), max(16, int(round(h * scale)))), Image.Resampling.LANCZOS)
    return np.asarray(im, dtype=np.float64) / 255.0


def run_stream_experiment(
    img: np.ndarray,
    loss_pct: float = 88.0,
    mode: str = "first",
    jam_period: int = 32,
    seed: int = 42,
) -> dict:
    """Run side-by-side comparison of Raw, Block 8x8, Random, Galois |s|<=r and Galois Z[tau]^2."""
    h, w, _ = img.shape
    n = h * w
    ord_rad, ord_morton = galois_orders_2d(h, w)
    rng = np.random.default_rng(seed)
    yy_i, xx_i = np.mgrid[0:h, 0:w]
    orders = {
        "raw": ("Raw Raster", np.arange(n)),
        "block": ("Block 8x8", np.argsort(((yy_i % 8) * 8 + (xx_i % 8)).ravel(), kind="stable")),
        "random": ("Random", rng.permutation(n)),
        "galois_rad": ("Galois |s|<=r", ord_rad),
        "galois_morton": ("Galois Z[tau]^2", ord_morton),
    }
    keep_mask = build_keep_mask(n, loss_pct=loss_pct, mode=mode, jam_period=jam_period)
    results = {}
    for key, (label, order) in orders.items():
        r = reconstruct_2d(img, order, keep_mask)
        r["label"] = label
        results[key] = r
    return {
        "original": img,
        "width": w,
        "height": h,
        "loss_pct": float(loss_pct),
        "keep_pct": round(100.0 * float(keep_mask.mean()), 2),
        "mode": mode,
        "results": results,
    }


def make_comparison_strip(exp: dict) -> Image.Image:
    """Render a clean side-by-side PNG strip from run_stream_experiment()."""
    orig = exp["original"]
    h, w, _ = orig.shape
    keys = ["raw", "block", "random", "galois_rad", "galois_morton"]
    pad, hdr, ftr = 10, 26, 36
    cols = 1 + len(keys)
    canvas = Image.new("RGB", (cols * (w + pad) + pad, h + hdr + ftr + 2 * pad), (11, 15, 20))
    draw = ImageDraw.Draw(canvas)

    panels = [("Original (100%)", orig, None)] + [
        (exp["results"][k]["label"], exp["results"][k]["image"], exp["results"][k]) for k in keys
    ]
    for i, (title, arr, meta) in enumerate(panels):
        x0 = pad + i * (w + pad)
        y0 = pad
        is_g = "Galois" in title
        t_col = (245, 158, 11) if is_g else (215, 224, 236)
        draw.text((x0 + 2, y0 + 4), title, fill=t_col)
        im_u8 = Image.fromarray((np.clip(arr, 0.0, 1.0) * 255).astype(np.uint8))
        canvas.paste(im_u8, (x0, y0 + hdr))
        if is_g:
            draw.rectangle([x0 - 1, y0 + hdr - 1, x0 + w, y0 + hdr + h], outline=(245, 158, 11), width=2)
        if meta is None:
            draw.text((x0 + 2, y0 + hdr + h + 6), f"{w}x{h} RGB | {exp['keep_pct']}% kept", fill=(139, 148, 158))
        else:
            draw.text(
                (x0 + 2, y0 + hdr + h + 4),
                f"PSNR {meta['psnr']:.2f} dB\nhole {meta['max_hole_r']:.2f} px",
                fill=t_col,
            )
    return canvas
