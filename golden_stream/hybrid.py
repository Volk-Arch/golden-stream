# Copyright 2026 Igor Kriusov
# Licensed under the Apache License, Version 2.0
"""Hybrid transform coding + Galois shadow streaming.

Idea: split the image into a protected base layer (DCT block DCs / Haar LL thumbnail)
and detail coefficients spread by Galois shadow order. At equal bit budget the hybrid
keeps codec-level quality while degrading gracefully under contiguous channel loss.

Bit costs are ideal per-symbol entropy estimates (arithmetic-coding lower bound);
the tiny codebook is assumed known to both sides, like the Galois order itself.
"""

from __future__ import annotations

import math
import numpy as np
from scipy.fft import dctn, idctn
from scipy.interpolate import NearestNDInterpolator, griddata

from .galois import build_keep_mask, galois_orders_2d

_Q_LUMA = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99],
], dtype=np.float64)


def _pad_to(img: np.ndarray, mult: int) -> tuple[np.ndarray, tuple[int, int]]:
    h, w = img.shape[:2]
    H, W = math.ceil(h / mult) * mult, math.ceil(w / mult) * mult
    if (H, W) == (h, w):
        return img, (h, w)
    return np.pad(img, ((0, H - h), (0, W - w), (0, 0)), mode="edge"), (h, w)


def _entropy_costs(values: np.ndarray) -> np.ndarray:
    vals, counts = np.unique(values, return_counts=True)
    costs = -np.log2(counts / counts.sum())
    idx = np.searchsorted(vals, values)
    return np.maximum(costs[idx], 0.05)


def _zigzag_ac() -> list[int]:
    idx = []
    for s in range(15):
        if s % 2 == 0:
            r, c = min(s, 7), s - min(s, 7)
            while r >= 0 and c <= 7:
                idx.append(r * 8 + c)
                r -= 1
                c += 1
        else:
            c, r = min(s, 7), s - min(s, 7)
            while c >= 0 and r <= 7:
                idx.append(r * 8 + c)
                r += 1
                c -= 1
    return idx[1:]


def _interp_grid(grid: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Fill missing cells of a small (h, w, ch) grid from surviving ones."""
    h, w, ch = grid.shape
    if known.all():
        return grid
    if not known.any():
        return np.full_like(grid, 0.5)
    yy, xx = np.mgrid[0:h, 0:w]
    pts = np.column_stack([yy.ravel(), xx.ravel()]).astype(np.float64)
    pk = pts[known.ravel()]
    out = grid.copy()
    miss = ~known
    pm = pts[miss.ravel()]
    for c in range(ch):
        v = np.full(len(pm), np.nan)
        if len(pk) >= 3:
            try:
                v = griddata(pk, grid[known, c], pm, method="linear")
            except Exception:
                pass
        nan = np.isnan(v)
        if nan.any():
            nn = NearestNDInterpolator(pk, grid[known, c])
            v[nan] = nn(pm[nan])
        out[miss, c] = v
    return out


def _channel_survive(costs: np.ndarray, budget_bits: float, mode: str, loss_pct: float) -> tuple[np.ndarray, float]:
    """Truncate the ordered stream to the bit budget, then apply the impairment in bit space.

    costs: (n_symbols, 3) per-channel bit costs; a symbol survives only if all its bits survive.
    Returns a full-length symbol mask and the number of delivered bits.
    """
    sym_costs = costs.sum(axis=1)
    cum = np.concatenate([[0.0], np.cumsum(sym_costs)])
    k = int(np.searchsorted(cum, budget_bits, side="right") - 1)
    k = max(1, min(k, len(sym_costs)))
    ok = np.zeros(len(sym_costs), dtype=bool)
    if mode == "none" or loss_pct <= 0.0:
        ok[:k] = True
        return ok, float(cum[k])
    if mode == "jammer":
        # periodic jamming acts on stream symbols (period 32), like the pixel-level demo
        ok[:k] = build_keep_mask(k, loss_pct=loss_pct, mode="jammer")
    else:
        total_bits = max(1, int(round(cum[k])))
        starts = np.minimum(cum[:k].astype(np.int64), total_bits - 1)
        bitmask = build_keep_mask(total_bits, loss_pct=loss_pct, mode=mode)
        ok[:k] = np.logical_and.reduceat(bitmask, starts)
    return ok, float(sym_costs[ok].sum())


def _psnr(ref: np.ndarray, est: np.ndarray) -> tuple[float, float]:
    rmse = float(np.sqrt(np.mean((ref - est) ** 2)))
    return 20.0 * math.log10(1.0 / max(rmse, 1e-12)), rmse


# ---------------------------------------------------------------- DCT (JPEG-like)

def dct_encode(img: np.ndarray, quality: int = 65) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """Quantized 8x8 DCT coefficients, shape (bh, bw, 8, 8, 3)."""
    padded, orig = _pad_to(img, 8)
    H, W = padded.shape[:2]
    blocks = padded.reshape(H // 8, 8, W // 8, 8, 3).transpose(0, 2, 1, 3, 4) * 255.0
    coefs = dctn(blocks, axes=(-3, -2), norm="ortho")
    q = float(np.clip(quality, 1, 99))
    scale = 50.0 / q if q < 50 else (100.0 - q) / 50.0
    qt = np.maximum(1.0, np.round(_Q_LUMA * scale))
    return np.round(coefs / qt[..., None]).astype(np.int32), qt, orig


def _dct_stream(qc: np.ndarray, block_order: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Progressive stream: all DCs first (base layer), then AC bands; blocks shadow-ordered inside each band."""
    bh, bw = qc.shape[:2]
    nb = bh * bw
    flat = qc.reshape(nb, 64, 3)
    zz = _zigzag_ac()
    dc = flat[:, 0, :][block_order]
    ac = flat[:, zz, :][block_order].transpose(1, 0, 2).reshape(63 * nb, 3)
    values = np.concatenate([dc, ac], axis=0)
    costs = np.concatenate([_entropy_costs(dc.ravel()), _entropy_costs(ac.ravel())]).reshape(-1, 3)
    meta = {"bh": bh, "bw": bw, "nb": nb, "zz": zz, "order": block_order}
    return values, costs, meta


def _dct_decode(values: np.ndarray, surv: np.ndarray, meta: dict, qt: np.ndarray, orig: tuple[int, int]) -> np.ndarray:
    bh, bw, nb, zz = meta["bh"], meta["bw"], meta["nb"], meta["zz"]
    order = meta["order"]
    ch = values.shape[1]
    dc = np.zeros((nb, ch))
    dc_known = np.zeros(nb, dtype=bool)
    dc[order[surv[:nb]]] = values[:nb][surv[:nb]]
    dc_known[order] = surv[:nb]
    dc_grid = _interp_grid(dc.reshape(bh, bw, ch), dc_known.reshape(bh, bw)).reshape(nb, ch)
    ac = np.zeros((nb, 63, ch))
    ac_gal = np.zeros((63 * nb, ch))
    ac_gal[surv[nb:]] = values[nb:][surv[nb:]]
    ac[order] = ac_gal.reshape(63, nb, ch).transpose(1, 0, 2)
    flat = np.zeros((nb, 64, ch))
    flat[:, 0, :] = dc_grid
    flat[:, zz, :] = ac
    blocks = flat.reshape(bh, bw, 8, 8, ch) * qt[..., None]
    rec = idctn(blocks, axes=(-3, -2), norm="ortho") / 255.0
    H, W = bh * 8, bw * 8
    img = rec.transpose(0, 2, 1, 3, 4).reshape(H, W, ch)
    h, w = orig
    return np.clip(img[:h, :w], 0.0, 1.0)


# ---------------------------------------------------------------- Haar wavelet

def _haar_forward(ll: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    a, b = ll[:, 0::2], ll[:, 1::2]
    l, h = (a + b) / 2.0, (a - b) / 2.0
    a, b = l[0::2], l[1::2]
    ll2, lh = (a + b) / 2.0, (a - b) / 2.0
    a, b = h[0::2], h[1::2]
    hl, hh = (a + b) / 2.0, (a - b) / 2.0
    return ll2, (lh, hl, hh)


def _haar_inverse(ll: np.ndarray, det: tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    lh, hl, hh = det
    l = np.empty((ll.shape[0] * 2, ll.shape[1], ll.shape[2]), dtype=np.float64)
    l[0::2], l[1::2] = ll + lh, ll - lh
    h = np.empty_like(l)
    h[0::2], h[1::2] = hl + hh, hl - hh
    x = np.empty((l.shape[0], l.shape[1] * 2, ll.shape[2]), dtype=np.float64)
    x[:, 0::2], x[:, 1::2] = l + h, l - h
    return x


def _haar_stream(img: np.ndarray, levels: int, qstep: float) -> tuple[np.ndarray, np.ndarray, dict]:
    padded, orig = _pad_to(img, 2 ** levels)
    ll = padded
    det_all = []
    for _ in range(levels):
        ll, dets = _haar_forward(ll)
        det_all.append(dets)
    llq = np.round(ll * 255.0).astype(np.int32)
    llh, llw = llq.shape[:2]
    ord_ll, _ = galois_orders_2d(llh, llw)
    parts = [llq.reshape(-1, 3)[ord_ll]]
    metas = [("ll", (llh, llw), ord_ll)]
    for lev in range(levels - 1, -1, -1):
        for sub in det_all[lev]:
            shp = sub.shape
            dq = np.round(sub * 255.0 / qstep).astype(np.int32).reshape(-1, 3)
            o, _ = galois_orders_2d(shp[0], shp[1])
            parts.append(dq[o])
            metas.append(("det", shp, o))
    values = np.concatenate(parts, axis=0)
    n_ll = llh * llw
    costs = np.concatenate([_entropy_costs(values[:n_ll].ravel()),
                            _entropy_costs(values[n_ll:].ravel())]).reshape(-1, 3)
    return values, costs, {"metas": metas, "levels": levels, "qstep": qstep, "orig": orig, "n_ll": n_ll}


def _haar_decode(values: np.ndarray, surv: np.ndarray, meta: dict) -> np.ndarray:
    pos = 0
    ll = None
    dets: dict[int, list] = {}
    for mi, (kind, shp, order) in enumerate(meta["metas"]):
        cnt = shp[0] * shp[1]
        vals = values[pos:pos + cnt]
        ok = surv[pos:pos + cnt]
        pos += cnt
        grid = np.zeros((cnt, 3))
        known = np.zeros(cnt, dtype=bool)
        grid[order[ok]] = vals[ok]
        known[order] = ok
        if kind == "ll":
            ll = _interp_grid(grid.reshape(shp[0], shp[1], 3), known.reshape(shp[0], shp[1])) / 255.0
        else:
            lev = (mi - 1) // 3
            dets.setdefault(lev, []).append(grid.reshape(shp[0], shp[1], 3) * meta["qstep"] / 255.0)
    for lev in range(meta["levels"]):
        lh, hl, hh = dets[lev]
        ll = _haar_inverse(ll, (lh, hl, hh))
    h, w = meta["orig"]
    return np.clip(ll[:h, :w], 0.0, 1.0)


# ---------------------------------------------------------------- experiment

def run_hybrid_experiment(
    img: np.ndarray,
    budget_bpp: float = 2.0,
    mode: str = "blackout",
    loss_pct: float = 80.0,
    quality: int = 65,
    haar_levels: int = 3,
    haar_qstep: float = 3.0,
) -> dict:
    """Equal-bit-budget comparison: Raw+Galois vs DCT raster vs DCT+Galois vs Haar+Galois.

    Every stream is truncated to budget_bpp bits per pixel, then the channel impairment
    (none / blackout / middle / jammer) is applied in bit space.
    """
    h, w, ch = img.shape
    n = h * w
    budget_bits = float(budget_bpp) * n
    results = {}

    ord_rad, _ = galois_orders_2d(h, w)
    costs_raw = np.full((n, ch), 8.0)
    surv, eff = _channel_survive(costs_raw, budget_bits, mode, loss_pct)
    keep_phys = np.zeros(n, dtype=bool)
    keep_phys[ord_rad[surv]] = True
    rec_img = np.clip(_interp_grid(img, keep_phys.reshape(h, w)), 0.0, 1.0)
    psnr, rmse = _psnr(img, rec_img)
    results["raw_galois"] = {"label": "Raw pixels + Galois", "image": rec_img, "psnr": psnr, "rmse": rmse,
                             "eff_bpp": eff / n, "kept_pct": 100.0 * surv.mean()}

    qc, qt, orig = dct_encode(img, quality)
    bh, bw = qc.shape[:2]
    for key, label, border in [("dct_raster", "DCT progressive (raster)", np.arange(bh * bw)),
                               ("dct_galois", "DCT + Galois shadow", galois_orders_2d(bh, bw)[0])]:
        values, costs, meta = _dct_stream(qc, border)
        surv, eff = _channel_survive(costs, budget_bits, mode, loss_pct)
        rec = _dct_decode(values, surv, meta, qt, orig)
        psnr, rmse = _psnr(img, rec)
        results[key] = {"label": label, "image": rec, "psnr": psnr, "rmse": rmse,
                        "eff_bpp": eff / n, "kept_pct": 100.0 * surv.mean()}

    values, costs, meta = _haar_stream(img, haar_levels, haar_qstep)
    surv, eff = _channel_survive(costs, budget_bits, mode, loss_pct)
    rec = _haar_decode(values, surv, meta)
    psnr, rmse = _psnr(img, rec)
    results["haar_galois"] = {"label": "Haar wavelet + Galois", "image": rec, "psnr": psnr, "rmse": rmse,
                              "eff_bpp": eff / n, "kept_pct": 100.0 * surv.mean()}

    return {
        "original": img,
        "width": w,
        "height": h,
        "budget_bpp": float(budget_bpp),
        "mode": mode,
        "loss_pct": float(loss_pct),
        "results": results,
    }
