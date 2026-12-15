# Copyright 2026 Igor Kriusov
# Licensed under the Apache License, Version 2.0
"""Hybrid transform coding + Galois shadow streaming.

The image is split into a base layer (silhouette: DCT block DCs / 5-3 wavelet LL
thumbnail, coded as raw bytes) and detail coefficients coded with a real adaptive
arithmetic coder. The stream is packetized so every packet is independently
decodable; a packet touched by channel loss is lost whole, like in real codecs.

Base layer placement:
  - "first":  base packets at the head (fountain / prefix-optimal);
  - "spread": base packets interleaved evenly through the stream, so any mid-stream
    slice still catches a scattered part of the silhouette (join-anywhere).

Bit rates are byte-exact: measured from the actual encoded packet sizes.
"""

from __future__ import annotations

import math
import numpy as np
from scipy.fft import dctn, idctn
from scipy.interpolate import NearestNDInterpolator, griddata

from .galois import build_keep_mask, galois_orders_2d

PACKET_DETAIL = 512
PACKET_BASE = 16
ESC = 127
BIT0 = 128
BIT1 = 129
ALPHABET = 130
TOTAL_LIMIT = 8192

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


def _interp_grid(grid: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Fill missing cells of a small (h, w, ch) grid; known is (h, w) or per-channel (h, w, ch)."""
    h, w, ch = grid.shape
    if known.ndim == 2:
        known = np.repeat(known[:, :, None], ch, axis=2)
    if known.all():
        return grid
    yy, xx = np.mgrid[0:h, 0:w]
    pts = np.column_stack([yy.ravel(), xx.ravel()]).astype(np.float64)
    out = grid.copy()
    for c in range(ch):
        kc = known[:, :, c]
        if kc.all():
            continue
        if not kc.any():
            out[:, :, c] = 0.5
            continue
        pk = pts[kc.ravel()]
        pm = pts[~kc.ravel()]
        v = np.full(len(pm), np.nan)
        if len(pk) >= 3:
            try:
                v = griddata(pk, grid[kc, c], pm, method="linear")
            except Exception:
                pass
        nan = np.isnan(v)
        if nan.any():
            nn = NearestNDInterpolator(pk, grid[kc, c])
            v[nan] = nn(pm[nan])
        out[~kc, c] = v
    return out


def _psnr(ref: np.ndarray, est: np.ndarray) -> tuple[float, float]:
    rmse = float(np.sqrt(np.mean((ref - est) ** 2)))
    return 20.0 * math.log10(1.0 / max(rmse, 1e-12)), rmse


# ---------------------------------------------------------------- adaptive arithmetic coder

def _new_model():
    # light fixed prior (zero-peaked statistics), known to both sides like the Galois order;
    # kept small so the model adapts within a packet
    freq = np.ones(ALPHABET, dtype=np.int64)
    freq[0] = 64
    for z in range(1, ESC):
        freq[z] = max(1, 32 // z)
    freq[ESC] = 2
    cum = np.concatenate([[0], np.cumsum(freq)])
    return freq, cum


def _update_model(freq, cum, sym):
    freq[sym] += 1
    cum[sym + 1:] += 1
    if cum[-1] >= TOTAL_LIMIT:
        freq = np.maximum(freq // 2, 1)
        cum = np.concatenate([[0], np.cumsum(freq)])
    return freq, cum


class _ArithEncoder:
    def __init__(self):
        self.low = 0
        self.high = 0xFFFFFFFF
        self.under = 0
        self.bits = []

    def _emit(self, b):
        self.bits.append(b)
        if self.under:
            self.bits.extend([1 - b] * self.under)
            self.under = 0

    def encode(self, sym, cum, total):
        rng = self.high - self.low + 1
        self.high = self.low + rng * int(cum[sym + 1]) // total - 1
        self.low = self.low + rng * int(cum[sym]) // total
        while True:
            if self.high < 0x80000000:
                self._emit(0)
            elif self.low >= 0x80000000:
                self._emit(1)
                self.low -= 0x80000000
                self.high -= 0x80000000
            elif self.low >= 0x40000000 and self.high < 0xC0000000:
                self.under += 1
                self.low -= 0x40000000
                self.high -= 0x40000000
            else:
                break
            self.low <<= 1
            self.high = (self.high << 1) | 1

    def finish(self):
        self.under += 1
        self._emit(0 if self.low < 0x40000000 else 1)
        return np.packbits(np.array(self.bits, dtype=np.uint8)).tobytes()


class _ArithDecoder:
    def __init__(self, data: bytes):
        self.bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8))
        self.pos = 0
        self.low = 0
        self.high = 0xFFFFFFFF
        self.code = 0
        for _ in range(32):
            self.code = (self.code << 1) | self._bit()

    def _bit(self):
        if self.pos < len(self.bits):
            b = int(self.bits[self.pos])
            self.pos += 1
            return b
        return 0

    def decode(self, cum, total):
        rng = self.high - self.low + 1
        scaled = ((self.code - self.low + 1) * total - 1) // rng
        sym = int(np.searchsorted(cum, scaled, side="right") - 1)
        self.high = self.low + rng * int(cum[sym + 1]) // total - 1
        self.low = self.low + rng * int(cum[sym]) // total
        while True:
            if self.high < 0x80000000:
                pass
            elif self.low >= 0x80000000:
                self.low -= 0x80000000
                self.high -= 0x80000000
                self.code -= 0x80000000
            elif self.low >= 0x40000000 and self.high < 0xC0000000:
                self.low -= 0x40000000
                self.high -= 0x40000000
                self.code -= 0x40000000
            else:
                break
            self.low <<= 1
            self.high = (self.high << 1) | 1
            self.code = ((self.code << 1) | self._bit()) & 0xFFFFFFFF
        return sym

def _zigzag(v: int) -> int:
    return 2 * v if v >= 0 else -2 * v - 1


def _unzigzag(z: int) -> int:
    return z // 2 if z % 2 == 0 else -(z // 2) - 1


def _encode_detail_packet(vals) -> bytes:
    freq, cum = _new_model()
    enc = _ArithEncoder()
    for v in vals:
        z = _zigzag(int(v))
        s = z if z < ESC else ESC
        enc.encode(s, cum, int(cum[-1]))
        freq, cum = _update_model(freq, cum, s)
        if s == ESC:
            for i in range(15, -1, -1):
                b = BIT1 if (z >> i) & 1 else BIT0
                enc.encode(b, cum, int(cum[-1]))
                freq, cum = _update_model(freq, cum, b)
    return enc.finish()


def _decode_detail_packet(data: bytes, count: int) -> np.ndarray:
    freq, cum = _new_model()
    dec = _ArithDecoder(data)
    out = np.empty(count, dtype=np.int64)
    for i in range(count):
        s = dec.decode(cum, int(cum[-1]))
        freq, cum = _update_model(freq, cum, s)
        if s == ESC:
            z = 0
            for _ in range(16):
                b = dec.decode(cum, int(cum[-1]))
                freq, cum = _update_model(freq, cum, b)
                z = (z << 1) | (b - BIT0)
        else:
            z = s
        out[i] = _unzigzag(z)
    return out


# ---------------------------------------------------------------- packetized stream

def _packetize(base_vals: np.ndarray, det_vals: np.ndarray, layout: str) -> list:
    """Encode into independently decodable packets: (kind, n_bits, n_symbols, data)."""
    base_flat = base_vals.ravel()
    det_flat = det_vals.ravel()
    base_pk = [base_flat[i:i + PACKET_BASE] for i in range(0, len(base_flat), PACKET_BASE)]
    det_pk = [det_flat[i:i + PACKET_DETAIL] for i in range(0, len(det_flat), PACKET_DETAIL)]
    if layout == "spread" and base_pk and det_pk:
        seq = []
        bi = 0
        nd, nb_ = len(det_pk), len(base_pk)
        for di, p in enumerate(det_pk):
            while bi < nb_ and (bi * nd) // nb_ == di:
                seq.append(("base", base_pk[bi]))
                bi += 1
            seq.append(("det", p))
        while bi < nb_:
            seq.append(("base", base_pk[bi]))
            bi += 1
    else:
        seq = [("base", p) for p in base_pk] + [("det", p) for p in det_pk]
    packets = []
    for kind, p in seq:
        if kind == "base":
            data = np.asarray(p, dtype=np.uint8).tobytes()
        else:
            data = _encode_detail_packet(p)
        packets.append((kind, len(data) * 8, len(p), data))
    return packets


def _channel_packets(packets: list, budget_bits: float, mode: str, loss_pct: float) -> tuple[np.ndarray, float]:
    lens = np.array([p[1] for p in packets], dtype=np.int64)
    cum = np.concatenate([[0], np.cumsum(lens)])
    k = int(np.searchsorted(cum, budget_bits, side="right") - 1)
    k = max(1, min(k, len(packets)))
    alive = np.zeros(len(packets), dtype=bool)
    if mode == "none" or loss_pct <= 0.0:
        alive[:k] = True
        return alive, float(cum[k])
    if mode == "jammer":
        alive[:k] = build_keep_mask(k, loss_pct=loss_pct, mode="jammer", jam_period=32)
    else:
        total_bits = int(cum[k])
        bitmask = build_keep_mask(total_bits, loss_pct=loss_pct, mode=mode)
        alive[:k] = np.logical_and.reduceat(bitmask, cum[:k])
    return alive, float(lens[alive].sum())


def _decode_packets(packets: list, alive: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    base_v, base_ok, det_v, det_ok = [], [], [], []
    for (kind, _bits, cnt, data), ok in zip(packets, alive):
        if kind == "base":
            vals = np.frombuffer(data, dtype=np.uint8).astype(np.int64) if ok else np.zeros(cnt, dtype=np.int64)
            base_v.append(vals)
            base_ok.append(np.full(cnt, ok))
        else:
            vals = _decode_detail_packet(data, cnt) if ok else np.zeros(cnt, dtype=np.int64)
            det_v.append(vals)
            det_ok.append(np.full(cnt, ok))
    cat = lambda parts: np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)
    catb = lambda parts: np.concatenate(parts) if parts else np.zeros(0, dtype=bool)
    return cat(base_v), catb(base_ok), cat(det_v), catb(det_ok)


# ---------------------------------------------------------------- DCT (JPEG-like)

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


def dct_encode(img: np.ndarray, quality: int = 65) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """Quantized 8x8 DCT coefficients, shape (bh, bw, 8, 8, 3); DC step keeps DCs in 0..255."""
    padded, orig = _pad_to(img, 8)
    H, W = padded.shape[:2]
    blocks = padded.reshape(H // 8, 8, W // 8, 8, 3).transpose(0, 2, 1, 3, 4) * 255.0
    coefs = dctn(blocks, axes=(-3, -2), norm="ortho")
    q = float(np.clip(quality, 1, 99))
    scale = 50.0 / q if q < 50 else (100.0 - q) / 50.0
    qt = np.maximum(1.0, np.round(_Q_LUMA * scale))
    qt[0, 0] = max(qt[0, 0], 8.0)
    return np.round(coefs / qt[..., None]).astype(np.int64), qt, orig


def _dct_decode(dc, dc_ok, ac, meta, qt, orig) -> np.ndarray:
    bh, bw, nb, zz, order = meta["bh"], meta["bw"], meta["nb"], meta["zz"], meta["order"]
    ch = 3
    ac = ac.reshape(-1, ch)
    dc_native = np.zeros((nb, ch))
    known = np.zeros((nb, ch), dtype=bool)
    dc_native[order] = dc
    known[order] = dc_ok.reshape(nb, ch)
    dc_grid = _interp_grid(dc_native.reshape(bh, bw, ch), known.reshape(bh, bw, ch)).reshape(nb, ch)
    ac_full = np.zeros((63, nb, ch))
    ac_full[:, order, :] = ac.reshape(63, nb, ch)
    native = np.zeros((nb, 64, ch))
    native[:, 0, :] = dc_grid
    native[:, zz, :] = ac_full.transpose(1, 0, 2)
    blocks = native.reshape(bh, bw, 8, 8, ch) * qt[..., None]
    rec = idctn(blocks, axes=(-3, -2), norm="ortho") / 255.0
    img = rec.transpose(0, 2, 1, 3, 4).reshape(bh * 8, bw * 8, ch)
    h, w = orig
    return np.clip(img[:h, :w], 0.0, 1.0)


# ---------------------------------------------------------------- 5/3 wavelet (JPEG 2000 lifting)

def _shift_edge(a: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
    n = a.shape[axis]
    first = np.take(a, [0], axis=axis)
    last = np.take(a, [n - 1], axis=axis)
    prev = np.concatenate([first, np.take(a, np.arange(0, n - 1), axis=axis)], axis=axis)
    nxt = np.concatenate([np.take(a, np.arange(1, n), axis=axis), last], axis=axis)
    return prev, nxt


def _lift_fwd_axis(a: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
    n = a.shape[axis]
    e = np.take(a, np.arange(0, n, 2), axis=axis)
    o = np.take(a, np.arange(1, n, 2), axis=axis)
    e_prev, e_next = _shift_edge(e, axis)
    d = o - (e_prev + e_next) // 2
    d_prev, _ = _shift_edge(d, axis)
    s = e + (d_prev + d + 2) // 4
    return s, d


def _lift_inv_axis(s: np.ndarray, d: np.ndarray, axis: int) -> np.ndarray:
    d_prev, _ = _shift_edge(d, axis)
    e = s - (d_prev + d + 2) // 4
    e_prev, e_next = _shift_edge(e, axis)
    o = d + (e_prev + e_next) // 2
    shape = list(s.shape)
    shape[axis] *= 2
    return np.stack([e, o], axis=axis + 1).reshape(shape)


def _w53_level_fwd(x):
    s0, d0 = _lift_fwd_axis(x, 0)
    ll, lh = _lift_fwd_axis(s0, 1)
    hl, hh = _lift_fwd_axis(d0, 1)
    return ll, (lh, hl, hh)


def _w53_level_inv(ll, det):
    lh, hl, hh = det
    s0 = _lift_inv_axis(ll, lh, 1)
    d0 = _lift_inv_axis(hl, hh, 1)
    return _lift_inv_axis(s0, d0, 0)


def _w53_encode(img: np.ndarray, levels: int, qstep: float):
    padded, orig = _pad_to(img, 2 ** levels)
    x = np.round(padded * 255.0).astype(np.int64)
    ll = x
    dets = []
    for _ in range(levels):
        ll, trio = _w53_level_fwd(ll)
        dets.append(trio)
    # 5/3 LL overshoots the input range at edges (bounded ~[-128, 383]); shift+scale into uint8
    llq = np.clip(np.round((ll + 128) / 2.0), 0, 255).astype(np.int64)
    llh, llw = llq.shape[:2]
    ord_ll, _ = galois_orders_2d(llh, llw)
    base = llq.reshape(-1, 3)[ord_ll]
    parts, metas = [], [("ll", (llh, llw), ord_ll)]
    for lev in range(levels - 1, -1, -1):
        for sub in dets[lev]:
            shp = sub.shape[:2]
            dq = np.round(sub / qstep).astype(np.int64).reshape(-1, 3)
            o, _ = galois_orders_2d(shp[0], shp[1])
            parts.append(dq[o])
            metas.append(("det", shp, o))
    det = np.concatenate(parts, axis=0) if parts else np.zeros((0, 3), dtype=np.int64)
    return base, det, {"metas": metas, "levels": levels, "qstep": qstep, "orig": orig}


def _w53_decode(base, base_ok, det, det_ok, meta) -> np.ndarray:
    det = det.reshape(-1, 3)
    det_ok = det_ok.reshape(-1, 3)
    pos = 0
    ll = None
    dets: dict[int, list] = {}
    for mi, (kind, shp, order) in enumerate(meta["metas"]):
        cnt = shp[0] * shp[1]
        if kind == "ll":
            vals, ok = base, base_ok.reshape(cnt, 3)
        else:
            vals, ok = det[pos:pos + cnt], det_ok[pos:pos + cnt]
            pos += cnt
        grid = np.zeros((cnt, 3))
        grid[order] = vals
        if kind == "ll":
            known = np.zeros((cnt, 3), dtype=bool)
            known[order] = ok
            # inverse lifting runs at the 0..255 integer scale: its +2 rounding bias is scale-bound
            ll = _interp_grid(grid.reshape(shp[0], shp[1], 3), known.reshape(shp[0], shp[1], 3)) * 2.0 - 128.0
        else:
            lev = (mi - 1) // 3
            dets.setdefault(lev, []).append(grid.reshape(shp[0], shp[1], 3) * meta["qstep"])
    for lev in range(meta["levels"]):
        ll = _w53_level_inv(ll, tuple(dets[lev]))
    h, w = meta["orig"]
    return np.clip(ll[:h, :w] / 255.0, 0.0, 1.0)


# ---------------------------------------------------------------- experiment

def run_hybrid_experiment(
    img: np.ndarray,
    budget_bpp: float = 2.0,
    mode: str = "blackout",
    loss_pct: float = 80.0,
    quality: int = 65,
    wavelet_levels: int = 3,
    wavelet_qstep: float = 2.0,
    base_layout: str = "first",
) -> dict:
    """Equal-bit-budget comparison with byte-exact rates (real adaptive arithmetic coding).

    Methods: Raw+Galois, DCT progressive raster, DCT+Galois, 5/3 wavelet+Galois.
    Every stream is truncated to budget_bpp, then the impairment is applied:
    blackout/middle erase bits (a touched packet dies whole), jammer erases packets
    (period 32). base_layout: "first" (head) or "spread" (interleaved, join-anywhere).
    """
    h, w, ch = img.shape
    n = h * w
    budget_bits = float(budget_bpp) * n
    results = {}

    def _record(key, label, rec, alive, packets):
        psnr, rmse = _psnr(img, rec)
        results[key] = {
            "label": label, "image": rec, "psnr": psnr, "rmse": rmse,
            "eff_bpp": float(sum(p[1] for p, a in zip(packets, alive) if a)) / n,
            "full_bpp": float(sum(p[1] for p in packets)) / n,
            "kept_pct": 100.0 * float(alive.sum()) / max(1, len(packets)),
        }

    ord_rad, _ = galois_orders_2d(h, w)
    pix = np.round(img * 255.0).astype(np.int64).reshape(-1, ch)[ord_rad]
    packets = _packetize(pix, np.zeros((0, ch), dtype=np.int64), "first")
    alive, _eff = _channel_packets(packets, budget_bits, mode, loss_pct)
    bv, bok, _dv, _dok = _decode_packets(packets, alive)
    keep_phys = np.zeros(n, dtype=bool)
    keep_phys[ord_rad[bok.reshape(-1, ch).all(axis=1)]] = True
    rec = np.clip(_interp_grid(img, keep_phys.reshape(h, w)), 0.0, 1.0)
    _record("raw_galois", "Raw pixels + Galois", rec, alive, packets)

    qc, qt, orig = dct_encode(img, quality)
    bh, bw = qc.shape[:2]
    nb = bh * bw
    flat = qc.reshape(nb, 64, ch)
    zz = _zigzag_ac()
    for key, label, border in [("dct_raster", "DCT progressive (raster)", np.arange(nb)),
                               ("dct_galois", "DCT + Galois shadow", galois_orders_2d(bh, bw)[0])]:
        dc = np.clip(flat[:, 0, :][border], 0, 255)
        ac = flat[:, zz, :][border].transpose(1, 0, 2).reshape(-1, ch)
        packets = _packetize(dc, ac, base_layout)
        alive, _eff = _channel_packets(packets, budget_bits, mode, loss_pct)
        bv, bok, dv, dok = _decode_packets(packets, alive)
        meta = {"bh": bh, "bw": bw, "nb": nb, "zz": zz, "order": border}
        rec = _dct_decode(bv.reshape(nb, ch), bok, dv, meta, qt, orig)
        _record(key, label, rec, alive, packets)

    base, det, meta = _w53_encode(img, wavelet_levels, wavelet_qstep)
    packets = _packetize(base, det, base_layout)
    alive, _eff = _channel_packets(packets, budget_bits, mode, loss_pct)
    bv, bok, dv, dok = _decode_packets(packets, alive)
    rec = _w53_decode(bv.reshape(-1, ch), bok, dv, dok, meta)
    _record("w53_galois", "Wavelet 5/3 + Galois", rec, alive, packets)

    return {
        "original": img,
        "width": w,
        "height": h,
        "budget_bpp": float(budget_bpp),
        "mode": mode,
        "loss_pct": float(loss_pct),
        "base_layout": base_layout,
        "results": results,
    }
