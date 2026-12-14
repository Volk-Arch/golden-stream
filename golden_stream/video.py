# Copyright 2026 Igor Kriusov
# Licensed under the Apache License, Version 2.0
"""Real-time video streaming simulator for Galois Shadow Streaming vs Raw & Random."""

from __future__ import annotations

import math
import time
from typing import Optional

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

from .galois import build_keep_mask, galois_orders_2d


def _fast_inpaint_2d(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Fast multi-scale normalized Gaussian convolution (~1-2 ms for 128x96 RGB)."""
    if bool(mask.all()):
        return img.astype(np.float32).copy()
    m = mask.astype(np.float32)
    h, w = m.shape
    if m.sum() == 0:
        return np.zeros((h, w, 3), dtype=np.float32)
    src = img.astype(np.float32) * m[:, :, None]
    out = src.copy()
    filled = m.copy()

    for sigma in (1.4, 3.2, 7.5, 18.0):
        need = filled < 0.999
        if not np.any(need):
            break
        w_blur = gaussian_filter(m, sigma=sigma, mode="nearest")
        valid = need & (w_blur > 1e-4)
        if not np.any(valid):
            continue
        inv_w = np.zeros_like(w_blur)
        inv_w[valid] = 1.0 / w_blur[valid]
        for c in range(3):
            ch_blur = gaussian_filter(src[:, :, c], sigma=sigma, mode="nearest")
            out[:, :, c][valid] = ch_blur[valid] * inv_w[valid]
        filled[valid] = 1.0

    still = filled < 0.5
    if np.any(still):
        mean_rgb = src.sum(axis=(0, 1)) / max(float(m.sum()), 1.0)
        out[still] = mean_rgb

    return np.clip(out, 0.0, 1.0)


def _psnr(ref: np.ndarray, est: np.ndarray) -> tuple[float, float]:
    diff = ref.astype(np.float32) - est.astype(np.float32)
    rmse = float(np.sqrt(np.mean(diff * diff)))
    if rmse < 1e-6:
        return 60.0, 0.0
    psnr = float(min(60.0, 20.0 * math.log10(1.0 / rmse)))
    return psnr, rmse


def _max_hole(mask: np.ndarray) -> float:
    if bool(mask.all()):
        return 0.0
    if not np.any(mask):
        return float(max(mask.shape))
    return float(distance_transform_edt(~mask).max())


def _soft_disk(dist: np.ndarray, radius: float, edge: float = 0.008) -> np.ndarray:
    z = np.clip((dist - radius) / edge, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(z))


def render_video_frame(scene: str, t: float, h: int = 96, w: int = 128) -> np.ndarray:
    """Fast vectorized procedural RGB video frames (float32 in [0, 1])."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    x = xx / float(w)
    y = yy / float(h)
    aspect = float(w) / float(h)
    xc = (x - 0.5) * aspect
    yc = y - 0.5

    if scene == "drone":
        gx = (xc * 3.0 + 0.35 * t) % 1.0
        gy = (yc * 3.0 + 0.18 * math.sin(0.5 * t)) % 1.0
        grid = ((gx < 0.06) | (gy < 0.06)).astype(np.float32)
        terrain = 0.5 + 0.5 * np.sin(xc * 5.0 + 0.6 * t) * np.cos(yc * 4.5 - 0.4 * t)

        R = 0.06 + 0.08 * terrain + 0.09 * grid
        G = 0.11 + 0.14 * terrain + 0.16 * grid
        B = 0.15 + 0.12 * (1.0 - y) + 0.12 * grid

        ang = np.arctan2(yc, xc)
        beam = np.exp(-(((ang - (t * 1.4)) % (2.0 * math.pi)) / 0.25) ** 2)
        rad = np.sqrt(xc * xc + yc * yc)
        rings = np.exp(-((np.abs(rad - 0.22) / 0.012) ** 2)) + np.exp(-((np.abs(rad - 0.40) / 0.012) ** 2))
        G = np.clip(G + 0.18 * beam * (rad < 0.46) + 0.25 * rings, 0, 1)
        B = np.clip(B + 0.10 * beam * (rad < 0.46) + 0.15 * rings, 0, 1)

        targets = [
            (0.36 * math.cos(0.95 * t), 0.28 * math.sin(1.25 * t), 0.065, (1.00, 0.32, 0.22)),
            (0.42 * math.sin(0.65 * t + 1.2), 0.30 * math.cos(0.85 * t), 0.055, (0.98, 0.80, 0.18)),
            (0.24 * math.cos(-1.35 * t + 2.1), 0.22 * math.sin(-1.10 * t + 0.5), 0.050, (0.25, 0.92, 0.88)),
        ]
        for tx, ty, tr, col in targets:
            d = np.sqrt((xc - tx) ** 2 + (yc - ty) ** 2)
            blob = _soft_disk(d, tr, 0.008)
            halo = np.exp(-((d - tr * 1.6) / 0.018) ** 2) * 0.55
            R = R * (1.0 - blob) + blob * col[0] + halo * col[0]
            G = G * (1.0 - blob) + blob * col[1] + halo * col[1]
            B = B * (1.0 - blob) + blob * col[2] + halo * col[2]

        bar_x = (0.35 * t) % 1.0
        bar = ((y < 0.06) & (np.abs(x - bar_x) < 0.06)).astype(np.float32)
        R = np.clip(R * (1 - bar) + bar * 0.98, 0, 1)
        G = np.clip(G * (1 - bar) + bar * 0.98, 0, 1)
        B = np.clip(B * (1 - bar) + bar * 0.98, 0, 1)
        return np.stack([R, G, B], axis=-1).astype(np.float32)

    if scene == "horizon":
        roll = 0.22 * math.sin(0.75 * t)
        cr, sr = math.cos(roll), math.sin(roll)
        xr = xc * cr - yc * sr
        yr = xc * sr + yc * cr

        hill = 0.04 * np.sin(xr * 4.2 + 0.9 * t) + 0.025 * np.cos(xr * 8.5 - 1.3 * t)
        sky = (yr < hill).astype(np.float32)

        sun_x = 0.35 * math.sin(0.45 * t)
        sun_y = -0.22 + 0.05 * math.cos(0.45 * t)
        d_sun = np.sqrt((xr - sun_x) ** 2 + (yr - sun_y) ** 2)
        sun = _soft_disk(d_sun, 0.085, 0.008)
        glow = np.exp(-(d_sun / 0.26) ** 2)

        sky_r = 0.14 + 0.55 * np.clip(1.0 + yr * 2.2, 0, 1) + 0.45 * glow
        sky_g = 0.18 + 0.30 * np.clip(1.0 + yr * 2.2, 0, 1) + 0.30 * glow
        sky_b = 0.42 - 0.15 * np.clip(1.0 + yr * 2.2, 0, 1) + 0.08 * glow

        depth = np.maximum(yr - hill, 0.01)
        road_center = 0.12 * np.sin(0.8 * t + 0.18 / depth)
        road_half = 0.04 + 0.55 * depth
        on_road = (np.abs(xr - road_center) < road_half).astype(np.float32)
        dash = ((np.abs(xr - road_center) < road_half * 0.09) & (((0.8 / depth - 3.5 * t) % 1.0) < 0.45)).astype(np.float32)
        ground_wave = 0.5 + 0.5 * np.sin(1.2 / depth - 3.0 * t)

        gnd_r = (0.10 + 0.12 * ground_wave) * (1 - on_road) + on_road * (0.18 + 0.78 * dash)
        gnd_g = (0.28 + 0.16 * ground_wave) * (1 - on_road) + on_road * (0.20 + 0.72 * dash)
        gnd_b = (0.14 + 0.06 * ground_wave) * (1 - on_road) + on_road * (0.24 + 0.15 * dash)

        R = sky * (sky_r * (1 - sun) + sun * 1.00) + (1 - sky) * gnd_r
        G = sky * (sky_g * (1 - sun) + sun * 0.92) + (1 - sky) * gnd_g
        B = sky * (sky_b * (1 - sun) + sun * 0.60) + (1 - sky) * gnd_b
        return np.clip(np.stack([R, G, B], axis=-1), 0.0, 1.0).astype(np.float32)

    # Default: "planet" — orbiting planet, tilted ring, circling moon, drifting nebula
    px = 0.10 * math.sin(0.55 * t)
    py = 0.05 * math.cos(0.75 * t)
    dx, dy = xc - px, yc - py
    r_main = np.sqrt(dx * dx + dy * dy)

    tilt = 0.42 + 0.15 * math.sin(0.6 * t)
    ct, st = math.cos(tilt), math.sin(tilt)
    u = dx * ct + dy * st
    v = -dx * st + dy * ct
    r_ring = np.sqrt((u / 0.42) ** 2 + (v / 0.13) ** 2)
    ring = np.exp(-((r_ring - 1.0) / 0.12) ** 2)

    planet = _soft_disk(r_main, 0.21, 0.009)
    shade = np.clip(0.32 + 0.92 * (dx * 2.1 - dy * 1.2 + 0.12), 0.10, 1.15)
    bands = 0.5 + 0.5 * np.sin(2.0 * math.pi * (dy * 10.0 + 0.28 * np.sin(dx * 5.0 + 1.4 * t)))

    mx = px + 0.46 * math.cos(1.15 * t)
    my = py + 0.26 * math.sin(1.15 * t)
    r_moon = np.sqrt((xc - mx) ** 2 + (yc - my) ** 2)
    moon = _soft_disk(r_moon, 0.072, 0.007)

    bg_r = 0.05 + 0.15 * np.exp(-((xc - 0.35 * math.cos(0.2 * t)) ** 2 + (yc + 0.22) ** 2) / 0.14)
    bg_g = 0.08 + 0.16 * np.exp(-((xc + 0.32) ** 2 + (yc - 0.25 * math.sin(0.25 * t)) ** 2) / 0.16)
    bg_b = 0.17 + 0.22 * (1.0 - y) + 0.06 * np.sin(xc * 6.0 + 0.4 * t) * np.cos(yc * 6.0)

    R = bg_r * (1 - planet) + planet * shade * (0.80 + 0.18 * bands)
    G = bg_g * (1 - planet) + planet * shade * (0.43 + 0.28 * bands)
    B = bg_b * (1 - planet) + planet * shade * (0.26 + 0.18 * (1 - bands))

    ring_vis = ring * np.where(v > 0, 1.0, 1.0 - planet)
    R = np.clip(R + ring_vis * 0.80, 0, 1)
    G = np.clip(G + ring_vis * 0.65, 0, 1)
    B = np.clip(B + ring_vis * 0.40, 0, 1)

    R = R * (1 - moon) + moon * 0.48
    G = G * (1 - moon) + moon * 0.88
    B = B * (1 - moon) + moon * 1.00
    return np.clip(np.stack([R, G, B], axis=-1), 0.0, 1.0).astype(np.float32)



class VideoStreamSession:
    """Stateful real-time broadcast simulator comparing Raw, Random, and Galois Z[tau]^2."""

    def __init__(self, width: int = 128, height: int = 96) -> None:
        self.width = width
        self.height = height
        self.frame_idx = 0
        self.t = 0.0
        self.burst_frames_left = 0
        self._init_geometry(width, height)

    def _init_geometry(self, w: int, h: int) -> None:
        self.width = w
        self.height = h
        n = h * w
        self.n = n
        self.ord_raw = np.arange(n, dtype=np.int64)
        self.ord_rand = np.random.default_rng(42).permutation(n)
        self.ord_gal_rad, self.ord_gal_morton = galois_orders_2d(h, w)
        self.buf_raw = np.zeros((h, w, 3), dtype=np.float32)
        self.buf_rand = np.zeros((h, w, 3), dtype=np.float32)
        self.buf_gal = np.zeros((h, w, 3), dtype=np.float32)
        self.has_buf = False
        self.frame_idx = 0
        self.t = 0.0
        self.burst_frames_left = 0

    def reset(self, width: Optional[int] = None, height: Optional[int] = None) -> None:
        self._init_geometry(int(width or self.width), int(height or self.height))

    def trigger_burst(self, frames: int = 18) -> None:
        self.burst_frames_left = max(1, int(frames))

    def step(
        self,
        scene: str = "planet",
        width: int = 128,
        height: int = 96,
        fps: float = 12.0,
        limit_mode: str = "loss",
        loss_pct: float = 88.0,
        bandwidth_kbps: float = 300.0,
        channel_mode: str = "first",
        temporal: bool = False,
    ) -> dict:
        t0 = time.perf_counter()
        if width != self.width or height != self.height:
            self._init_geometry(width, height)

        h, w, n = self.height, self.width, self.n
        dt = 1.0 / max(fps, 1.0)
        self.t += dt
        self.frame_idx += 1

        frame = render_video_frame(scene, self.t, h=h, w=w)

        raw_kbps = (n * 24.0 * fps) / 1000.0
        idx = np.arange(n)

        # 1) Bandwidth cap: limits how many pixels per frame fit into the wire
        bw_cap = float(bandwidth_kbps)
        if bw_cap <= 0.0 or bw_cap >= raw_kbps:
            k_bw = n
            bw_mask = np.ones(n, dtype=bool)
        else:
            bw_frac = max(0.015, min(1.0, bw_cap / max(raw_kbps, 1e-6)))
            k_bw = max(8, int(round(bw_frac * n)))
            if channel_mode == "rolling":
                start = (self.frame_idx * k_bw) % n
                if start + k_bw <= n:
                    bw_mask = (idx >= start) & (idx < start + k_bw)
                else:
                    bw_mask = (idx >= start) | (idx < (start + k_bw) % n)
            else:
                bw_mask = idx < k_bw

        # 2) Packet-loss / failure impairment applied simultaneously on top of bandwidth cap
        user_loss = max(0.0, min(97.0, float(loss_pct)))
        burst_active = self.burst_frames_left > 0
        if burst_active:
            self.burst_frames_left -= 1
            eff_fail_mode = "first" if channel_mode == "none" else channel_mode
            fail_loss = 96.0
        else:
            eff_fail_mode = channel_mode
            fail_loss = user_loss

        if eff_fail_mode == "none" or fail_loss <= 0.0:
            fail_mask = np.ones(n, dtype=bool)
        elif eff_fail_mode == "rolling":
            k_loss = max(8, int(round((1.0 - fail_loss / 100.0) * n)))
            start = (self.frame_idx * k_loss) % n
            if start + k_loss <= n:
                fail_mask = (idx >= start) & (idx < start + k_loss)
            else:
                fail_mask = (idx >= start) | (idx < (start + k_loss) % n)
        else:
            # Apply failure erasure proportionally within the active bandwidth slice
            if k_bw < n and eff_fail_mode in ("first", "middle", "blackout", "jammer"):
                sub_mask = build_keep_mask(k_bw, loss_pct=fail_loss, mode=eff_fail_mode)
                fail_mask = np.zeros(n, dtype=bool)
                fail_mask[:k_bw] = sub_mask
            else:
                fail_mask = build_keep_mask(n, loss_pct=fail_loss, mode=eff_fail_mode)

        keep_stream = bw_mask & fail_mask
        keep_frac = float(keep_stream.mean())
        eff_loss = (1.0 - keep_frac) * 100.0
        eff_kbps = raw_kbps * keep_frac

        def _apply(order: np.ndarray, prev_buf: np.ndarray) -> tuple[np.ndarray, float, float, float]:
            surv = order[keep_stream]
            mask = np.zeros(n, dtype=bool)
            mask[surv] = True
            mask2d = mask.reshape(h, w)
            if temporal and self.has_buf:
                rec = prev_buf.copy()
                rec[mask2d] = frame[mask2d]
            else:
                rec = _fast_inpaint_2d(frame, mask2d)
            psnr, rmse = _psnr(frame, rec)
            return rec, psnr, rmse, _max_hole(mask2d)

        ord_gal = self.ord_gal_morton if eff_fail_mode in ("rolling", "middle", "blackout", "jammer") else self.ord_gal_rad
        rec_raw, psnr_raw, rmse_raw, hole_raw = _apply(self.ord_raw, self.buf_raw)
        rec_rand, psnr_rand, rmse_rand, hole_rand = _apply(self.ord_rand, self.buf_rand)
        rec_gal, psnr_gal, rmse_gal, hole_gal = _apply(ord_gal, self.buf_gal)

        self.buf_raw, self.buf_rand, self.buf_gal = rec_raw, rec_rand, rec_gal
        self.has_buf = True

        return {
            "frame_idx": self.frame_idx,
            "t": round(self.t, 2),
            "width": w,
            "height": h,
            "raw_kbps": round(raw_kbps, 1),
            "eff_kbps": round(eff_kbps, 1),
            "loss_pct": round(eff_loss, 1),
            "keep_pct": round(keep_frac * 100.0, 1),
            "burst_active": burst_active,
            "temporal": temporal,
            "ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "original": frame,
            "results": {
                "raw": {"label": "Raw Raster", "image": rec_raw, "psnr": psnr_raw, "rmse": rmse_raw, "max_hole_r": hole_raw},
                "random": {"label": "Random Interleave", "image": rec_rand, "psnr": psnr_rand, "rmse": rmse_rand, "max_hole_r": hole_rand},
                "galois": {"label": "Galois Shadow Z[τ]²", "image": rec_gal, "psnr": psnr_gal, "rmse": rmse_gal, "max_hole_r": hole_gal},
            },
        }
