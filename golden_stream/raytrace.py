# Copyright 2026 Igor Kriusov
# Licensed under the Apache License, Version 2.0
"""Quasi-Monte Carlo Ray Tracing using Golden R_2 + Fibonacci Hemisphere."""

from __future__ import annotations

import math
import time
import numpy as np
from PIL import Image, ImageDraw

TAU = (1.0 + math.sqrt(5.0)) / 2.0


def plastic_root(d: int) -> float:
    """Unique real root > 1 of x^(d+1) = x + 1 (d=1 -> tau, d=2 -> plastic constant)."""
    x = 1.5
    for _ in range(40):
        x = (x + 1.0) ** (1.0 / (d + 1))
    return x


def golden_r_sequence(n: int, d: int = 2, offset: np.ndarray | float = 0.5) -> np.ndarray:
    """Roberts R_d low-discrepancy sequence in [0, 1)^d."""
    g = plastic_root(d)
    alpha = np.array([1.0 / (g ** (j + 1)) for j in range(d)], dtype=np.float64)
    idx = np.arange(1, n + 1, dtype=np.float64)[:, None]
    return (offset + idx * alpha[None, :]) % 1.0


def fibonacci_hemisphere(n: int, rot_angle: float = 0.0) -> np.ndarray:
    """Cosine-weighted Fibonacci hemisphere directions (z > 0), shape (n, 3)."""
    k = np.arange(n, dtype=np.float64)
    u = (k + 0.5) / n
    r = np.sqrt(u)
    phi = (2.0 * math.pi * k / TAU) + rot_angle
    return np.stack([r * np.cos(phi), r * np.sin(phi), np.sqrt(np.maximum(0.0, 1.0 - u))], axis=-1)


def _norm(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _build_onb(n: np.ndarray):
    up = np.where(np.abs(n[:, 1:2]) < 0.9, np.array([[0.0, 1.0, 0.0]]), np.array([[1.0, 0.0, 0.0]]))
    t = _norm(np.cross(up, n))
    return t, np.cross(n, t)


SPHERES = [
    (np.array([-0.75, 0.70, 0.15]), 0.70, np.array([0.85, 0.30, 0.25])),
    (np.array([0.85, 0.50, -0.30]), 0.50, np.array([0.25, 0.55, 0.85])),
    (np.array([0.10, 0.28, 0.95]), 0.28, np.array([0.90, 0.78, 0.25])),
]
LIGHT_CENTER = np.array([2.2, 4.2, 2.4])
LIGHT_U = np.array([1.1, 0.0, -0.4])
LIGHT_V = np.array([0.2, 0.0, 1.1])


def _intersect_any(ro: np.ndarray, rd: np.ndarray, t_max: np.ndarray) -> np.ndarray:
    hit = np.zeros(ro.shape[:-1], dtype=bool)
    for center, rad, _ in SPHERES:
        oc = ro - center
        b = np.sum(oc * rd, axis=-1)
        c = np.sum(oc * oc, axis=-1) - rad * rad
        disc = b * b - c
        mask = disc > 0.0
        if np.any(mask):
            sq = np.sqrt(np.maximum(disc, 0.0))
            t1, t2 = -b - sq, -b + sq
            t = np.where(t1 > 1e-4, t1, t2)
            hit |= mask & (t > 1e-4) & (t < t_max)
    denom = rd[..., 1]
    safe = np.where(np.abs(denom) > 1e-6, denom, 1.0)
    t_pl = np.where(np.abs(denom) > 1e-6, -ro[..., 1] / safe, -1.0)
    hit |= (t_pl > 1e-4) & (t_pl < t_max)
    return hit


def _trace_primary(w: int, h: int):
    cam_pos = np.array([0.0, 1.85, 4.0])
    fwd = _norm(np.array([0.0, 0.45, 0.0]) - cam_pos)
    right = _norm(np.cross(fwd, np.array([0.0, 1.0, 0.0])))
    up = np.cross(right, fwd)
    aspect, fov = w / h, math.tan(math.radians(38.0) / 2.0)
    xs = (np.arange(w) + 0.5) / w * 2.0 - 1.0
    ys = 1.0 - (np.arange(h) + 0.5) / h * 2.0
    gx, gy = np.meshgrid(xs, ys)
    rd = _norm(fwd + gx[..., None] * aspect * fov * right + gy[..., None] * fov * up)
    ro = np.broadcast_to(cam_pos, rd.shape)

    best_t = np.full((h, w), 1e9, dtype=np.float64)
    hit_n = np.zeros((h, w, 3), dtype=np.float64)
    hit_col = np.zeros((h, w, 3), dtype=np.float64)
    sky_t = np.clip(0.5 * (rd[..., 1] + 1.0), 0.0, 1.0)[..., None]
    bg = (1.0 - sky_t) * np.array([0.85, 0.90, 0.96]) + sky_t * np.array([0.28, 0.46, 0.72])

    denom = rd[..., 1]
    t_pl = np.where(denom < -1e-6, -ro[..., 1] / np.where(denom < -1e-6, denom, -1.0), 1e9)
    pl = (t_pl > 1e-4) & (t_pl < 40.0)
    if np.any(pl):
        p = ro + rd * t_pl[..., None]
        chk = (np.floor(p[..., 0] * 1.4).astype(int) + np.floor(p[..., 2] * 1.4).astype(int)) & 1
        col_pl = np.where(chk[..., None] == 0, np.array([0.86, 0.85, 0.82]), np.array([0.36, 0.38, 0.42]))
        best_t = np.where(pl, t_pl, best_t)
        hit_n = np.where(pl[..., None], np.array([0.0, 1.0, 0.0]), hit_n)
        hit_col = np.where(pl[..., None], col_pl, hit_col)

    for center, rad, col in SPHERES:
        oc = ro - center
        b = np.sum(oc * rd, axis=-1)
        c = np.sum(oc * oc, axis=-1) - rad * rad
        disc = b * b - c
        t1 = -b - np.sqrt(np.maximum(disc, 0.0))
        better = (disc > 0.0) & (t1 > 1e-4) & (t1 < best_t)
        if np.any(better):
            p = ro + rd * t1[..., None]
            best_t = np.where(better, t1, best_t)
            hit_n = np.where(better[..., None], _norm(p - center), hit_n)
            hit_col = np.where(better[..., None], col, hit_col)

    valid = best_t < 1e8
    return ro + rd * np.where(valid, best_t, 0.0)[..., None], hit_n, hit_col, valid, bg


def render_raytrace(w: int = 240, h: int = 160, spp: int = 16, method: str = "golden", seed: int = 42) -> np.ndarray:
    """Render 3D soft-shadow + hemisphere AO scene using random, grid, or golden R2+Fibonacci."""
    hit_p, hit_n, hit_col, valid, bg = _trace_primary(w, h)
    idx = np.flatnonzero(valid)
    P, N, C = hit_p.reshape(-1, 3)[idx], hit_n.reshape(-1, 3)[idx], hit_col.reshape(-1, 3)[idx]
    M = len(idx)
    T, B = _build_onb(N)
    orig = P + N * 1e-3
    rng = np.random.default_rng(seed)

    g2 = plastic_root(2)
    py_i, px_i = np.unravel_index(idx, (h, w))
    cp_u = (px_i * (1.0 / g2) + py_i * (1.0 / (g2 * g2))) % 1.0
    cp_v = (px_i * (1.0 / TAU) + py_i * (1.0 / (TAU * TAU))) % 1.0

    if method == "golden":
        base_uv = golden_r_sequence(spp, d=2, offset=0.5)
        u_ao = (np.arange(spp, dtype=np.float64) + 0.5) / spp
        phi_ao_base = 2.0 * math.pi * np.arange(spp, dtype=np.float64) / TAU
    elif method == "grid":
        side = max(1, int(math.isqrt(spp)))
        gu = (np.arange(side) + 0.5) / side
        gx, gy = np.meshgrid(gu, gu)
        base_uv = np.stack([gx.ravel(), gy.ravel()], axis=-1)
        spp = len(base_uv)
    elif method == "random":
        base_uv = None
    else:
        raise ValueError(f"Unknown method: {method}")

    direct = np.zeros(M, dtype=np.float64)
    ao = np.zeros(M, dtype=np.float64)
    cp_u_step = cp_u / spp if method == "golden" else None
    cp_v_2pi = cp_v * (2.0 * math.pi) if method == "golden" else None
    for s in range(spp):
        if method == "random":
            su, sv = rng.random(M), rng.random(M)
            au, aphi = rng.random(M), rng.random(M) * (2.0 * math.pi)
        elif method == "grid":
            su, sv = np.full(M, base_uv[s, 0]), np.full(M, base_uv[s, 1])
            au, aphi = su, sv * (2.0 * math.pi)
        else:
            su = base_uv[s, 0] + cp_u
            su -= (su >= 1.0)
            sv = base_uv[s, 1] + cp_v
            sv -= (sv >= 1.0)
            au = u_ao[s] + cp_u_step
            au -= (au >= 1.0)
            aphi = phi_ao_base[s] + cp_v_2pi

        lp = LIGHT_CENTER + (su[:, None] - 0.5) * 2.0 * LIGHT_U + (sv[:, None] - 0.5) * 2.0 * LIGHT_V
        to_l = lp - orig
        dist = np.linalg.norm(to_l, axis=-1)
        ldir = to_l / np.maximum(dist[:, None], 1e-12)
        ndotl = np.maximum(0.0, np.sum(N * ldir, axis=-1))
        direct += np.where(_intersect_any(orig, ldir, dist - 1e-3), 0.0, ndotl)

        r_ao, z_ao = np.sqrt(au), np.sqrt(np.maximum(0.0, 1.0 - au))
        ao_dir = (r_ao * np.cos(aphi))[:, None] * T + (r_ao * np.sin(aphi))[:, None] * B + z_ao[:, None] * N
        ao += (~_intersect_any(orig, ao_dir, np.full(M, 3.0))).astype(np.float64)

    out = bg.copy()
    out.reshape(-1, 3)[idx] = np.clip(C * (0.95 * (direct / spp)[:, None] + 0.35 * (ao / spp)[:, None]), 0.0, 1.0)
    return np.power(np.clip(out, 0.0, 1.0), 1.0 / 2.2)


def run_raytrace_comparison(
    w: int = 240,
    h: int = 160,
    spp: int = 16,
    ref_spp: int = 128,
    seed: int = 42,
    spp_random: int | None = None,
    spp_grid: int | None = None,
    spp_golden: int | None = None,
) -> dict:
    """Compare Random MC, Regular Grid, and Golden R2+Fibonacci against a high-spp reference."""
    per_spp = {
        "random": max(1, int(spp if spp_random is None else spp_random)),
        "grid": max(1, int(spp if spp_grid is None else spp_grid)),
        "golden": max(1, int(spp if spp_golden is None else spp_golden)),
    }
    eff_ref = max(int(ref_spp), max(per_spp.values()) * 2)
    ref = render_raytrace(w, h, spp=eff_ref, method="golden", seed=999)
    results = {}
    for key, label in [("random", "Random MC"), ("grid", "Regular Grid"), ("golden", "Golden R2 + Fib")]:
        req_spp = per_spp[key]
        actual_spp = max(1, int(math.isqrt(req_spp))) ** 2 if key == "grid" else req_spp
        t0 = time.perf_counter()
        im = render_raytrace(w, h, spp=req_spp, method=key, seed=seed)
        ms = (time.perf_counter() - t0) * 1000.0
        rmse = float(np.sqrt(np.mean((im - ref) ** 2)))
        psnr = 20.0 * math.log10(1.0 / max(rmse, 1e-12))
        results[key] = {
            "label": label,
            "spp": actual_spp,
            "image": im,
            "err_map": np.clip(np.abs(im - ref) * 8.0, 0.0, 1.0),
            "rmse": rmse,
            "psnr": psnr,
            "ms": ms,
        }
    r_rand, r_gold = results["random"], results["golden"]
    rmse_ratio = r_rand["rmse"] / max(r_gold["rmse"], 1e-12)
    eq_random_spp = max(1, int(round(r_rand["spp"] * (rmse_ratio ** 2))))
    eq_random_ms = r_rand["ms"] * (eq_random_spp / max(r_rand["spp"], 1))
    speedup_eq = eq_random_ms / max(r_gold["ms"], 1e-6)
    return {
        "reference": ref,
        "width": w,
        "height": h,
        "spp": spp,
        "ref_spp": eff_ref,
        "results": results,
        "eq_random_spp": eq_random_spp,
        "eq_random_ms": eq_random_ms,
        "speedup_eq": speedup_eq,
    }
