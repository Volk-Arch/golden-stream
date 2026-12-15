# Golden Stream

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25250710.svg)](https://doi.org/10.5281/zenodo.25250710)
![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-green.svg)

**[English](README.md) | [Русский](README.ru.md)**

**Blackout-resilient image/signal streaming via the Galois shadow (`|Δx|·|Δx'| ≥ 1`) + Golden `R₂` & Fibonacci-sphere raytracing — with a built-in interactive browser studio.**

Zero neural networks. Zero redundant parity bytes. Zero lookup tables. Only `numpy`, `scipy`, and `pillow`.

![Galois Shadow Streaming comparison](docs/assets/galois_stream_demo.png)

---

## Why it works (one-line math)

In the golden ring `Z[τ]` (`τ = (1 + √5) / 2`), every point `x = a + b·τ` has an algebraic conjugate ("shadow") `x' = a + b·τ'` satisfying:

```text
|Δx| · |Δx'| >= 1
```

Points that sit next to each other in **shadow order** are forced to be maximally far apart in **physical space**:
- **Streaming & telemetry:** transmit pixels or audio samples sorted by their Galois shadow. Any contiguous blackout (50%, 80%, or even 92% of the stream lost) or periodic jammer removes a contiguous block *in the shadow* — so the surviving samples form a maximally uniform Delone set in the image with **2×–6.5× smaller worst-case holes** than random interleaving and **+8.1 to +14.1 dB** higher PSNR on contiguous blackouts.
- **Raytracing (soft shadows & AO):** sample area lights with the 2D golden generalization (`R₂`) and hemispheres with the Fibonacci sphere — **2.0× lower RMSE (~4× fewer rays) at 16 spp, 2.65× (~7×) at 36 spp** vs Random Monte Carlo, with zero banding (unlike regular grids) and zero lookup textures (unlike Blue Noise).

---

## Verified Numbers

### 1. 1D Signal / Telemetry (`N = 2048`, plain `np.interp`, 0% parity overhead)

| Channel blackout | Raw | Block 32×64 | Random | **Galois `Z[τ]`** |
|---|---:|---:|---:|---:|
| **50% contiguous blackout** | hole `1024` · `14.7 dB` | `16` · `45.3 dB` | `13` · `65.4 dB` | **`2` · `73.5 dB` (`+8.1 dB`)** |
| **75% contiguous blackout** | hole `1536` · `13.4 dB` | `24` · `37.2 dB` | `22` · `49.8 dB` | **`4` · `63.9 dB` (`+14.1 dB`)** |
| **90% contiguous blackout** | hole `1843` · `11.1 dB` | `29` · `33.6 dB` | `50` · `36.5 dB` | **`14` · `47.9 dB` (`+11.4 dB`)** |
| **Periodic jammer `T=32` (50%)** | hole `16` · `43.5 dB` | **`512` · `12.1 dB`** | `12` · `64.5 dB` | **`6` · `62.4 dB` (hole 2× smaller, `−2.1 dB`)** |

### 2. 2D RGB Image (`128×128`, linear interpolation, 0 neural networks)

| Packet-loss scenario | Raw | Block 8×8 | Random | **Galois `|s| ≤ r` / `Z[τ]²`** |
|---|---:|---:|---:|---:|
| **First 8% only (92% dropped)** | hole `118 px` · `14.1 dB` | `7.62 px` · `23.3 dB` | `7.07 px` · `26.6 dB` | **`3.16 px` · `29.0 dB` (2.2× smaller hole)** |
| **Middle 12% slice (`44%..56%`)** | hole `57 px` · `12.8 dB` | `4.00 px` · `24.7 dB` | `4.47 px` · `28.8 dB` | **`3.00 px` · `29.9 dB`** |
| **80% contiguous middle blackout** | hole `52 px` · `14.6 dB` | `3.61 px` · `25.2 dB` | `4.12 px` · `32.1 dB` | **`2.24 px` · `32.0 dB`** |

### 3. 3D Raytracing (soft area shadows + Ambient Occlusion)

![Golden R2 + Fibonacci Raytracing comparison](docs/assets/raytrace_comparison.png)

| Sampler | `16 spp` RMSE (PSNR) | `36 spp` RMSE (PSNR) | Visual artifact |
|---|---:|---:|---|
| Random MC | `0.0205` (`33.77 dB`) | `0.0133` (`37.54 dB`) | Heavy grain / "sand" |
| Regular Grid | `0.0104` (`39.68 dB`) | `0.0060` (`44.48 dB`) | Hard banding rings |
| **Golden `R₂` + Fibonacci sphere** | **`0.0102` (`39.82 dB`)** | **`0.0050` (`45.99 dB`)** | **Smooth shadows, 2.0× lower RMSE (~4× fewer rays) at 16 spp, 2.65× (~7×) at 36 spp** |


### 4. Hybrid transform coding + Galois shadow (experimental, equal bit budget, `128×128`)

Idea: split the image into a **base layer** (silhouette — DCT block DCs or a 5/3 wavelet thumbnail, JPEG 2000-style lifting) and **detail coefficients ordered by Galois shadow**. Details are coded with a **real adaptive arithmetic coder** (512-symbol packets, byte-exact rates; a packet touched by loss dies whole). Every method gets the same bit budget. Base placement: **head** (fountain/blackout-optimal) or **spread** evenly through the stream (0 extra bytes — pure ordering) so mid-stream joins still catch part of the silhouette.

| Budget & channel | Raw + Galois | DCT progressive (raster) | **DCT + Galois** | **5/3 wavelet + Galois** |
|---|---:|---:|---:|---:|
| **1 bpp, no loss** | `24.3 dB` | **`27.7 dB`** | `27.6 dB` | `21.0 dB` |
| **2 bpp, no loss** | `28.7 dB` | **`40.0 dB`** | `39.0 dB` | `22.8 dB` |
| **4 bpp, no loss** | `32.7 dB` | **`44.5 dB`** | **`44.5 dB`** | `27.3 dB` |
| **2 bpp, 80% blackout** | `20.1 dB` | `15.1 dB` | **`19.5 dB`** | `17.7 dB` |
| **2 bpp, middle 12% slice (base head)** | **`19.4 dB`** | `10.7 dB` | `10.7 dB` | `10.5 dB` |
| **2 bpp, middle 12% slice (base spread)** | **`19.4 dB`** | `14.3 dB` | `14.9 dB` | `10.5 dB` |
| **4 bpp, middle 12% slice (base spread)** | **`20.1 dB`** | `12.6 dB` | `17.3 dB` | `14.7 dB` |
| **2 bpp, jammer (50%, period 32 packets)** | **`24.7 dB`** | `17.7 dB` | `20.8 dB` | `18.4 dB` |

- **Compression wins:** at 2 bpp the DCT hybrid reaches `39–40 dB` vs `28.7 dB` for raw pixels at the same budget — codec-level quality at 1/12 the weight of raw RGB (full DCT stream: `4.26 bpp`, quantization ceiling `44.5 dB`).
- **Galois protects the compressed stream:** under an 80% contiguous blackout, raster-order DCT collapses (`15.1 dB`) while shadow-ordered DCT keeps `19.5 dB` — the base layer survives and lost details are scattered, not clumped.
- **Spread base recovers mid-join:** interleaving the base layer (no extra bytes) lifts the middle-slice case from `10.7 → 14.9 dB` at 2 bpp and `10.6 → 17.3 dB` at 4 bpp — at the cost of prefix/blackout quality, so the placement is switchable.
- **Honest trade-offs:** Raw+Galois still leads on pure mid-join and periodic jamming; the 5/3 wavelet has a higher ceiling (`46.8 dB`) and a clean low-budget silhouette but a heavier detail stream.

---

## Quick Start

```bash
git clone https://github.com/Volk-Arch/golden-stream.git
cd golden-stream
pip install -r requirements.txt
python run.py
```

*(Or `python -m golden_stream` — launches the browser studio at `http://127.0.0.1:8780`.)*

### 1. Interactive Browser Demo (upload YOUR own image!)

Running `python run.py` opens `http://127.0.0.1:8780`, where you can:
- Upload **any JPG/PNG/WebP photo** (or use the built-in ringed planet scene);
- Pick the loss mode (**First X% only**, **Middle slice**, **Contiguous blackout**, **Periodic jammer**), loss percentage (`10%–95%`), and resolution (`64–224 px`);
- Compare **Raw / Block / Random / Galois `|s| ≤ r` / Galois `Z[τ]²`** side-by-side with exact **PSNR**, **RMSE**, **worst hole radius**, and download the comparison PNG;
- Switch to the **Live Video Broadcast** tab to stream continuous live video (3 scenes: orbiting planet, drone radar, FPV flying horizon) over a lossy or bandwidth-capped (`kbps`) channel, inject **96% burst blackouts** on the fly, toggle temporal progressive accumulation, and watch live **PSNR** curves comparing **Raw / Random / Galois `Z[τ]²`**;
- Switch to the **QMC Raytracing** tab, tune individual ray counts (`spp`) for each sampler (`Equal quality 64/36/16` or `Equal rays 16/16/16`), and compare **Random MC / Regular Grid / Golden `R₂` + Fibonacci**;
- Switch to the **Hybrid Codec Stream** tab to compare **Raw+Galois / DCT raster / DCT+Galois / 5/3 wavelet+Galois** at an equal bit budget (`0.25–4 bpp`, real arithmetic coding) under blackouts, mid-stream joins, and jammers, with switchable base-layer placement — with your own photo too.

### 2. Python API

```python
from golden_stream import load_image_array, run_stream_experiment

img = load_image_array("photo.jpg", max_side=128)
exp = run_stream_experiment(img, loss_pct=92.0, mode="first")

for key, m in exp["results"].items():
    print(f"{m['label']:16s} | PSNR={m['psnr']:5.2f} dB | max_hole={m['max_hole_r']:.2f} px")
```

---

## Honest Scope & Limits

- **Continuous signals vs. binary files:** Galois shadow streaming works on continuous physical data (images, video frames, audio, LiDAR, telemetry) where local interpolation recovers missing samples. For discrete binary archives (`.zip`, `.exe`) where 1 missing bit breaks the file, standard FEC (Reed–Solomon / RaptorQ) is still required — though Galois interleaving pairs cleanly *underneath* FEC to defeat burst errors.
- **Raytracing vs. production renderers:** Large engines (Blender Cycles, pbrt-v4) already use Owen-scrambled Sobol, PMJ02, or precomputed Blue Noise textures, which match `R₂` quality. Golden `R₂` + Fibonacci shines when you want **3 lines of math and 0 bytes of lookup textures** (GLSL/WGSL shaders, WebGPU, indie/embedded renderers).

---

## License

Apache License 2.0 — Copyright 2026 Igor Kriusov. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
