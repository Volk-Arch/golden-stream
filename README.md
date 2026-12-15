# Golden Stream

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
- Switch to the **QMC Raytracing** tab, tune individual ray counts (`spp`) for each sampler (`Equal quality 64/36/16` or `Equal rays 16/16/16`), and compare **Random MC / Regular Grid / Golden `R₂` + Fibonacci**.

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
