# Transmitting Images Through 92% Packet Loss & Cutting Raytracing Rays by 4–7× With One Golden-Ratio Inequality

*No neural networks. No parity bytes. No lookup tables. Just one line of algebra: `|Δx| · |Δx'| ≥ 1`.*

---

## Two Unrelated Problems Breaking for the Exact Same Reason

Consider two classic engineering headaches:

1. **Contiguous channel blackouts.** A drone, deep-space probe, underwater sensor, or shaky link streams images or telemetry. The link drops for a second — 50%, 80%, or even 92% of the stream vanishes in one contiguous burst. Scanline order loses half the frame to a solid void. Random interleaving avoids solid bars, yet Poisson clustering still creates ugly gaps that erase fine details.
2. **Noise vs. banding in 3D raytracing.** Rendering soft area shadows and Ambient Occlusion means shooting `N` rays per pixel. Random Monte Carlo clumps rays together and produces grainy "sand". Regular grids remove grain, yet introduce hard stair-stepping bands.

Both problems share the same mathematical culprit: **random samples clump, while regular grids ring with parasitic harmonics**.

By Hurwitz's theorem, the golden ratio `τ = (1 + √5) / 2 ≈ 1.618` is the most irrational real number — the hardest to approximate by fractions. Its algebraic geometry yields a clean, deterministic, zero-table solution for both problems, packaged in the standalone open-source library **`golden-stream`** (with a browser studio where you can upload **your own image** and test blackouts live).

---

## Part 1. Blackout-Resilient Streaming via the Galois Shadow (`|Δx| · |Δx'| ≥ 1`)

### The Trick

In the golden ring `Z[τ]`, every point `x = a + b · τ` (`a, b ∈ Z`) has an algebraic conjugate — its **Galois shadow**:

```text
x  = a + b · τ     (physical coordinate, τ ≈ +1.618034)
x' = a + b · τ'    (shadow coordinate,   τ' = 1 − τ ≈ −0.618034)
```

For any two distinct points, the product of their physical distance and their shadow distance is a non-zero integer, so the inequality always holds:

```text
|Δx| · |Δx'| >= 1
```

Geometrically: **two points that are close in the shadow (`|Δx'|` small) are mathematically forced to be maximally far apart in physical space (`|Δx| >= 1 / |Δx'|`)**.

Now transmit signal samples or image pixels **sorted by their Galois shadow** (in 1D by `x'`, in 2D by shadow ball radius `|s| ≤ r` or `Z[τ]²` shadow order):
- **Any contiguous blackout (50%–92% dropped in a row)** cuts a contiguous slice *in the shadow*, so the missing pixels in physical space can never clump into a large hole. The surviving pixels form a near-optimal Delone set.
- **Periodic jammers (`T = 32`)**, which catastrophically destroy standard block interleavers (`512`-sample hole, `12.1 dB`), cannot resonate with an aperiodic `Z[τ]` shadow.
- **Join-anywhere ("fountain-like") reception:** catching just the first 8% of the stream or a random 12% slice from the middle (`44%..56%`) immediately yields a coherent image via plain linear interpolation — zero parity bytes, zero retransmits, zero stored permutation tables.

### Measured 1D Signal / Telemetry Results (`N = 2048`, plain `np.interp`, 0% overhead)

| Channel failure | Raw | Block `32×64` | Random | **Galois `Z[τ]`** | Gain over Random |
|---|---:|---:|---:|---:|---|
| **50% contiguous blackout** | hole `1024` · `14.7 dB` | `16` · `45.3 dB` | `13` · `65.4 dB` | **`2` · `73.5 dB`** | **6.5× smaller hole, `+8.1 dB`** |
| **75% contiguous blackout** | hole `1536` · `13.4 dB` | `24` · `37.2 dB` | `22` · `49.8 dB` | **`4` · `63.9 dB`** | **5.5× smaller hole, `+14.1 dB`** |
| **90% contiguous blackout** | hole `1843` · `11.1 dB` | `29` · `33.6 dB` | `50` · `36.5 dB` | **`14` · `47.9 dB`** | **3.6× smaller hole, `+11.4 dB`** |
| **Periodic jammer `T=32` (50%)** | hole `16` · `43.5 dB` | **`512` · `12.1 dB`** *(collapse)* | `12` · `64.5 dB` | **`6` · `62.4 dB`** | **2× smaller hole, `−2.1 dB`** |

On the periodic jammer, Random slightly edges out Galois in PSNR (`−2.1 dB`) for this seed, while Galois still keeps the worst-case hole 2× smaller (`6` vs `12` samples) — and the block interleaver collapses into a `512`-sample hole.


### Measured 2D RGB Image Results (`128×128`, linear interpolation, 0 neural networks)

![Galois Shadow Streaming on 2D RGB image](assets/galois_stream_demo.png)

| Packet-loss scenario | Raw | Block `8×8` | Random | **Galois `|s| ≤ r` / `Z[τ]²`** |
|---|---:|---:|---:|---:|
| **First 8% only (92% lost)** | hole `118 px` · `14.1 dB` | `7.62 px` · `23.3 dB` | `7.07 px` · `26.6 dB` | **`3.16 px` · `29.0 dB`** *(2.2× smaller hole)* |
| **Middle 12% slice (`44%..56%`)** | hole `57 px` · `12.8 dB` | `4.00 px` · `24.7 dB` | `4.47 px` · `28.8 dB` | **`3.00 px` · `29.9 dB`** |
| **80% contiguous middle blackout** | hole `52 px` · `14.6 dB` | `3.61 px` · `25.2 dB` | `4.12 px` · `32.1 dB` | **`2.24 px` · `32.0 dB`** *(nearly 2× smaller hole)* |

With **only 8% of pixels received**, Raw is a blank backdrop, Block `8×8` washes out the bands and ring, Random tears the ring apart, while **Galois `|s| ≤ r`** preserves the moon, planet stripes, and full ring intact.

### Real-Time Live Video Broadcast (`128×96`, `90%` loss, `~13 ms/frame` on CPU)

To test the idea on a **continuous live video stream** rather than a single still, the studio includes a real-time broadcast simulator (**Live Video Broadcast**): **Raw Raster**, **Random Interleave**, and **Galois Shadow `Z[τ]²`** decode every frame synchronously with the same fast multi-scale reconstructor (`~13 ms` total for all 3 streams on CPU), with live sliders for **packet loss %** or a hard **bandwidth cap (`kbps`)**, a **96% Burst Blackout** trigger, and an optional temporal progressive buffer:

| Live video scene (`90%` loss, per-frame spatial) | Raw Raster | Random Interleave | **Galois `Z[τ]²`** | Galois gain |
|---|---:|---:|---:|---|
| **Orbiting Planet & Moon** (`13.0 ms`) | `15.38 dB` (`hole 87.0 px`) | `25.51 dB` (`7.8 px`) | **`28.41 dB` (`3.2 px`)** | **`+2.90 dB`** vs Random, **`+13.03 dB`** vs Raw |
| **Drone Radar & 3 Targets** (`12.9 ms`) | `16.26 dB` (`87.0 px`) | `23.09 dB` (`7.8 px`) | **`25.02 dB` (`3.2 px`)** | **`+1.93 dB`** vs Random, **`+8.76 dB`** vs Raw |
| **FPV Flying Horizon & Road** (`13.8 ms`) | `15.38 dB` (`87.0 px`) | `25.39 dB` (`7.8 px`) | **`28.05 dB` (`3.2 px`)** | **`+2.66 dB`** vs Random, **`+12.67 dB`** vs Raw |

Hitting **96% Burst Blackout** mid-stream or throttling the link to `250 kbps` (out of a `3540 kbps` raw RGB feed) tears Raw apart and turns Random blotchy, while **Galois `Z[τ]²`** keeps the scene continuously legible with a worst-case hole radius of just `3.2 px`.

---

## Part 2. Soft-Shadow & AO Raytracing: 4–7× Fewer Rays With Zero Blue-Noise Textures

The exact same anti-clumping geometry works in 3D rendering:
- **Area light sampling:** Roberts' 2D golden generalization **`R₂`** (`g³ = g + 1`, `g ≈ 1.324718`, `α₁ = 1/g`, `α₂ = 1/g²`).
- **Hemisphere AO sampling:** the **Fibonacci sphere** on `τ` (`φ_k = 2πk / τ`, `z_k = 1 − (2k+1)/N`), per-pixel Cranley–Patterson shift by `R₂`.

![Golden R2 + Fibonacci Raytracing comparison](assets/raytrace_comparison.png)

| Sampler (vs. 128 spp reference) | `16 spp` RMSE (PSNR) | `36 spp` RMSE (PSNR) | Visual result |
|---|---:|---:|---|
| Random Monte Carlo | `0.0205` (`33.77 dB`) | `0.0133` (`37.54 dB`) | Heavy grain / "sand" |
| Regular Grid | `0.0104` (`39.68 dB`) | `0.0060` (`44.48 dB`) | Hard banding rings on spheres and floor |
| **Golden `R₂` + Fibonacci sphere** | **`0.0102` (`39.82 dB`)** | **`0.0050` (`45.99 dB`)** | **Smooth soft shadows — `2.0×` lower RMSE (~`4×` fewer rays) at 16 spp, `2.65×` (~`7×`) at 36 spp** |

In a GLSL/WGSL shader this takes 4 lines and **0 bytes of lookup textures**:

```glsl
const vec2 R2 = vec2(0.7548776662, 0.5698402909);
vec2 golden2D(int sampleIdx, vec2 pixelCoord) {
    vec2 shift = fract(pixelCoord.x * R2 + pixelCoord.y * R2.yx);
    return fract(shift + float(sampleIdx + 1) * R2);
}
```

---

## Part 3. Try It on Your Own Photo in 30 Seconds

```bash
git clone https://github.com/Volk-Arch/golden-stream.git
cd golden-stream
pip install -r requirements.txt
python run.py
```

Opens `http://127.0.0.1:8780` with three live tabs:
1. **Image Shadow Stream** — upload any JPG/PNG/WebP photo, pick a failure mode, drag loss from `10%` to `95%`, compare **Raw / Block / Random / Galois** with **PSNR, RMSE, and worst hole radius**, and download the comparison PNG.
2. **Live Video Broadcast** — stream continuous live video (`Planet / Drone / Horizon`), tune **packet loss %** or a **bandwidth cap (`kbps`)** on the fly, trigger **96% Burst Blackout**, toggle temporal accumulation, and watch the live **PSNR** chart.
3. **QMC Raytracing** — compare **Random MC / Regular Grid / Golden `R₂` + Fibonacci** with independent `spp` sliders (`Equal quality 64 / 36 / 16` shows Golden finishing in `~240 ms` vs Random's `~900 ms` at matching `~40 dB` PSNR — `~3.7×` faster wall-clock!).

---

## Honest Limits

1. **Continuous data vs. discrete binary archives.** Local interpolation recovers missing samples in images, video, audio, LiDAR, and sensor telemetry. For `.zip` / `.exe` files where 1 missing bit breaks the archive, standard FEC (Reed–Solomon / RaptorQ) is still required — though Galois interleaving pairs naturally *underneath* FEC to defeat long burst errors.
2. **Raytracing vs. production renderers.** Engines like Blender Cycles and pbrt-v4 already use Owen-scrambled Sobol, PMJ02, or precomputed Blue Noise textures, which match `R₂` quality. Golden `R₂` + Fibonacci shines whenever you want **3 lines of math, 0 bytes of GPU textures, and arbitrary non-power-of-two sample counts**.
3. **Frame buffering latency.** Sorting a frame in shadow order requires buffering one frame (or sample block) on the sender — natural for video frames (16–33 ms), whereas ultra-low-latency 1 ms audio needs smaller blocks.

---

**Source & License (Apache 2.0):** https://github.com/Volk-Arch/golden-stream
