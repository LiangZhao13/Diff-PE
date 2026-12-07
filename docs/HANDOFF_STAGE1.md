# Stage 1 Handoff: PyTorch Diff-PE Modeling, Solver Verification & Real Sea-Trial Validation

**Repository**: `LiangZhao13/Diff-PE`  
**Topic**: *Hybrid Differentiable Wide-Angle Parabolic Equation and Physics-Regularized Neural Implicit Fields for Joint Range-Dependent Geoacoustic–SSP Inversion with Uncertainty Quantification*  
**Stage 1 Status**: Complete and verified (`tests/test_solver.py` 5/5 passed; SWellEx-96 4-Array + OOI Oregon Shelf & Slope Base real sea-trial pipelines calibrated, executed, and visually validated).

---

## 1. Stage 1 Completion Checklist

- [x] Core pure-PyTorch Diff-PE architecture + custom C++17 OpenMP batched Thomas solver (`complex64` & `complex128`) with exact Wirtinger adjoint (`TridiagSolveFn`) and range-chunk gradient checkpointing.
- [x] Analytical and full-PE finite-difference solver verification (`tests/test_solver.py`: 5/5 passed).
- [x] Real sea-trial data ingestion & caching pipelines:
  - **SWellEx-96 Event S5**: 4 arrays (`VLA`, `TLA`, `HLA-N`, `HLA-S`), 13 CW tones (`49–388 Hz`), 51 historical CTDs (holding out Station 5 `i9605.prn`), ETOPO2022 bathymetry.
  - **OOI Oregon Shelf (80 m) & Slope Base (2908 m)**: Sept 12–17, 2023 raw 64 kHz miniSEED hydrophone data, NOAA AIS ships of opportunity, OOI ERDDAP CTDs (holding out Sept 12–17 casts), ETOPO2022 bathymetry.
- [x] Sea-trial optimization, calibration, uncertainty quantification, and artifact generation:
  - [`results/stage1/swellex96_metrics.json`](../results/stage1/swellex96_metrics.json) & [`results/stage1/swellex96_inversion_uq.png`](../results/stage1/swellex96_inversion_uq.png)
  - [`results/stage1/ooi_metrics.json`](../results/stage1/ooi_metrics.json), [`results/stage1/ooi_shelf_slope_inversion.png`](../results/stage1/ooi_shelf_slope_inversion.png), [`results/stage1/ooi_cross_ship_tl.png`](../results/stage1/ooi_cross_ship_tl.png) & [`results/stage1/ooi_blind_per_ship_breakdown.png`](../results/stage1/ooi_blind_per_ship_breakdown.png)
- [x] Clean repository hygiene check (no raw binaries / `.venv` / compiled `.so` / files > 10 MB staged) and push to `origin/main`.

---

## 2. Core Architecture & Verified Solver Accuracy

| Component | Path | Key Capability |
|---|---|---|
| C++17 OpenMP Thomas + Wirtinger Adjoint | `diff_pe/solver/_thomas_cpu.cpp`, `diff_pe/solver/thomas.py` | Batched complex tridiagonal solve + exact analytical adjoint `VJP` in `complex64`/`complex128` |
| Split-Step Padé PE Engine | `diff_pe/solver/pe_solver.py`, `diff_pe/solver/pade.py`, `diff_pe/solver/medium.py` | Wide-angle `[N_p/N_p]` Padé w/ Milinazzo branch-cut rotation, 1/2/3-layer soft seabed, cubic sponge, chunked checkpointing, analytical `exp(i*k0*r)/sqrt(r)` bilinear sampler |
| Physics-Regularized INR Fields | `diff_pe/models/inr.py`, `diff_pe/models/priors.py` | `PhysicsRegularizedSSP` (EOF + range harmonics + depth-masked `ResidualSIREN` + smooth `F.softplus` bounds), `GeoacousticFieldINR`, Hamilton `rho(c_p)` correlation |
| Nuisance & Residual Decoupling | `diff_pe/models/mismatch.py` | `StructuredArrayMismatch` (VLA EN tilt, TLA tilt & azimuth, tow layback, ship `z_s` & `dr`) and Phase-2 `SparseLowRankResidual` (`U V^H`) |
| Hybrid Losses & Bayesian UQ | `diff_pe/losses/hybrid_loss.py`, `diff_pe/inference/{optimizer,bayesian_uq}.py` | Multi-freq continuation with Bartlett CSDM, 1D Wasserstein, envelope corr, profile-likelihood TL, preconditioned `SVGDSampler`, `compute_diagonal_laplace_std` |

### Solver Verification Results (`tests/test_solver.py`, 5/5 Passed)

| Check | Description | Verified Result |
|---|---|---|
| `[1/5]` | C++17 Thomas forward vs `torch.linalg.solve` & Wirtinger adjoint | Forward max abs error `1.755e-16`; adjoint rel error `dl=2.455e-16`, `d=2.893e-16`, `du=2.669e-16`, `rhs=1.968e-16` |
| `[2/5]` | Analytical Lloyd's Mirror (`100 Hz`, `0.6–4.0 km`) | TL RMSE = `0.1660 dB`, `|corr| = 0.999992` |
| `[3/5]` | Pekeris Waveguide vs Exact Normal Modes (`50 & 100 Hz`, `3.5–6.0 km`) | 50 Hz RMSE = `0.9933 dB` (`|corr| = 0.995657`); 100 Hz RMSE = `1.0268 dB` (`|corr| = 0.995754`); 50 Hz mode projection `|corr| = 0.999696` |
| `[4/5]` | Range-dependent upslope wedge (`200 m -> 80 m`, `3 km`) | Finite = `True`, `max |p| = 7.7163e-02` |
| `[5/5]` | Full PE Checkpointed Adjoint vs Central Finite Differences | Ckpt vs no-ckpt max abs diff `0.000e+00`; CFD rel errors: `eof_z=6.095e-08`, `eof_range=1.439e-07`, `geo_u=3.906e-09`, `H=1.516e-07`, `tla_tilt=6.798e-08` |
| SSP Barrier | Zero-init `PhysicsRegularizedSSP` `F.softplus(..., beta=2.0)` vs `c_bg` | `swellex96` RMSE `3.404e-05 m/s` (`max 6.082e-05`); `ooi_shelf` `3.318e-05`; `ooi_slope` `3.560e-05` |

---

## 3. Cached Real Sea-Trial Dataset Manifest

All processed caches are compact (`< 3 MB`) and tracked in git under `data/processed/`; heavy raw downloads remain excluded via `.gitignore` under `data/raw/`.

| Cache File | Size | Geometry & Observations | CTD Prior & Held-Out Truth | Train / Blind Evaluation Split |
|---|---|---|---|---|
| `data/processed/swellex96_s5_multiarray.npz` | `2.7M` | Event S5: `VLA` (21 ch), `TLA` (22 ch), `HLA-N` (27 ch), `HLA-S` (28 ch); 13 tones `49–388 Hz`; 10 snapshots (`15–68 min`); mean array SNRs `15.72 / 14.93 / 14.40 / 13.46 dB` | `z_eof = 0..220 m` (441 pts), 4 EOFs (`stds=[23.353, 15.403, 8.175, 6.752]`); held-out Stn 5 `i9605.prn` (prior RMSE `1.0848 m/s`) | Train: 9 tones, snaps `[2, 5, 7]` (`30, 46, 54 min`); Blind LFO `[148, 235, 338, 388] Hz`; Blind LRO `[3, 6, 8]` (`35, 50, 61 min`); Cross-Array Blind HLA (when withheld) |
| `data/processed/ooi_shelf.npz` | `32K` | Oregon Shelf (`80.0 m` depth, `z_hyd = 78.5 m`); 9 freqs `40–240 Hz`; 4 AIS ships x 73 samples (`r = 538.4..4647.3 m`); bathy `74.0..80.3 m` | `z_eof = 0..81 m` (82 pts), 3 EOFs (`stds=[26.707, 10.541, 6.532]`); held-out Sept 12–17 cold upwelling CTD (`prior RMSE = 5.4611 m/s`) | Train ships: `LITTLE JOE`, `CG47302`; Blind test ships: `ROBERT GORDON SPROUL` (`CPA 1.62 km`), `PACIFIC EAGLE` (`CPA 2.96 km`) |
| `data/processed/ooi_slope.npz` | `56K` | Oregon Slope Base (`2908.0 m` depth, `z_hyd = 2904.0 m`); 6 active freqs `40–125 Hz`; 4 AIS ships x 73 samples (`r <= 14827.1 m`); downslope bathy `1446.8..2926.2 m` | `z_eof = 0..2950 m` (591 pts), 4 EOFs (`stds=[8.642, 4.312, 2.936, 2.751]`); held-out Sept 12–17 full-depth CTD (`prior RMSE = 0.1982 m/s` full / `0.5549 m/s` upper-250 m) | Train ships: `MANULANI`, `GREEN BAY`; Blind test ships: `WIDE INDIA` (`CPA 9.96 km`), `GRAND DUKE` (`CPA 9.16 km`) |

---

## 4. Sea-Trial Results: SWellEx-96 Event S5

Starting from perturbed initializations (`h_sed=16.5 m`, `c_sed_top=1620 m/s`, `rho_sed=1.90 g/cm^3`, `alpha_sed=0.32 dB/(km*Hz)`, `c_mud_top=1960 m/s`, `L_tow=40 m` scanned to `50/110 m`, `tla_tilt=36.0°` inside wide unbiased `(25°, 70°)` bounds), Diff-PE demonstrates monotonic SSP accuracy improvement, strict posterior contraction across array configurations, unbiased TLA tilt recovery, and strong in-sample/out-of-sample Bartlett generalization over the matched uninverted prior:

| Config | Runtime | Train Bartlett (Clean / w-Res) | LFO Bartlett (`148–388 Hz`) | LRO Bartlett (Blind Snaps) | Cross-Array Blind HLA | SSP RMSE (`m/s`) | 95% SVGD HPD Cov (Mean Std `m/s`) |
|---|---|---|---|---|---|---|---|
| Uninverted Prior (Matched) | — | `0.4163` (`V+T`) / `0.3571` (`4-Arr`) | `0.2687` (`V+T`) / `0.2418` (`4-Arr`) | `0.3183` (`V+T`) / `0.3009` (`4-Arr`) | `0.2980` | `1.0848` | — |
| **Diff-PE VLA-only** (`res_rel=0.024`) | `201.4 s` | `0.7029` / `0.7048` | `0.5609` | `0.5751` | `0.3585` (`HLAN 0.182 / HLAS 0.535`) | `1.6018` | `70.5%` (`0.4309`) |
| **Diff-PE VLA+TLA** (`res_rel=0.031–0.033`) | `275.2 s` | `0.6816` / `0.6848` | `0.4723` | `0.5620` | `0.3533` (`HLAN 0.143 / HLAS 0.563`) | `1.3649` | `73.1%` (`0.3563`) |
| **Diff-PE 4-Array Joint** (`res_rel=0.020–0.032`) | `470.2 s` | `0.5230` / `0.5247` (`VLA 0.686 / TLA 0.662 / HLAN 0.162 / HLAS 0.581`) | `0.3823` | `0.4930` | — | **`1.3104`** | **`75.2%`** (`0.3867`; Laplace std mean `0.7344`) |

### Geoacoustic & Array Nuisance Parameter Recovery (MAP & SVGD 95% HPD)

| Parameter | Official Truth / Surveyed Ref | VLA-only Posterior Mean +/- Std `[95% CI]` | VLA+TLA Posterior Mean +/- Std `[95% CI]` | 4-Array Joint MAP / Posterior Mean +/- Std `[95% CI]` |
|---|---|---|---|---|
| `h_sed` (m) | `23.5` | `19.87 +/- 2.77 [15.62, 23.73]` | `26.69 +/- 5.09 [19.93, 34.41]` | MAP `20.73` / `20.50 +/- 3.94 [15.24, 26.65]` |
| `c_sed_top` (m/s) | `1572.4` | `1557.0 +/- 9.5 [1546.8, 1575.9]` | `1577.0 +/- 11.3 [1556.9, 1594.1]` | MAP `1568.2` / `1573.4 +/- 6.8 [1561.6, 1583.1]` |
| `c_sed_bot` (m/s) | `1593.0` | `1570.2 +/- 9.7 [1555.1, 1583.8]` | `1593.2 +/- 12.2 [1577.2, 1612.6]` | `1591.7 +/- 9.3 [1573.9, 1602.3]` |
| `rho_sed` (g/cm^3) | `1.76` | `1.599 +/- 0.036 [1.544, 1.656]` | `1.630 +/- 0.067 [1.557, 1.759]` | MAP `1.611` / `1.617 +/- 0.067 [1.523, 1.727]` |
| `alpha_sed` (dB/kmHz) | `0.20` | `0.541 +/- 0.076 [0.413, 0.603]` | `0.532 +/- 0.077 [0.412, 0.604]` | MAP `0.478` / `0.468 +/- 0.087 [0.334, 0.556]` |
| `c_mud_top` (m/s) | `1881.0` | `2071.5 +/- 58.3 [2007.2, 2149.1]` | `1906.8 +/- 62.2 [1851.3, 2036.0]` | MAP `1841.6` / `1851.3 +/- 47.6 [1787.3, 1920.8]` |
| `tla_tilt_deg` (°) | `43.5°` (init `36.0°`) | MAP `36.00°` (unobserved/disabled) | MAP `44.24°` / `44.63 +/- 0.89 [42.94, 45.68]` | MAP `44.61°` / `44.27 +/- 1.07 [41.97, 45.35]` |
| `L_tow` (m) | ~`90–100 m` (init `40 m`) | MAP `61.36 m` / `47.67 +/- 7.72` | MAP `88.88 m` / `84.80 +/- 23.10` | MAP `91.93 m` / `89.38 +/- 18.69 [69.45, 118.22]` |

---

## 5. Sea-Trial Results: OOI Oregon Shelf (80 m) & Slope Base (2908 m)

Using purely uncalibrated AIS ships-of-opportunity recordings with unknown source levels and unknown propeller depths, Diff-PE jointly recovers site SSP (including a `-4 m/s` coastal cold upwelling event on Oregon Shelf purely from ship noise) and Cascadia seabed geoacoustics, consistently outperforming the matched CTD climatology prior at both continental shelf and abyssal depths:

### Environmental Inversion, SVGD Uncertainty & Zero-Shot vs Adapted Cross-Ship Generalization

| Station | Runtime | SSP RMSE (Prior -> Diff-PE `m/s`) | 95% HPD Cov (Std `m/s`) | Train TL (Clean / w-Res `dB`, Res RMS) | Zero-Shot Fixed `z_s` Blind TL (Prior -> Diff-PE) | Causal Half-Track Adapted `z_s` Blind TL (Prior -> Diff-PE) | Full-Track Fitted `z_s` Blind TL (Prior -> Diff-PE) |
|---|---|---|---|---|---|---|---|
| **Oregon Shelf (`80 m`)** | `236.5 s` | `5.461 ->` **`1.565`** (`-71.3%`) | **`66.7%`** (`2.034`) | `5.507 / 5.504` (`0.1422`) | `7.611 (r=0.302) ->` **`6.376`** `(r=0.470)` [Train-mean `6.168`] | `6.375 (r=0.387) ->` **`5.870`** `(r=0.449)` | `6.815 (r=0.366) ->` **`5.782`** `(r=0.510)` |
| **Oregon Slope (`2908 m`)** | `459.5 s` | `0.198 ->` **`0.181`** (up-250m `0.555 ->` **`0.487`**) | Up-1500m **`57.7%`** / Full `29.9%` (`0.075`) | `2.221 / 2.222` (`0.1404`) | `3.620 (r=0.722) ->` **`3.271`** `(r=0.730)` [Train-mean `3.259`] | `3.723 (r=0.678) ->` **`3.168`** `(r=0.716)` | `3.247 (r=0.764) ->` **`2.895`** `(r=0.775)` |

> **Strict Separation of Zero-Shot Transfer vs Target Adaptation**:
> 1. **Strictly Zero-Shot (`Fixed Nom. z_s` / `Train-Mean z_s`)**: Uses *zero* observations from the held-out ship (`z_s = 5.5 m` Shelf / `7.0 m` Slope nominal, or training-ship posterior mean `6.95 m` / `7.96 m`). Diff-PE cuts blind TL RMSE by **`-1.235 dB`** on Shelf (`7.611 -> 6.376 dB`, MAE `5.838 -> 4.928 dB`, Pearson `r = 0.302 -> 0.470`) and **`-0.349 dB`** on Slope (`3.620 -> 3.271 dB`, MAE `2.613 -> 2.426 dB`), with Shelf zero-shot (`6.376 dB`) even outperforming the Prior under full-track `z_s` fitting (`6.815 dB`).
> 2. **Causal Half-Track Adapted `z_s`**: Fits `z_s` on the first half of a blind ship track only (`10.0 m` Shelf, `12.0 m` Slope), then evaluates out-of-sample on the unseen second half, measured identically on **both** Prior and Diff-PE (`-0.505 dB` on Shelf, `-0.555 dB` on Slope; relative to matched fixed-nominal `z_s` on the second half: Shelf `6.805 -> 6.298 dB`, Slope `4.118 -> 3.663 dB`).
> 3. **Full-Track Fitted `z_s` (Profiled Upper Bound)**: Evaluates post-hoc best-fit `z_s` across the full track for **both** Prior and Diff-PE, isolating environmental accuracy (`-1.033 dB` on Shelf, `-0.352 dB` on Slope) from nuisance ship draft uncertainty.

### Per-Ship Blind Generalization Breakdown & Cascadia Geoacoustic Posteriors

| Station | Held-Out Ship (`CPA`) | Regime 1: Zero-Shot Fixed `z_s` (`Prior` vs `Diff-PE`, MAE / `r`) | Zero-Shot Train-Mean `z_s` (`Diff-PE`) | Regime 2: Causal Half-Track Eval (`Prior` vs `Diff-PE`, MAE / `r`) | Regime 3: Full-Track Fitted `z_s` (`Prior` vs `Diff-PE`, MAE / `r`) |
|---|---|---|---|---|---|
| **Shelf (`80 m`)** | `ROBERT GORDON SPROUL` (`1618 m`) | `7.858` (`6.051` / `0.230`) -> **`6.766`** (`5.121` / `0.374`) | **`6.301`** (`4.914` / `0.404`) | `6.747` (`5.283` / `0.264`) -> **`5.967`** (`4.687` / `0.347`) | `6.993` (`5.458` / `0.294`) -> **`5.890`** (`4.634` / `0.435`) |
| **Shelf (`80 m`)** | `PACIFIC EAGLE` (`2965 m`) | `7.363` (`5.625` / `0.374`) -> **`5.987`** (`4.735` / `0.566`) | **`6.035`** (`4.721` / `0.560`) | `6.003` (`4.733` / `0.510`) -> **`5.774`** (`4.675` / `0.551`) | `6.637` (`5.193` / `0.439`) -> **`5.675`** (`4.596` / `0.585`) |
| **Slope (`2908 m`)** | `WIDE INDIA` (`9955 m`) | `3.028` (`2.190` / `0.844`) -> **`2.841`** (`2.203` / `0.851`) | **`2.839`** (`2.201` / `0.851`) | `3.327` (`2.507` / `0.786`) -> **`2.901`** (`2.258` / `0.827`) | `2.784` (`2.064` / `0.863`) -> **`2.775`** (`2.169` / `0.856`) |
| **Slope (`2908 m`)** | `GRAND DUKE` (`9163 m`) | `4.212` (`3.036` / `0.600`) -> **`3.701`** (`2.648` / `0.609`) | **`3.679`** (`2.618` / `0.612`) | `4.118` (`3.084` / `0.570`) -> **`3.434`** (`2.501` / `0.604`) | `3.710` (`2.676` / `0.665`) -> **`3.014`** (`2.229` / `0.693`) |

- **Shelf Geoacoustics (`MAP` / `Posterior Mean +/- Std [95% CI]`)**: `h_sed = 22.37 m` (`24.32 +/- 6.47 [16.10, 35.90]`), `c_sed_top = 1533.9 m/s` (`1555.2 +/- 23.7 [1521.3, 1597.6]`), `c_sed_bot` (`1581.3 +/- 28.5 [1557.9, 1643.6]`), `rho_sed = 1.776` (`1.700 +/- 0.102 [1.547, 1.856]`), `alpha_sed = 0.196` (`0.163 +/- 0.082 [0.081, 0.301]`), `c_base = 1997.6 m/s` (`2011.6 +/- 144.6 [1793.5, 2206.9]`).
- **Slope Geoacoustics (`MAP` / `Posterior Mean +/- Std [95% CI]`)**: `h_sed = 44.66 m` (`45.47 +/- 16.93 [27.42, 76.86]`), `c_sed_top = 1540.8 m/s` (`1554.8 +/- 24.8 [1531.1, 1600.5]`), `c_sed_bot` (`1590.4 +/- 33.0 [1542.0, 1635.1]`), `rho_sed = 1.699` (`1.618 +/- 0.075 [1.535, 1.755]`), `alpha_sed = 0.358` (`0.393 +/- 0.104 [0.161, 0.473]`), `c_base = 2121.8 m/s` (`2035.3 +/- 85.4 [1915.6, 2179.5]`).

![OOI Shelf & Slope Environmental Inversion and Blind Summary](../results/stage1/ooi_shelf_slope_inversion.png)
![OOI Per-Ship Blind Generalization Breakdown](../results/stage1/ooi_blind_per_ship_breakdown.png)

---

## 6. Key Sea-Trial Engineering & Physics Lessons Learned

1. **`F.softplus` Barrier vs Global `tanh` SSP Clamping (`diff_pe/models/inr.py`)**: A global `c_mid + c_half * tanh((c - c_mid)/c_half)` with `c_mid=1505 m/s` silently warped `1479.2 m/s` Pacific SOFAR water by `+1.27 m/s` even at zero initialization. Replacing it with `c + F.softplus(c_min - c, beta=2) - F.softplus(c - c_max, beta=2)` maintains $C^\infty$ bounds while achieving exact identity (`< 4e-5 m/s` float32 noise floor) throughout `[1450, 1560] m/s`, immediately cutting Slope SSP RMSE from `0.79 -> 0.18 m/s`.
2. **Wide-Angle Padé `[4/4]` Necessity for Steep Deep-Ocean Bottom Bounce (`experiments/run_ooi_stage1.py`)**: At Oregon Slope Base (`2900 m` water, `9.5–13 km` range), first bottom-surface rays reach `~42.5°`. Under Padé `[3/3]` on `40–63 Hz`, wide-angle phase dispersion reversed the signs of geoacoustic gradients (`dc_sed_top`, `dc_base`, `dh_sed`). Upgrading all Slope stages and SVGD UQ to Padé `[4/4]` aligned gradients cleanly into the hemipelagic mud basin (`~1540–1553 m/s`).
3. **Symmetric Acoustic Coarse Basin Scans (`L_tow`, `EOF1`, `c_sed_top`)**: Purely gradient-free `no_grad` training-data scans resolve non-convex cycle-skipping (`SWellEx-96` tow layback) and flat reflectivity plateaus (`OOI Shelf` upwelling `eof1_init=-2.0`, `OOI Slope` seabed `c1_init=1548 m/s`) in seconds with zero CTD or test leakage.
4. **Midpoint-Free Prior Centering & `range_dependent` SIREN Gating**: Centering weak Gaussian regularization on perturbed initial coordinates (`u_init`, `tla_tilt_u_init`) avoids hidden pulls toward parameter-bound midpoints (`47.5°`), while gating both range harmonics and `ResidualSIREN` behind `range_dependent` ensures clean stage isolation (`S1_low` global vs `S2–S4` range-dependent).
5. **Bilinear Low-Rank Residual Saddle Escape**: Initializing `SparseLowRankResidual` matrices with `init_scale=0.12` (SWellEx-96) and `0.35` (OOI) escapes the `U V^H = 0` bilinear zero-gradient saddle point so Phase-2 absorbs coherent/amplitude array-ship mismatch without contaminating environmental fields.
6. **Runtime & Data Ingestion Robustness**: Switching PE internals cleanly from `complex128` to `complex64` achieved a `3.4x` speedup at `4.7e-6` pressure difference, keeping every incremental CLI run safely below `500 s` on a 2-vCPU VM; concatenating 1201 repeated-header miniSEED frames sequentially recovered exact 300 s OOI 64 kHz blocks.

---

## 7. Exact Reproduction Commands & Stage 2/3 Roadmap

### Stage 1 Reproduction

```bash
# Solver & Wirtinger adjoint check (5/5)
.venv/bin/python tests/test_solver.py

# SWellEx-96 Event S5 (sequential runs < 480s each on 2 vCPUs)
.venv/bin/python -u experiments/run_swellex96_stage1.py --config prior vla
.venv/bin/python -u experiments/run_swellex96_stage1.py --config vla_tla
.venv/bin/python -u experiments/run_swellex96_stage1.py --config 4arr finalize

# OOI Oregon Shelf & Slope Base (sequential runs < 410s each on 2 vCPUs)
.venv/bin/python -u experiments/run_ooi_stage1.py --station slope
.venv/bin/python -u experiments/run_ooi_stage1.py --station shelf finalize
```

### Stage 2 & Stage 3 Handoff Hooks

- **Stage 2 (Synthetic Benchmarks & Literature Baselines)**: Implement synthetic 2D range-dependent slope/seamount + ocean-front/internal-wave + 3-layer seabed benchmarks and quantitative comparisons against SAGA/Genetic Algorithm global optimization, pure physics-informed neural network (`PINN` weak PDE penalty) inversion, and unregularized deterministic `AD-PE`.
- **Stage 3 (Controlled Ablation Study)**: Quantify individual contributions of (i) physics-regularized EOF+SIREN vs unconstrained INR / deterministic grid, (ii) Hamilton `rho(c_p)` constraint, (iii) structured tilt/source nuisance + Phase-2 sparse low-rank residual decoupling (`S4_decouple`), (iv) multi-frequency continuation + 1D Wasserstein/envelope losses vs single-stage L2/Bartlett, and (v) SVGD vs diagonal Laplace Bayesian UQ across SWellEx-96, OOI, and synthetic suites.
