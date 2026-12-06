# Diff-PE

**Hybrid Differentiable Wide-Angle Parabolic Equation and Physics-Regularized Neural Implicit Fields for Joint Range-Dependent Geoacoustic–SSP Inversion with Uncertainty Quantification**

`Diff-PE` is a pure-PyTorch end-to-end differentiable underwater acoustic propagation and inversion framework powered by a custom C++17 OpenMP batched Split-Step Padé tridiagonal solver with exact Wirtinger adjoint gradients (`complex64` & `complex128`), gradient checkpointing over range chunks, physics-regularized EOF + SIREN sound-speed fields, Hamilton rock-physics geoacoustic priors, structured array/ship nuisance decoupling, multi-frequency continuation with 1D Wasserstein / Bartlett / profile-likelihood objectives, and SVGD / Laplace Bayesian uncertainty quantification.

---

## Architecture

- [`diff_pe/solver/`](diff_pe/solver/): Differentiable wide-angle energy-conserving Split-Step Padé PE (`DiffPESolver`), Collins/Milinazzo branch-cut rotation (`pade.py`), differentiable multi-layer seabed builder (`medium.py`), and custom C++17 OpenMP Thomas solver with exact Wirtinger adjoint (`_thomas_cpu.cpp`, `thomas.py`).
- [`diff_pe/models/`](diff_pe/models/):
  - `PhysicsRegularizedSSP`: EOF ocean basis + range harmonics + depth-masked `ResidualSIREN` non-EOF front/internal-wave residual.
  - `GeoacousticFieldINR`: Range-dependent 1/2/3-layer seabed parameters with physical tanh bounds.
  - `PhysicsPriors`: EOF Gaussian, spatial smoothness, neural residual sparsity, and Hamilton density–speed (`rho(c_p)`) priors.
  - `StructuredArrayMismatch` & `SparseLowRankResidual`: Joint array tilt / layback / ship propeller depth nuisances and Phase-2 low-rank mismatch absorption.
- [`diff_pe/losses/`](diff_pe/losses/): Cycle-skipping-resistant `wasserstein_1d_loss`, `envelope_correlation_loss`, `bartlett_csdm_loss`, and `profile_likelihood_tl_loss`.
- [`diff_pe/inference/`](diff_pe/inference/): `MultiFreqContinuationOptimizer`, `SVGDSampler`, `compute_diagonal_laplace_std`, and `summarize_posterior`.
- [`data_pipelines/`](data_pipelines/): Automated downloaders and feature pipelines for **SWellEx-96 Event S5** (VLA, TLA, HLA-N, HLA-S, 51 CTDs, ETOPO2022) and **OOI Oregon Shelf (80 m) & Slope Base (2900 m)** (64 kHz hydrophones, NOAA AIS ships of opportunity, OOI ERDDAP CTDs, ETOPO2022).
- [`experiments/`](experiments/): Reproducible Stage 1 sea-trial scripts (`run_swellex96_stage1.py`, `run_ooi_stage1.py`).
- [`tests/`](tests/): Solver & adjoint verification suite (`test_solver.py`).

---

## Quickstart & Stage 1 Reproduction

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 1. Verify solver accuracy & Wirtinger adjoint gradients
.venv/bin/python tests/test_solver.py

# 2. SWellEx-96 Event S5 4-Array Joint Inversion & UQ (uses cached data/processed/swellex96_s5_multiarray.npz)
.venv/bin/python -u experiments/run_swellex96_stage1.py --config prior vla
.venv/bin/python -u experiments/run_swellex96_stage1.py --config vla_tla
.venv/bin/python -u experiments/run_swellex96_stage1.py --config 4arr finalize

# 3. OOI Oregon Shelf (80 m) & Slope Base (2908 m) Ships-of-Opportunity Blind Validation & UQ
.venv/bin/python -u experiments/run_ooi_stage1.py --station slope
.venv/bin/python -u experiments/run_ooi_stage1.py --station shelf finalize
```

Detailed Stage 1 methodology, verified benchmark metrics, real-data lessons learned, and Stage 2/3 roadmap are documented in [`docs/HANDOFF_STAGE1.md`](docs/HANDOFF_STAGE1.md).