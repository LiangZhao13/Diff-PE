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
- [`diff_pe/benchmarks/`](diff_pe/benchmarks/): Zero-inverse-crime 2D synthetic slope + submarine knoll + ocean front/ISW + 3-layer seabed + tilt/calibration mismatch benchmark generator (`synthetic_env.py`).
- [`diff_pe/baselines/`](diff_pe/baselines/): Literature baseline implementations covering vectorized real-coded `SAGA/GA + Powell` (`saga_ga.py`), Global ARD-GP `GP-BO + LogEI` & local `TuRBO` trust-region BO (`gp_bo.py`), weak-PDE multi-scale RFF `WavefieldPINN` (`pinn.py`), and unregularized broadband deterministic `AD-PE` (`ad_pe.py`).
- [`experiments/`](experiments/): Reproducible Stage 1 sea-trial scripts (`run_swellex96_stage1.py`, `run_ooi_stage1.py`), Stage 2 cross-paradigm benchmark suites (`run_synthetic_stage2.py`, `run_synthetic_multiseed_stage2.py`, `run_swellex96_bench_stage2.py`), and Stage 3 controlled ablation runners (`run_ablations_synth_stage3.py`, `run_ablations_real_stage3.py`).
- [`tests/`](tests/): Solver & adjoint verification suite (`test_solver.py`), Stage 2 benchmark/baseline smoke suite (`test_stage2_benchmarks.py`), and Stage 3 ablation smoke suite (`test_stage3_ablations.py`).

---

## Quickstart & Reproduction

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 1. Verify solver accuracy, Wirtinger adjoint gradients & Stage 2/3 smoke checks
.venv/bin/python tests/test_solver.py
.venv/bin/python tests/test_stage2_benchmarks.py
.venv/bin/python tests/test_stage3_ablations.py

# 2. Stage 1: SWellEx-96 Event S5 4-Array Joint Inversion & UQ (cached data/processed/swellex96_s5_multiarray.npz)
.venv/bin/python -u experiments/run_swellex96_stage1.py --config prior vla
.venv/bin/python -u experiments/run_swellex96_stage1.py --config vla_tla
.venv/bin/python -u experiments/run_swellex96_stage1.py --config 4arr finalize

# 3. Stage 1: OOI Oregon Shelf (80 m) & Slope Base (2908 m) Ships-of-Opportunity Blind Validation & UQ
.venv/bin/python -u experiments/run_ooi_stage1.py --station slope
.venv/bin/python -u experiments/run_ooi_stage1.py --station shelf finalize

# 4. Stage 2 (Suite A, 441-eval cap): Zero-Inverse-Crime 2D Synthetic Benchmark vs SAGA/GA, GP-BO+PE, TuRBO+PE, Pure PINN, AD-PE
.venv/bin/python -u experiments/run_synthetic_stage2.py --method prior saga_ga pinn
.venv/bin/python -u experiments/run_synthetic_stage2.py --method gp_bo turbo ad_pe
.venv/bin/python -u experiments/run_synthetic_stage2.py --method diff_pe finalize

# 4b. Stage 2 (Suite A Multi-Seed): 5-Seed Robustness & Paired Statistical Tests (supports `--only-methods gp_bo turbo`)
.venv/bin/python -u experiments/run_synthetic_multiseed_stage2.py --seed 2026 2027
.venv/bin/python -u experiments/run_synthetic_multiseed_stage2.py --seed 2028
.venv/bin/python -u experiments/run_synthetic_multiseed_stage2.py --seed 2029
.venv/bin/python -u experiments/run_synthetic_multiseed_stage2.py --seed 2030 finalize

# 5. Stage 2 (Suite B, 212-eval cap): Real SWellEx-96 Event S5 (VLA+TLA) Per-Array Paired & 3-Seed Benchmarks
.venv/bin/python -u experiments/run_swellex96_bench_stage2.py --method prior diff_pe
.venv/bin/python -u experiments/run_swellex96_bench_stage2.py --method saga_ga
.venv/bin/python -u experiments/run_swellex96_bench_stage2.py --method gp_bo
.venv/bin/python -u experiments/run_swellex96_bench_stage2.py --method turbo
.venv/bin/python -u experiments/run_swellex96_bench_stage2.py --method pinn
.venv/bin/python -u experiments/run_swellex96_bench_stage2.py --method ad_pe finalize

# 6. Stage 3: Controlled Ablations, 9-pt Bragg Scan, and SVGD vs Laplace UQ (Suite A & Real Sea Trials)
.venv/bin/python -u experiments/run_ablations_synth_stage3.py --variant all
.venv/bin/python -u experiments/run_ablations_real_stage3.py --suite all --variant all
```

Detailed reports & handoffs:
- Stage 1 Sea-Trial Verification & Modeling: [`docs/HANDOFF_STAGE1.md`](docs/HANDOFF_STAGE1.md)
- Stage 2 Cross-Paradigm Benchmarks & Literature Comparison (中文报告): [`docs/HANDOFF_STAGE2.md`](docs/HANDOFF_STAGE2.md)
- Stage 3 Controlled Component & UQ Ablations (中文报告): [`docs/HANDOFF_STAGE3.md`](docs/HANDOFF_STAGE3.md) · Outputs: [`results/stage3/`](results/stage3/)