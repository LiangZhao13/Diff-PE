"""Stage 2 benchmark generator & baseline smoke verification suite."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from diff_pe.baselines import (
    UnconstrainedSSPGrid,
    run_ad_pe_baseline,
    run_gp_bo,
    run_pinn_inversion,
    run_saga_ga,
    run_turbo,
)
from diff_pe.benchmarks import generate_synthetic_slope_front_benchmark
from diff_pe.losses.hybrid_loss import bartlett_csdm_loss
from diff_pe.models.inr import GeoacousticFieldINR, PhysicsRegularizedSSP
from diff_pe.solver.medium import WaveguideGrid, build_soft_layered_medium
from diff_pe.solver.pe_solver import DiffPESolver


def main() -> None:
    cache_p = REPO_ROOT / "data" / "processed" / "synth_slope_front_s2.npz"
    print("=== [1/6] Build & Verify Zero-Inverse-Crime 2D Benchmark ===")
    d = generate_synthetic_slope_front_benchmark(cache_p, seed=2026)
    assert cache_p.exists() and cache_p.stat().st_size < 10_000_000, "Benchmark cache too large or missing"
    h_min, h_max = float(np.min(d["h_bathy_inv"])), float(np.max(d["h_bathy_inv"]))
    c_2d = d["c_true_2d"]
    tl_2d = d["tl_2d_true"]
    assert np.all(np.isfinite(c_2d)) and np.all(np.isfinite(tl_2d))
    assert h_min < 156.0 and h_max > 204.0, f"Unexpected bathy range: {h_min}..{h_max}"
    print(
        f"  Cache size: {cache_p.stat().st_size / 1024:.1f} KB | H(r): {h_min:.1f}..{h_max:.1f} m | "
        f"c_true_2d: {c_2d.shape} ({c_2d.min():.1f}..{c_2d.max():.1f} m/s) | "
        f"vla_coh={float(d['vla_cal_coh']):.4f} tla_coh={float(d['tla_cal_coh']):.4f}"
    )

    f_idx = d["train_freq_idx"][:2]  # 50, 70 Hz for fast smoke checks
    freqs = d["freqs"][f_idx]
    grid = WaveguideGrid(dz=4.0, dr=50.0, z_max=340.0, r_max=4200.0, sponge_fraction=0.22)
    z = grid.z_coords(torch.device("cpu"), torch.float32)
    r_steps = grid.r_coords(torch.device("cpu"), torch.float32)[:-1]
    h_bathy = torch.tensor(np.interp(r_steps.numpy(), d["r_inv"], d["h_bathy_inv"]), dtype=torch.float32)
    solver = DiffPESolver(freqs, z, dr=grid.dr, n_steps=grid.n_r, c0=1500.0, n_pade=3, theta_rot=0.05, checkpoint_chunk=100, dtype=torch.complex64)
    r_vla = torch.full((21,), float(d["vla_r0"]), dtype=torch.float32)
    z_vla = torch.tensor(d["vla_depths"], dtype=torch.float32)
    R_vla = torch.tensor(d["vla_csdms"][f_idx], dtype=torch.complex64)
    lam_vla = torch.tensor(d["vla_eig_max"][f_idx], dtype=torch.float32)

    print("\n=== [2/6] Smoke Test SAGA/GA Baseline ===")
    def _eval_batch(X: np.ndarray) -> np.ndarray:
        b = X.shape[0]
        losses = []
        with torch.no_grad():
            c_w = torch.tensor(np.interp(z.numpy(), d["z_eof"], d["c_bg"]), dtype=torch.float32).view(1, 1, -1).expand(b, grid.n_r, -1)
            c_f, rho_f, alp_f, sponge = build_soft_layered_medium(
                z=z, c_water=c_w, bathymetry_h=h_bathy.view(1, -1, 1).expand(b, -1, -1),
                h_sed=torch.tensor(X[:, 0], dtype=torch.float32).view(b, 1, 1),
                c_sed_top=torch.tensor(X[:, 1], dtype=torch.float32).view(b, 1, 1),
                c_sed_bot=torch.tensor(X[:, 1] + 22.0, dtype=torch.float32).view(b, 1, 1),
                rho_sed=1.78, alpha_sed=0.22,
                c_base=1880.0, rho_base=2.06, alpha_base=0.06,
            )
            u = solver.forward_envelope(50.0, c_f, rho_f, alp_f, sponge)
            p = solver.sample_pressure_at_coords(u, r_vla, z_vla)  # (B, F, M)
            for bi in range(b):
                lb, _ = bartlett_csdm_loss(p[bi], R_vla, eig_max=lam_vla)
                losses.append(float(lb.item()))
        return np.array(losses)

    sg_res = run_saga_ga(_eval_batch, bounds=[(10.0, 38.0), (1510.0, 1700.0)], x_init=np.array([15.0, 1650.0]), pop_size=6, n_gens=3, powell_maxfev=5, max_evals=22, verbose=False)
    assert np.isfinite(sg_res["best_loss"]) and sg_res["n_forward_evals"] <= 22
    assert sg_res["pe_eval_time_s"] >= 0.0 and sg_res["elapsed_s"] >= sg_res["pe_eval_time_s"]
    print(f"  SAGA smoke passed: best_x={np.round(sg_res['best_x'], 2)}, loss={sg_res['best_loss']:.4f}, evals={sg_res['n_forward_evals']}")

    print("\n=== [3/6] Smoke Test Pure PINN Baseline ===")
    ssp_p = PhysicsRegularizedSSP(d["z_eof"], d["c_bg"], d["eof_basis"], d["eof_stds"], r_max=4200.0, z_max_water=210.0, range_dependent=False, use_neural_residual=False, dtype=torch.float32)
    geo_p = GeoacousticFieldINR({"h_sed": (15.0, 10.0, 38.0, True), "c_sed_top": (1650.0, 1510.0, 1700.0, True), "dc_sed": (22.0, 0.0, 50.0, False), "rho_sed": (1.78, 1.4, 2.2, False), "alpha_sed": (0.22, 0.02, 0.6, False), "c_base": (1880.0, 1700.0, 2200.0, False), "rho_base": (2.06, 1.8, 2.4, False), "alpha_base": (0.06, 0.01, 0.2, False)}, r_max=4200.0, range_dependent=False, dtype=torch.float32)
    r_ref_np = d["r_inv"]
    h_ref_np = d["h_bathy_inv"]
    def _bathy_torch(r_q: torch.Tensor) -> torch.Tensor:
        return torch.tensor(np.interp(r_q.detach().numpy(), r_ref_np, h_ref_np), dtype=torch.float32)

    pinn_res = run_pinn_inversion(
        ssp_p, geo_p, _bathy_torch, freqs.tolist(), z_s=50.0, r_max=4200.0, z_max=340.0,
        receivers=[{"r_recv": r_vla, "z_recv": z_vla, "r_obs": R_vla, "eig_max": lam_vla}],
        n_iters=12, n_col=128, verbose=False,
    )
    assert np.isfinite(pinn_res["pde_residual_rms"]) and pinn_res["pde_residual_rms"] > 0.0
    print(f"  PINN smoke passed: pde_res_rms={pinn_res['pde_residual_rms']:.4e}, pde_res_rel={pinn_res['pde_residual_rel']:.4f}")

    print("\n=== [4/6] Smoke Test Unregularized AD-PE Baseline ===")
    ssp_ad = UnconstrainedSSPGrid(torch.tensor(d["z_eof"], dtype=torch.float32), torch.tensor(d["c_bg"], dtype=torch.float32), r_max=4200.0, z_max_water=210.0, n_rc=4, n_zc=8, dtype=torch.float32)
    geo_ad = GeoacousticFieldINR({"h_sed": (15.0, 10.0, 38.0, True), "c_sed_top": (1650.0, 1510.0, 1700.0, True), "dc_sed": (22.0, 0.0, 50.0, False), "rho_sed": (1.78, 1.4, 2.2, False), "alpha_sed": (0.22, 0.02, 0.6, False), "c_base": (1880.0, 1700.0, 2200.0, False), "rho_base": (2.06, 1.8, 2.4, False), "alpha_base": (0.06, 0.01, 0.2, False)}, r_max=4200.0, range_dependent=True, dtype=torch.float32)
    def _eval_ad():
        c_w, _ = ssp_ad(r_steps, z)
        gr = geo_ad.forward_range(r_steps)
        cf, rf, af, sp = build_soft_layered_medium(z=z, c_water=c_w, bathymetry_h=h_bathy, h_sed=gr["h_sed"], c_sed_top=gr["c_sed_top"], c_sed_bot=gr["c_sed_top"] + gr["dc_sed"], rho_sed=gr["rho_sed"], alpha_sed=gr["alpha_sed"], c_base=gr["c_base"], rho_base=gr["rho_base"], alpha_base=gr["alpha_base"], sponge_fraction=grid.sponge_fraction)
        u = solver.forward_envelope(50.0, cf, rf, af, sp)
        p = solver.sample_pressure_at_coords(u, r_vla, z_vla)
        lb, bs = bartlett_csdm_loss(p, R_vla, eig_max=lam_vla)
        return lb, float(bs.mean().item())

    ad_res = run_ad_pe_baseline(ssp_ad, geo_ad, _eval_ad, n_iters=3, lr=0.03, verbose=False)
    assert ssp_ad.delta_c.grad is not None and torch.norm(ssp_ad.delta_c.grad) > 0
    assert np.isfinite(ad_res["history"][-1]["bartlett"])
    print(f"  AD-PE smoke passed: final_bartlett={ad_res['history'][-1]['bartlett']:.4f}, |grad_delta_c|={torch.norm(ssp_ad.delta_c.grad):.4e}")

    print("\n=== [5/6] Smoke Test GP-BO + PE Baseline ===")
    gp_res = run_gp_bo(
        _eval_batch, bounds=[(10.0, 38.0), (1510.0, 1700.0)],
        x_init=np.array([15.0, 1650.0]), max_evals=12, n_init=6, seed=2026, verbose=False,
    )
    assert np.isfinite(gp_res["best_loss"]) and gp_res["n_forward_evals"] == 12
    assert gp_res["pe_eval_time_s"] >= 0.0 and gp_res["surrogate_time_s"] >= 0.0
    assert gp_res["elapsed_s"] >= gp_res["pe_eval_time_s"]
    print(
        f"  GP-BO smoke passed: best_x={np.round(gp_res['best_x'], 2)}, loss={gp_res['best_loss']:.4f}, "
        f"evals={gp_res['n_forward_evals']}, pe_t={gp_res['pe_eval_time_s']:.2f}s, gp_t={gp_res['surrogate_time_s']:.2f}s"
    )

    print("\n=== [6/6] Smoke Test TuRBO + PE Baseline ===")
    tb_res = run_turbo(
        _eval_batch, bounds=[(10.0, 38.0), (1510.0, 1700.0)],
        x_init=np.array([15.0, 1650.0]), max_evals=14, n_init=6, batch_size=4, seed=2026, verbose=False,
    )
    assert np.isfinite(tb_res["best_loss"]) and tb_res["n_forward_evals"] == 14
    assert tb_res["pe_eval_time_s"] >= 0.0 and tb_res["surrogate_time_s"] >= 0.0
    assert tb_res["elapsed_s"] >= tb_res["pe_eval_time_s"]
    print(
        f"  TuRBO smoke passed: best_x={np.round(tb_res['best_x'], 2)}, loss={tb_res['best_loss']:.4f}, "
        f"evals={tb_res['n_forward_evals']}, pe_t={tb_res['pe_eval_time_s']:.2f}s, gp_t={tb_res['surrogate_time_s']:.2f}s"
    )
    print("\nALL 6 STAGE-2 BENCHMARK & BASELINE SMOKE CHECKS PASSED!")


if __name__ == "__main__":
    main()
