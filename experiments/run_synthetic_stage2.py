"""Stage 2 Suite A: Zero-inverse-crime 2D synthetic benchmark (Slope+Knoll + Front/ISW + 3-Layer Seabed).

Head-to-head comparison against:
  1. Uninverted Prior Baseline
  2. SAGA / Genetic Algorithm + Powell (Gerstoft, 1994)
  3. Pure Weak-PDE PINN Surrogate Inversion (Raissi et al., 2019 paradigm)
  4. Unregularized Deterministic AD-PE (Lytaev, 2024 paradigm)
  5. Diff-PE (Ours): Physics-regularized INR + Hamilton prior + Mismatch decoupling + Continuation + SVGD/Laplace UQ
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
from diff_pe.inference.bayesian_uq import SVGDSampler, compute_diagonal_laplace_std, summarize_posterior
from diff_pe.inference.optimizer import ContinuationStage, MultiFreqContinuationOptimizer
from diff_pe.losses.hybrid_loss import bartlett_csdm_loss, envelope_correlation_loss, wasserstein_1d_loss
from diff_pe.models.inr import GeoacousticFieldINR, PhysicsRegularizedSSP
from diff_pe.models.mismatch import SparseLowRankResidual, StructuredArrayMismatch
from diff_pe.models.priors import PhysicsPriors, hamilton_density_from_vp
from diff_pe.solver.medium import WaveguideGrid, build_soft_layered_medium
from diff_pe.solver.pe_solver import DiffPESolver

RDTYPE = torch.float32
CDTYPE = torch.complex64


def _geo_spec_from_data(data: Dict[str, np.ndarray], range_dep: bool = True) -> Dict[str, Tuple[float, float, float, bool]]:
    inits = {str(k): float(v) for k, v in zip(data["init_names"], data["init_vals"])}
    return {
        "h_sed": (inits["h_sed"], 10.0, 38.0, True),
        "c_sed_top": (inits["c_sed_top"], 1500.0, 1710.0, True),
        "dc_sed": (inits["dc_sed"], 0.0, 60.0, True),
        "rho_sed": (inits["rho_sed"], 1.35, 2.25, True),
        "alpha_sed": (inits["alpha_sed"], 0.02, 0.70, True),
        "c_mud_top": (inits["c_mud_top"], 1720.0, 2180.0, True),
        "h_mud": (800.0, 400.0, 1200.0, False),
        "dc_mud": (1364.0, 500.0, 2000.0, False),
        "rho_mud": (2.06, 1.8, 2.4, False),
        "alpha_mud": (0.06, 0.01, 0.2, False),
        "c_base": (5200.0, 4500.0, 5600.0, False),
        "rho_base": (2.66, 2.4, 2.9, False),
        "alpha_base": (0.02, 0.005, 0.1, False),
    }


def _evaluate_method_metrics(
    name: str,
    data: Dict[str, np.ndarray],
    grid: WaveguideGrid,
    ssp_model: torch.nn.Module,
    geo_model: GeoacousticFieldINR,
    vla_tilt_deg_val: float,
    tla_tilt_deg_val: float,
    vla_tilt_vec_en: Optional[torch.Tensor] = None,
    tla_tilt_u: Optional[torch.Tensor] = None,
    res_vla: Optional[SparseLowRankResidual] = None,
    res_tla: Optional[SparseLowRankResidual] = None,
    elapsed_s: float = 0.0,
    n_forward_evals: int = 0,
    pde_residual_rms: float = 0.0,
    pde_residual_rel: float = 0.0,
    extra_fields: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """Evaluate ANY method identically on 2D SSP, geoacoustics, tilt, 2D TL, Train, LFO, and LRO Bartlett."""
    device = torch.device("cpu")
    z = grid.z_coords(device, RDTYPE)
    r_steps = grid.r_coords(device, RDTYPE)[:-1]
    r_np = r_steps.numpy()
    z_np = z.numpy()
    h_bathy = torch.tensor(data["h_bathy_inv"], dtype=RDTYPE)

    freqs = data["freqs"]
    f_tr = data["train_freq_idx"]
    f_te = data["test_freq_idx"]
    u_sa = torch.tensor([[1.0, 0.0]], dtype=RDTYPE)

    with torch.no_grad():
        c_w_2d, _ = ssp_model(r_steps, z)
        c_w_np = c_w_2d.numpy()
        g_r = geo_model.forward_range(r_steps)
        g_glob = geo_model.forward_global()

        c_true_2d = data["c_true_2d"]
        c_bg_inv = np.interp(z_np, data["z_eof"], data["c_bg"])[None, :]
        h_inv_np = data["h_bathy_inv"][:, None]
        water_mask = z_np[None, :] <= (h_inv_np - 2.0)
        front_mask = (
            water_mask
            & (r_np[:, None] >= 1200.0) & (r_np[:, None] <= 2500.0)
            & (z_np[None, :] >= 15.0) & (z_np[None, :] <= 70.0)
        )

        ssp_2d_rmse = float(np.sqrt(np.mean((c_w_np[water_mask] - c_true_2d[water_mask]) ** 2)))
        ssp_front_rmse = float(np.sqrt(np.mean((c_w_np[front_mask] - c_true_2d[front_mask]) ** 2)))
        c_prof_inv = np.mean(c_w_np, axis=0)
        c_prof_true = np.mean(c_true_2d, axis=0)
        m_mean = z_np <= 145.0
        ssp_mean_prof_rmse = float(np.sqrt(np.mean((c_prof_inv[m_mean] - c_prof_true[m_mean]) ** 2)))

        # Range-dependent and mean geoacoustic metrics
        truth_map = {str(k): float(v) for k, v in zip(data["truth_names"], data["truth_vals"])}
        h_sed_r_rmse = float(np.sqrt(np.mean((g_r["h_sed"].numpy() - data["h_sed_r_true"]) ** 2)))
        c1_r_rmse = float(np.sqrt(np.mean((g_r["c_sed_top"].numpy() - data["c_sed_top_r_true"]) ** 2)))
        geo_val = {k: float(v.item()) for k, v in g_glob.items()}
        rho_ham = float(hamilton_density_from_vp(g_glob["c_sed_top"]).item())
        ham_res = abs(geo_val["rho_sed"] - rho_ham)

        # Evaluate exact hard-physics PE forward over Train freqs & Blind Test freqs
        cf, rf, af, sponge = build_soft_layered_medium(
            z=z, c_water=c_w_2d, bathymetry_h=h_bathy,
            h_sed=g_r["h_sed"], c_sed_top=g_r["c_sed_top"], c_sed_bot=g_r["c_sed_top"] + g_r["dc_sed"],
            rho_sed=g_r["rho_sed"], alpha_sed=g_r["alpha_sed"],
            h_mud=g_r["h_mud"], c_mud_top=g_r["c_mud_top"], c_mud_bot=g_r["c_mud_top"] + g_r["dc_mud"],
            rho_mud=g_r["rho_mud"], alpha_mud=g_r["alpha_mud"],
            c_base=g_r["c_base"], rho_base=g_r["rho_base"], alpha_base=g_r["alpha_base"],
            sponge_fraction=grid.sponge_fraction,
        )
        solver_tr = DiffPESolver(freqs[f_tr], z, dr=grid.dr, n_steps=grid.n_r, c0=1500.0, n_pade=4, theta_rot=0.05, checkpoint_chunk=200, dtype=CDTYPE)
        solver_te = DiffPESolver(freqs[f_te], z, dr=grid.dr, n_steps=grid.n_r, c0=1500.0, n_pade=4, theta_rot=0.05, checkpoint_chunk=200, dtype=CDTYPE)

        u_tr = solver_tr.forward_envelope(float(data["z_s_true"]), cf, rf, af, sponge)  # (F_tr, N_r, N_z)
        u_te = solver_te.forward_envelope(float(data["z_s_true"]), cf, rf, af, sponge)  # (F_te, N_r, N_z)

        # Array coordinates using method's recovered tilt
        z_vla_nom = torch.tensor(data["vla_depths"], dtype=RDTYPE)
        r_vla0 = torch.tensor([float(data["vla_r0"])], dtype=RDTYPE)
        s_tla = torch.tensor(data["tla_s_along"], dtype=RDTYPE)
        r_tla0 = torch.tensor([float(data["tla_r0"])], dtype=RDTYPE)
        z_tla_anch = float(data["tla_z_anch"])

        rad_vla = math.radians(vla_tilt_deg_val)
        dz_v = z_vla_nom - float(z_vla_nom[0].item())
        r_vla = (r_vla0 + math.sin(rad_vla) * dz_v).squeeze(0)
        z_vla = (float(z_vla_nom[0].item()) + math.cos(rad_vla) * dz_v).squeeze(0)

        rad_tla = math.radians(tla_tilt_deg_val)
        r_tla = (r_tla0 + math.sin(rad_tla) * s_tla).squeeze(0)
        z_tla = (z_tla_anch - math.cos(rad_tla) * s_tla).squeeze(0)

        r_blind = torch.full((len(data["blind_depths"]),), float(data["blind_r0"]), dtype=RDTYPE)
        z_blind = torch.tensor(data["blind_depths"], dtype=RDTYPE)

        p_vla_tr = solver_tr.sample_pressure_at_coords(u_tr, r_vla, z_vla)
        p_tla_tr = solver_tr.sample_pressure_at_coords(u_tr, r_tla, z_tla)
        p_vla_te = solver_te.sample_pressure_at_coords(u_te, r_vla, z_vla)
        p_tla_te = solver_te.sample_pressure_at_coords(u_te, r_tla, z_tla)
        p_blind_lro = solver_tr.sample_pressure_at_coords(u_tr, r_blind, z_blind)

        R_vla_tr = torch.tensor(data["vla_csdms"][f_tr], dtype=CDTYPE)
        R_tla_tr = torch.tensor(data["tla_csdms"][f_tr], dtype=CDTYPE)
        lam_vla_tr = torch.tensor(data["vla_eig_max"][f_tr], dtype=RDTYPE)
        lam_tla_tr = torch.tensor(data["tla_eig_max"][f_tr], dtype=RDTYPE)

        _, sv_tr = bartlett_csdm_loss(p_vla_tr, R_vla_tr, eig_max=lam_vla_tr)
        _, st_tr = bartlett_csdm_loss(p_tla_tr, R_tla_tr, eig_max=lam_tla_tr)
        b_train = float(0.5 * (sv_tr.mean() + st_tr.mean()).item())

        # Optional Phase-2 residual metrics
        b_with_res = b_train
        res_rel = 0.0
        if res_vla is not None and res_tla is not None and res_vla.enabled and res_tla.enabled:
            rv = res_vla()[f_tr, :] * (torch.norm(p_vla_tr, dim=-1, keepdim=True) / math.sqrt(p_vla_tr.shape[-1]))
            rt = res_tla()[f_tr, :] * (torch.norm(p_tla_tr, dim=-1, keepdim=True) / math.sqrt(p_tla_tr.shape[-1]))
            pv_r, pt_r = p_vla_tr + rv, p_tla_tr + rt
            _, sv_r = bartlett_csdm_loss(pv_r, R_vla_tr, eig_max=lam_vla_tr)
            _, st_r = bartlett_csdm_loss(pt_r, R_tla_tr, eig_max=lam_tla_tr)
            b_with_res = float(0.5 * (sv_r.mean() + st_r.mean()).item())
            res_rel = float(0.5 * (
                torch.norm(rv) / torch.clamp(torch.norm(p_vla_tr), min=1e-12)
                + torch.norm(rt) / torch.clamp(torch.norm(p_tla_tr), min=1e-12)
            ).item())

        R_vla_te = torch.tensor(data["vla_csdms"][f_te], dtype=CDTYPE)
        R_tla_te = torch.tensor(data["tla_csdms"][f_te], dtype=CDTYPE)
        lam_vla_te = torch.tensor(data["vla_eig_max"][f_te], dtype=RDTYPE)
        lam_tla_te = torch.tensor(data["tla_eig_max"][f_te], dtype=RDTYPE)
        _, sv_te = bartlett_csdm_loss(p_vla_te, R_vla_te, eig_max=lam_vla_te)
        _, st_te = bartlett_csdm_loss(p_tla_te, R_tla_te, eig_max=lam_tla_te)
        b_lfo = float(0.5 * (sv_te.mean() + st_te.mean()).item())

        R_bl = torch.tensor(data["blind_csdms"][f_tr], dtype=CDTYPE)
        lam_bl = torch.tensor(data["blind_eig_max"][f_tr], dtype=RDTYPE)
        _, s_bl = bartlett_csdm_loss(p_blind_lro, R_bl, eig_max=lam_bl)
        b_lro = float(s_bl.mean().item())

        # Full 2D TL error (evaluated against zero-inverse-crime reference over water, r >= 150m)
        r_fwd = grid.r_coords(device, RDTYPE)[1:]
        k0_tr = solver_tr.k0_t.view(len(f_tr), 1, 1)
        carrier = torch.complex(torch.cos(k0_tr * r_fwd.view(1, -1, 1)), torch.sin(k0_tr * r_fwd.view(1, -1, 1))).to(CDTYPE)
        spread = (1.0 / torch.sqrt(r_fwd.view(1, -1, 1))).to(CDTYPE)
        p_2d_mod = u_tr * carrier * spread
        tl_2d_mod = (-20.0 * torch.log10(torch.abs(p_2d_mod) + 1e-12)).numpy()
        tl_mask = (r_fwd.numpy()[:, None] >= 150.0) & (z_np[None, :] <= (h_inv_np - 4.0))
        tl_2d_rmse = float(np.sqrt(np.mean((tl_2d_mod[:, tl_mask] - data["tl_2d_true"][:, tl_mask]) ** 2)))

    out: Dict[str, object] = {
        "method": name,
        "elapsed_s": float(elapsed_s),
        "n_forward_evals": int(n_forward_evals),
        "pde_residual_rms": float(pde_residual_rms),
        "pde_residual_rel": float(pde_residual_rel),
        "ssp_2d_rmse_ms": ssp_2d_rmse,
        "ssp_front_rmse_ms": ssp_front_rmse,
        "ssp_mean_profile_rmse_ms": ssp_mean_prof_rmse,
        "ssp_anom_2d": (c_w_np - c_bg_inv).astype(np.float32).tolist(),
        "tl_2d_rmse_db": tl_2d_rmse,
        "bartlett_train": b_train,
        "bartlett_with_residual": b_with_res,
        "residual_rel_norm": res_rel,
        "bartlett_lfo": b_lfo,
        "bartlett_lro": b_lro,
        "geo_map": geo_val,
        "h_sed_err_m": float(abs(geo_val["h_sed"] - truth_map["h_sed"])),
        "c_sed_top_err_ms": float(abs(geo_val["c_sed_top"] - truth_map["c_sed_top"])),
        "rho_sed_err": float(abs(geo_val["rho_sed"] - truth_map["rho_sed"])),
        "alpha_sed_err": float(abs(geo_val["alpha_sed"] - truth_map["alpha_sed"])),
        "c_mud_top_err_ms": float(abs(geo_val["c_mud_top"] - truth_map["c_mud_top"])),
        "h_sed_r_rmse_m": h_sed_r_rmse,
        "c_sed_top_r_rmse_ms": c1_r_rmse,
        "hamilton_residual": float(ham_res),
        "vla_tilt_deg": float(vla_tilt_deg_val),
        "vla_tilt_err_deg": float(abs(vla_tilt_deg_val - truth_map["vla_tilt_deg"])),
        "tla_tilt_deg": float(tla_tilt_deg_val),
        "tla_tilt_err_deg": float(abs(tla_tilt_deg_val - truth_map["tla_tilt_deg"])),
    }
    if extra_fields:
        out.update(extra_fields)
    return out


def run_prior_method(data: Dict[str, np.ndarray], grid: WaveguideGrid) -> Dict[str, object]:
    ssp = PhysicsRegularizedSSP(data["z_eof"], data["c_bg"], data["eof_basis"], data["eof_stds"], r_max=4200.0, z_max_water=210.0, range_dependent=False, use_neural_residual=False, dtype=RDTYPE)
    geo = GeoacousticFieldINR(_geo_spec_from_data(data), r_max=4200.0, range_dependent=False, dtype=RDTYPE)
    inits = {str(k): float(v) for k, v in zip(data["init_names"], data["init_vals"])}
    return _evaluate_method_metrics(
        "prior", data, grid, ssp, geo,
        vla_tilt_deg_val=inits["vla_tilt_deg"], tla_tilt_deg_val=inits["tla_tilt_deg"],
        elapsed_s=0.0, n_forward_evals=1,
    )


def _build_synth_blackbox_problem(data: Dict[str, np.ndarray], grid: WaveguideGrid):
    """Shared 12D parameterization, bounds, PE solver, training loss, and evaluator for SAGA, GP-BO, and TuRBO."""
    f_tr = data["train_freq_idx"]
    freqs_tr = data["freqs"][f_tr]
    z = grid.z_coords(torch.device("cpu"), RDTYPE)
    h_bathy = torch.tensor(data["h_bathy_inv"], dtype=RDTYPE)
    solver = DiffPESolver(freqs_tr, z, dr=grid.dr, n_steps=grid.n_r, c0=1500.0, n_pade=4, theta_rot=0.05, checkpoint_chunk=200, dtype=CDTYPE)

    c_bg_z = torch.tensor(np.interp(z.numpy(), data["z_eof"], data["c_bg"]), dtype=RDTYPE)
    eofs_z = torch.tensor(np.stack([np.interp(z.numpy(), data["z_eof"], data["eof_basis"][k]) for k in range(4)], axis=0), dtype=RDTYPE)
    eof_stds_t = torch.tensor(data["eof_stds"], dtype=RDTYPE)

    z_vla_nom = torch.tensor(data["vla_depths"], dtype=RDTYPE)
    r_vla0 = float(data["vla_r0"])
    s_tla = torch.tensor(data["tla_s_along"], dtype=RDTYPE)
    r_tla0 = float(data["tla_r0"])
    z_tla_anch = float(data["tla_z_anch"])
    R_vla = torch.tensor(data["vla_csdms"][f_tr], dtype=CDTYPE)
    R_tla = torch.tensor(data["tla_csdms"][f_tr], dtype=CDTYPE)
    lam_vla = torch.tensor(data["vla_eig_max"][f_tr], dtype=RDTYPE)
    lam_tla = torch.tensor(data["tla_eig_max"][f_tr], dtype=RDTYPE)
    i_vla_obs = torch.clamp(torch.diagonal(R_vla, dim1=-2, dim2=-1).real, min=1e-20)
    i_tla_obs = torch.clamp(torch.diagonal(R_tla, dim1=-2, dim2=-1).real, min=1e-20)

    inits = {str(k): float(v) for k, v in zip(data["init_names"], data["init_vals"])}
    # 12D: [eof_z(4), h_sed, c_sed_top, dc_sed, rho_sed, alpha_sed, c_mud_top, vla_tilt, tla_tilt]
    bounds = [
        (-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5),
        (10.0, 38.0), (1500.0, 1710.0), (0.0, 60.0), (1.35, 2.25), (0.02, 0.70), (1720.0, 2180.0),
        (-6.0, 6.0), (25.0, 70.0),
    ]
    x_init = np.array([
        0.0, 0.0, 0.0, 0.0,
        inits["h_sed"], inits["c_sed_top"], inits["dc_sed"], inits["rho_sed"], inits["alpha_sed"], inits["c_mud_top"],
        inits["vla_tilt_deg"], inits["tla_tilt_deg"],
    ], dtype=np.float64)

    def _eval_batch(X: np.ndarray) -> np.ndarray:
        b = X.shape[0]
        losses = []
        with torch.no_grad():
            eof_mat = torch.tensor(X[:, :4], dtype=RDTYPE)  # (B, 4)
            alpha = eof_mat * eof_stds_t.unsqueeze(0)
            c_w_prof = c_bg_z.unsqueeze(0) + alpha @ eofs_z  # (B, N_z)
            c_w_b = c_w_prof.unsqueeze(1).expand(b, grid.n_r, -1)

            c_f, rho_f, alp_f, sponge = build_soft_layered_medium(
                z=z, c_water=c_w_b, bathymetry_h=h_bathy.view(1, -1, 1).expand(b, -1, -1),
                h_sed=torch.tensor(X[:, 4], dtype=RDTYPE).view(b, 1, 1),
                c_sed_top=torch.tensor(X[:, 5], dtype=RDTYPE).view(b, 1, 1),
                c_sed_bot=torch.tensor(X[:, 5] + X[:, 6], dtype=RDTYPE).view(b, 1, 1),
                rho_sed=torch.tensor(X[:, 7], dtype=RDTYPE).view(b, 1, 1),
                alpha_sed=torch.tensor(X[:, 8], dtype=RDTYPE).view(b, 1, 1),
                h_mud=800.0,
                c_mud_top=torch.tensor(X[:, 9], dtype=RDTYPE).view(b, 1, 1),
                c_mud_bot=torch.tensor(X[:, 9] + 1364.0, dtype=RDTYPE).view(b, 1, 1),
                rho_mud=2.06, alpha_mud=0.06, c_base=5200.0, rho_base=2.66, alpha_base=0.02,
                sponge_fraction=grid.sponge_fraction,
            )
            u_b = solver.forward_envelope(float(data["z_s_true"]), c_f, rho_f, alp_f, sponge)  # (B, F_tr, N_r, N_z)
            for bi in range(b):
                rv_rad = math.radians(float(X[bi, 10]))
                rt_rad = math.radians(float(X[bi, 11]))
                dz_v = z_vla_nom - float(z_vla_nom[0].item())
                r_v = r_vla0 + math.sin(rv_rad) * dz_v
                z_v = float(z_vla_nom[0].item()) + math.cos(rv_rad) * dz_v
                r_t = r_tla0 + math.sin(rt_rad) * s_tla
                z_t = z_tla_anch - math.cos(rt_rad) * s_tla
                pv = solver.sample_pressure_at_coords(u_b[bi], r_v, z_v)
                pt = solver.sample_pressure_at_coords(u_b[bi], r_t, z_t)
                lb_v, _ = bartlett_csdm_loss(pv, R_vla, eig_max=lam_vla)
                lb_t, _ = bartlett_csdm_loss(pt, R_tla, eig_max=lam_tla)
                lw_v = wasserstein_1d_loss(pv.real ** 2 + pv.imag ** 2, i_vla_obs, dim=-1)
                lw_t = wasserstein_1d_loss(pt.real ** 2 + pt.imag ** 2, i_tla_obs, dim=-1)
                reg = 0.01 * float(np.sum(X[bi, :4] ** 2))
                losses.append(float(0.5 * (lb_v + lb_t) + 0.8 * 0.5 * (lw_v + lw_t) + reg))
        return np.array(losses, dtype=np.float64)

    def _decode_and_eval(method_name: str, res_opt: Dict[str, object]) -> Dict[str, object]:
        bx = res_opt["best_x"]
        ssp = PhysicsRegularizedSSP(data["z_eof"], data["c_bg"], data["eof_basis"], data["eof_stds"], r_max=4200.0, z_max_water=210.0, range_dependent=False, use_neural_residual=False, dtype=RDTYPE)
        geo = GeoacousticFieldINR(_geo_spec_from_data(data), r_max=4200.0, range_dependent=False, dtype=RDTYPE)
        with torch.no_grad():
            ssp.eof_z.copy_(torch.tensor(bx[:4], dtype=RDTYPE))
            names = ["h_sed", "c_sed_top", "dc_sed", "rho_sed", "alpha_sed", "c_mud_top"]
            for i_g, nm in enumerate(names):
                idx = geo.learnable_names.index(nm)
                lo_v, hi_v = float(geo.lo_t[idx]), float(geo.hi_t[idx])
                mid, half = 0.5 * (lo_v + hi_v), 0.5 * (hi_v - lo_v)
                geo.u_global[idx] = float(math.atanh(max(-0.995, min(0.995, (float(bx[4 + i_g]) - mid) / half))))

        extra: Dict[str, object] = {
            "pe_eval_time_s": float(res_opt.get("pe_eval_time_s", res_opt["elapsed_s"])),
            "surrogate_time_s": float(res_opt.get("surrogate_time_s", 0.0)),
            "best_train_loss": float(res_opt["best_loss"]),
        }
        for k_opt in ("n_init", "batch_size", "n_restarts"):
            if k_opt in res_opt:
                extra[k_opt] = int(res_opt[k_opt])

        return _evaluate_method_metrics(
            method_name, data, grid, ssp, geo,
            vla_tilt_deg_val=float(bx[10]), tla_tilt_deg_val=float(bx[11]),
            elapsed_s=float(res_opt["elapsed_s"]), n_forward_evals=int(res_opt["n_forward_evals"]),
            extra_fields=extra,
        )

    return bounds, x_init, _eval_batch, _decode_and_eval


def run_saga_method(data: Dict[str, np.ndarray], grid: WaveguideGrid, seed: int = 2026, max_evals: int = 441) -> Dict[str, object]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    bounds, x_init, _eval_batch, _decode_and_eval = _build_synth_blackbox_problem(data, grid)
    print("\n================ [Suite A] SAGA/GA + Powell Baseline ================", flush=True)
    res_sg = run_saga_ga(_eval_batch, bounds=bounds, x_init=x_init, pop_size=24, n_gens=14, powell_maxfev=80, max_evals=max_evals, seed=seed, verbose=True)
    return _decode_and_eval("saga_ga", res_sg)


def run_gp_bo_method(
    data: Dict[str, np.ndarray],
    grid: WaveguideGrid,
    seed: int = 2026,
    max_evals: int = 441,
    n_init: int = 25,
) -> Dict[str, object]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    bounds, x_init, _eval_batch, _decode_and_eval = _build_synth_blackbox_problem(data, grid)
    print("\n================ [Suite A] GP-BO + PE Baseline (JASA 2024) ================", flush=True)
    res_bo = run_gp_bo(_eval_batch, bounds=bounds, x_init=x_init, max_evals=max_evals, n_init=n_init, seed=seed, verbose=True)
    return _decode_and_eval("gp_bo", res_bo)


def run_turbo_method(
    data: Dict[str, np.ndarray],
    grid: WaveguideGrid,
    seed: int = 2026,
    max_evals: int = 441,
    n_init: int = 25,
    batch_size: int = 4,
) -> Dict[str, object]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    bounds, x_init, _eval_batch, _decode_and_eval = _build_synth_blackbox_problem(data, grid)
    print("\n================ [Suite A] TuRBO + PE Baseline (ICASSP 2026) ================", flush=True)
    res_tb = run_turbo(_eval_batch, bounds=bounds, x_init=x_init, max_evals=max_evals, n_init=n_init, batch_size=batch_size, seed=seed, verbose=True)
    return _decode_and_eval("turbo", res_tb)


def run_pinn_method(data: Dict[str, np.ndarray], grid: WaveguideGrid, seed: int = 2026) -> Dict[str, object]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    f_tr = data["train_freq_idx"]
    freqs_tr = data["freqs"][f_tr]
    inits = {str(k): float(v) for k, v in zip(data["init_names"], data["init_vals"])}

    ssp = PhysicsRegularizedSSP(data["z_eof"], data["c_bg"], data["eof_basis"], data["eof_stds"], r_max=4200.0, z_max_water=210.0, range_dependent=False, use_neural_residual=False, dtype=RDTYPE)
    geo = GeoacousticFieldINR(_geo_spec_from_data(data), r_max=4200.0, range_dependent=False, dtype=RDTYPE)

    r_b_ref = torch.tensor(data["r_inv"], dtype=RDTYPE)
    h_b_ref = torch.tensor(data["h_bathy_inv"], dtype=RDTYPE)

    def _bathy_fn(rq: torch.Tensor) -> torch.Tensor:
        return 205.0 - 60.0 * (rq / 4200.0) - 24.0 * torch.exp(-((rq - 1900.0) / 480.0) ** 2)

    # Pure PINN uses nominal perturbed receiver coords (no structured mismatch decoupling)
    z_vla_nom = torch.tensor(data["vla_depths"], dtype=RDTYPE)
    r_vla = torch.full_like(z_vla_nom, float(data["vla_r0"]))
    s_tla = torch.tensor(data["tla_s_along"], dtype=RDTYPE)
    rad_t0 = math.radians(inits["tla_tilt_deg"])
    r_tla = float(data["tla_r0"]) + math.sin(rad_t0) * s_tla
    z_tla = float(data["tla_z_anch"]) - math.cos(rad_t0) * s_tla

    receivers = [
        {"r_recv": r_vla, "z_recv": z_vla_nom, "r_obs": torch.tensor(data["vla_csdms"][f_tr], dtype=CDTYPE), "eig_max": torch.tensor(data["vla_eig_max"][f_tr], dtype=RDTYPE)},
        {"r_recv": r_tla, "z_recv": z_tla, "r_obs": torch.tensor(data["tla_csdms"][f_tr], dtype=CDTYPE), "eig_max": torch.tensor(data["tla_eig_max"][f_tr], dtype=RDTYPE)},
    ]

    print("\n================ [Suite A] Pure PINN Baseline ================", flush=True)
    res_pinn = run_pinn_inversion(
        ssp_model=ssp, geo_model=geo, bathy_fn=_bathy_fn,
        freqs_hz=freqs_tr.tolist(), z_s=float(data["z_s_true"]),
        r_max=4200.0, z_max=340.0, receivers=receivers,
        n_iters=700, n_col=1024, lr=2.5e-3, sponge_fraction=grid.sponge_fraction,
        priors=PhysicsPriors(w_eof=0.25, w_hamilton=0.20, w_geo_prior=0.02),
        seed=seed, verbose=True,
    )

    # Also measure internal PINN surrogate 2D TL error & Bartlett vs Diff-PE forward
    pinn = res_pinn["pinn"]
    r_fwd = grid.r_coords(torch.device("cpu"), RDTYPE)[1:]
    z = grid.z_coords(torch.device("cpu"), RDTYPE)
    h_inv_np = data["h_bathy_inv"][:, None]
    z_np = z.numpy()
    tl_mask = (r_fwd.numpy()[:, None] >= 150.0) & (z_np[None, :] <= (h_inv_np - 4.0))
    rr, zz = torch.meshgrid(r_fwd, z, indexing="ij")
    with torch.no_grad():
        tl_pinn_list = []
        b_pinn_tr = []
        for fi, fv in enumerate(freqs_tr):
            r_flat, z_flat = rr.reshape(-1), zz.reshape(-1)
            f_flat = torch.full_like(r_flat, float(fv))
            p_p = pinn.sample_pressure(r_flat, z_flat, f_flat).reshape(grid.n_r, grid.n_z)
            tl_p = (-20.0 * torch.log10(torch.abs(p_p) + 1e-12)).numpy()
            tl_pinn_list.append(tl_p)
            pv_p = pinn.sample_pressure(r_vla, z_vla_nom, torch.full_like(r_vla, float(fv)))
            pt_p = pinn.sample_pressure(r_tla, z_tla, torch.full_like(r_tla, float(fv)))
            _, svp = bartlett_csdm_loss(pv_p, torch.tensor(data["vla_csdms"][f_tr[fi]], dtype=CDTYPE), eig_max=torch.tensor(data["vla_eig_max"][f_tr[fi]], dtype=RDTYPE))
            _, stp = bartlett_csdm_loss(pt_p, torch.tensor(data["tla_csdms"][f_tr[fi]], dtype=CDTYPE), eig_max=torch.tensor(data["tla_eig_max"][f_tr[fi]], dtype=RDTYPE))
            b_pinn_tr.append(0.5 * (float(svp.item()) + float(stp.item())))
        tl_pinn_arr = np.stack(tl_pinn_list, axis=0)
        pinn_tl_rmse = float(np.sqrt(np.mean((tl_pinn_arr[:, tl_mask] - data["tl_2d_true"][:, tl_mask]) ** 2)))

    return _evaluate_method_metrics(
        "pinn", data, grid, ssp, geo,
        vla_tilt_deg_val=inits["vla_tilt_deg"], tla_tilt_deg_val=inits["tla_tilt_deg"],
        elapsed_s=float(res_pinn["elapsed_s"]), n_forward_evals=int(res_pinn["n_forward_evals"]),
        pde_residual_rms=float(res_pinn["pde_residual_rms"]), pde_residual_rel=float(res_pinn["pde_residual_rel"]),
        extra_fields={"pinn_tl_2d_rmse_db": pinn_tl_rmse, "pinn_bartlett_train": float(np.mean(b_pinn_tr))},
    )


def run_ad_pe_method(data: Dict[str, np.ndarray], grid: WaveguideGrid, seed: int = 2026) -> Dict[str, object]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    f_tr = data["train_freq_idx"]
    freqs_tr = data["freqs"][f_tr]
    z = grid.z_coords(torch.device("cpu"), RDTYPE)
    r_steps = grid.r_coords(torch.device("cpu"), RDTYPE)[:-1]
    h_bathy = torch.tensor(data["h_bathy_inv"], dtype=RDTYPE)
    solver = DiffPESolver(freqs_tr, z, dr=grid.dr, n_steps=grid.n_r, c0=1500.0, n_pade=4, theta_rot=0.05, checkpoint_chunk=200, dtype=CDTYPE)
    inits = {str(k): float(v) for k, v in zip(data["init_names"], data["init_vals"])}

    ssp = UnconstrainedSSPGrid(torch.tensor(data["z_eof"], dtype=RDTYPE), torch.tensor(data["c_bg"], dtype=RDTYPE), r_max=4200.0, z_max_water=210.0, n_rc=5, n_zc=12, dtype=RDTYPE)
    geo = GeoacousticFieldINR(_geo_spec_from_data(data), r_max=4200.0, range_dependent=True, n_range_modes=2, dtype=RDTYPE)

    z_vla_nom = torch.tensor(data["vla_depths"], dtype=RDTYPE)
    r_vla = torch.full_like(z_vla_nom, float(data["vla_r0"]))
    s_tla = torch.tensor(data["tla_s_along"], dtype=RDTYPE)
    rad_t0 = math.radians(inits["tla_tilt_deg"])
    r_tla = float(data["tla_r0"]) + math.sin(rad_t0) * s_tla
    z_tla = float(data["tla_z_anch"]) - math.cos(rad_t0) * s_tla
    R_vla = torch.tensor(data["vla_csdms"][f_tr], dtype=CDTYPE)
    R_tla = torch.tensor(data["tla_csdms"][f_tr], dtype=CDTYPE)
    lam_vla = torch.tensor(data["vla_eig_max"][f_tr], dtype=RDTYPE)
    lam_tla = torch.tensor(data["tla_eig_max"][f_tr], dtype=RDTYPE)

    def _eval_ad():
        c_w, _ = ssp(r_steps, z)
        gr = geo.forward_range(r_steps)
        cf, rf, af, sponge = build_soft_layered_medium(
            z=z, c_water=c_w, bathymetry_h=h_bathy,
            h_sed=gr["h_sed"], c_sed_top=gr["c_sed_top"], c_sed_bot=gr["c_sed_top"] + gr["dc_sed"],
            rho_sed=gr["rho_sed"], alpha_sed=gr["alpha_sed"],
            h_mud=gr["h_mud"], c_mud_top=gr["c_mud_top"], c_mud_bot=gr["c_mud_top"] + gr["dc_mud"],
            rho_mud=gr["rho_mud"], alpha_mud=gr["alpha_mud"],
            c_base=gr["c_base"], rho_base=gr["rho_base"], alpha_base=gr["alpha_base"],
            sponge_fraction=grid.sponge_fraction,
        )
        u = solver.forward_envelope(float(data["z_s_true"]), cf, rf, af, sponge)
        pv = solver.sample_pressure_at_coords(u, r_vla, z_vla_nom)
        pt = solver.sample_pressure_at_coords(u, r_tla, z_tla)
        lb_v, sv = bartlett_csdm_loss(pv, R_vla, eig_max=lam_vla)
        lb_t, st = bartlett_csdm_loss(pt, R_tla, eig_max=lam_tla)
        return 0.5 * (lb_v + lb_t), float(0.5 * (sv.mean() + st.mean()).item())

    print("\n================ [Suite A] Unregularized AD-PE Baseline ================", flush=True)
    res_ad = run_ad_pe_baseline(ssp, geo, _eval_ad, n_iters=45, lr=0.03, verbose=True)
    return _evaluate_method_metrics(
        "ad_pe", data, grid, ssp, geo,
        vla_tilt_deg_val=inits["vla_tilt_deg"], tla_tilt_deg_val=inits["tla_tilt_deg"],
        elapsed_s=float(res_ad["elapsed_s"]), n_forward_evals=int(res_ad["n_forward_evals"]),
    )


def run_diff_pe_method(
    data: Dict[str, np.ndarray],
    grid: WaveguideGrid,
    seed: int = 2026,
    run_uq: bool = True,
    ablation: Optional[Dict[str, object]] = None,
    save_map_path: Optional[Path] = None,
) -> Dict[str, object]:
    t_start = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    ab = dict(ablation) if ablation is not None else {}
    use_siren = bool(ab.get("use_siren", True))
    range_dep = bool(ab.get("range_dependent", True))
    w_hamilton = float(ab.get("w_hamilton", 0.50))
    learn_mismatch = bool(ab.get("learn_mismatch", True))
    enable_residual_s4 = bool(ab.get("enable_residual_s4", True))
    use_w1_env = bool(ab.get("use_w1_env", True))
    single_stage = bool(ab.get("single_stage", False))
    h1_scan_cands = [float(x) for x in ab.get("h1_scan_cands", [12.0, 17.0, 22.0, 27.0, 32.0])]

    all_freqs = data["freqs"]
    f_tr = data["train_freq_idx"]
    z = grid.z_coords(torch.device("cpu"), RDTYPE)
    r_steps = grid.r_coords(torch.device("cpu"), RDTYPE)[:-1]
    h_bathy = torch.tensor(data["h_bathy_inv"], dtype=RDTYPE)
    inits = {str(k): float(v) for k, v in zip(data["init_names"], data["init_vals"])}

    ssp = PhysicsRegularizedSSP(
        data["z_eof"], data["c_bg"], data["eof_basis"], data["eof_stds"],
        r_max=4200.0, z_max_water=210.0, range_dependent=range_dep, n_range_modes=2,
        use_neural_residual=use_siren, max_res_ms=5.0, dtype=RDTYPE,
    )
    geo = GeoacousticFieldINR(_geo_spec_from_data(data), r_max=4200.0, range_dependent=range_dep, n_range_modes=2, dtype=RDTYPE)
    mismatch = StructuredArrayMismatch(
        vla_tilt_init_deg=inits["vla_tilt_deg"], tla_tilt_init_deg=inits["tla_tilt_deg"],
        tla_tilt_bounds_deg=(25.0, 70.0), learn_vla_tilt=learn_mismatch, learn_tla_tilt=learn_mismatch, dtype=RDTYPE,
    )
    mismatch.tla_az_offset_deg.requires_grad_(False)
    res_vla = SparseLowRankResidual(len(all_freqs), len(data["vla_depths"]), rank=2, dtype=RDTYPE)
    res_tla = SparseLowRankResidual(len(all_freqs), len(data["tla_s_along"]), rank=2, dtype=RDTYPE)

    priors = PhysicsPriors(
        w_eof=0.70, w_eof_range=0.45, w_res_norm=0.45, w_res_smooth_r=0.25, w_res_smooth_z=0.25,
        w_hamilton=w_hamilton, hamilton_sigma_rho=0.14, w_geo_range=0.40, w_geo_prior=0.005,
    )

    stage_freq_sets = {
        "S1_low": [0, 1, 2],
        "S2_mid": [0, 1, 2, 3],
        "S3_full": f_tr.tolist(),
        "S4_decouple": f_tr.tolist(),
    }
    solvers = {
        k: DiffPESolver(all_freqs[fidx], z, dr=grid.dr, n_steps=grid.n_r, c0=1500.0, n_pade=4, theta_rot=0.05, checkpoint_chunk=200, dtype=CDTYPE)
        for k, fidx in stage_freq_sets.items()
    }

    z_vla_nom = torch.tensor(data["vla_depths"], dtype=RDTYPE)
    r_vla0 = torch.tensor([float(data["vla_r0"])], dtype=RDTYPE)
    s_tla = torch.tensor(data["tla_s_along"], dtype=RDTYPE)
    r_tla0 = torch.tensor([float(data["tla_r0"])], dtype=RDTYPE)
    z_tla_anch = float(data["tla_z_anch"])
    u_sa = torch.tensor([[1.0, 0.0]], dtype=RDTYPE)

    n_fwd_evals = 0
    h1_idx = geo.learnable_names.index("h_sed")
    stage_state = {"freeze_geo": False, "freeze_alpha": False}

    def _eval_step(stage: ContinuationStage):
        nonlocal n_fwd_evals
        fidx = list(stage.freq_indices)
        c_w, ssp_aux = ssp(r_steps, z)
        gr = geo.forward_range(r_steps)
        alp_s = gr["alpha_sed"].detach() if stage_state["freeze_alpha"] else gr["alpha_sed"]
        cf, rf, af, sponge = build_soft_layered_medium(
            z=z, c_water=c_w, bathymetry_h=h_bathy,
            h_sed=gr["h_sed"], c_sed_top=gr["c_sed_top"], c_sed_bot=gr["c_sed_top"] + gr["dc_sed"],
            rho_sed=gr["rho_sed"], alpha_sed=alp_s,
            h_mud=gr["h_mud"], c_mud_top=gr["c_mud_top"], c_mud_bot=gr["c_mud_top"] + gr["dc_mud"],
            rho_mud=gr["rho_mud"], alpha_mud=gr["alpha_mud"],
            c_base=gr["c_base"], rho_base=gr["rho_base"], alpha_base=gr["alpha_base"],
            sponge_fraction=grid.sponge_fraction,
        )
        u = solvers[stage.name].forward_envelope(float(data["z_s_true"]), cf, rf, af, sponge)
        n_fwd_evals += 1

        rv_coord, zv_coord = mismatch.vla_coords(r_vla0, z_vla_nom, float(z_vla_nom[0].item()), u_sa)
        rt_coord, zt_coord = mismatch.tla_coords(r_tla0, s_tla, z_tla_anch, 90.0, u_sa)
        pv = solvers[stage.name].sample_pressure_at_coords(u, rv_coord.squeeze(0), zv_coord.squeeze(0))
        pt = solvers[stage.name].sample_pressure_at_coords(u, rt_coord.squeeze(0), zt_coord.squeeze(0))

        if res_vla.enabled:
            pv = pv + res_vla()[fidx, :] * (torch.norm(pv.detach(), dim=-1, keepdim=True) / math.sqrt(pv.shape[-1]))
            pt = pt + res_tla()[fidx, :] * (torch.norm(pt.detach(), dim=-1, keepdim=True) / math.sqrt(pt.shape[-1]))

        Rv = torch.tensor(data["vla_csdms"][fidx], dtype=CDTYPE)
        Rt = torch.tensor(data["tla_csdms"][fidx], dtype=CDTYPE)
        lv = torch.tensor(data["vla_eig_max"][fidx], dtype=RDTYPE)
        lt = torch.tensor(data["tla_eig_max"][fidx], dtype=RDTYPE)

        lb_v, sv = bartlett_csdm_loss(pv, Rv, eig_max=lv)
        lb_t, st = bartlett_csdm_loss(pt, Rt, eig_max=lt)
        iv_obs = torch.clamp(torch.diagonal(Rv, dim1=-2, dim2=-1).real, min=1e-20)
        it_obs = torch.clamp(torch.diagonal(Rt, dim1=-2, dim2=-1).real, min=1e-20)
        lw_v = wasserstein_1d_loss(pv.real ** 2 + pv.imag ** 2, iv_obs, dim=-1)
        lw_t = wasserstein_1d_loss(pt.real ** 2 + pt.imag ** 2, it_obs, dim=-1)
        le_v = envelope_correlation_loss(pv.real ** 2 + pv.imag ** 2, iv_obs, dim=-1)
        le_t = envelope_correlation_loss(pt.real ** 2 + pt.imag ** 2, it_obs, dim=-1)

        l_bart = 0.5 * (lb_v + lb_t)
        l_w1 = 0.5 * (lw_v + lw_t)
        l_env = 0.5 * (le_v + le_t)
        l_prior, _ = priors(ssp, geo, ssp_aux)
        l_mis = mismatch.prior_loss()
        l_res = res_vla.reg_loss(w_nuc=0.004, w_l1=0.004) + res_tla.reg_loss(w_nuc=0.004, w_l1=0.004)
        total = stage.w_coh * l_bart + stage.w_w1 * l_w1 + stage.w_env * l_env + 0.045 * l_prior + 0.015 * l_mis + l_res
        return total, {"bartlett": float(0.5 * (sv.mean() + st.mean()).item()), "tla_tilt": float(mismatch.tla_tilt_deg().detach().item())}

    def _on_stage(stage: ContinuationStage) -> None:
        res_vla.set_enabled(stage.enable_residual and enable_residual_s4, init_scale=0.12)
        res_tla.set_enabled(stage.enable_residual and enable_residual_s4, init_scale=0.12)
        ssp.range_dependent = stage.enable_range_dep and range_dep
        geo.set_range_dependent(stage.enable_range_dep and range_dep)
        stage_state["freeze_geo"] = (stage.name == "S1_low")
        stage_state["freeze_alpha"] = (stage.name in ("S1_low", "S2_mid"))
        geo.u_global.requires_grad_(not stage_state["freeze_geo"])
        if stage.name == "S2_mid":
            lo_v, hi_v = float(geo.lo_t[h1_idx]), float(geo.hi_t[h1_idx])
            mid, half = 0.5 * (lo_v + hi_v), 0.5 * (hi_v - lo_v)
            s_scan = ContinuationStage(
                "S1_low", [0, 1, 2], n_iters=1, w_w1=(2.0 if use_w1_env else 0.0), w_env=(1.0 if use_w1_env else 0.0), w_coh=1.5,
                enable_residual=False, enable_range_dep=False,
            )
            ssp.range_dependent = False
            geo.set_range_dependent(False)
            best_h, best_l = 15.0, float("inf")
            with torch.no_grad():
                for hv in h1_scan_cands:
                    geo.u_global.data[h1_idx] = math.atanh((hv - mid) / half)
                    lv, m = _eval_step(s_scan)
                    print(f"    [h1 scan] h1={hv:4.1f}m -> loss={lv.item():.4f}, bart={m['bartlett']:.4f}", flush=True)
                    if lv.item() < best_l:
                        best_l, best_h = float(lv.item()), hv
                geo.u_global.data[h1_idx] = math.atanh((best_h - mid) / half)
            ssp.range_dependent = stage.enable_range_dep and range_dep
            geo.set_range_dependent(stage.enable_range_dep and range_dep)
            print(f"  -> Selected coarse h1={best_h:.1f}m", flush=True)

    w1_s1 = 3.0 if use_w1_env else 0.0
    env_s1 = 1.0 if use_w1_env else 0.0
    w1_s2 = 2.0 if use_w1_env else 0.0
    env_s2 = 0.8 if use_w1_env else 0.0
    w1_s3 = 0.8 if use_w1_env else 0.0
    env_s3 = 0.4 if use_w1_env else 0.0
    w1_s4 = 0.6 if use_w1_env else 0.0
    env_s4 = 0.3 if use_w1_env else 0.0

    if single_stage:
        stages = [
            ContinuationStage("S3_full", f_tr.tolist(), n_iters=58, lr=0.035, w_w1=w1_s3, w_env=env_s3, w_coh=2.0, enable_residual=False, enable_range_dep=range_dep),
        ]
    else:
        stages = [
            ContinuationStage("S1_low", [0, 1, 2], n_iters=10, lr=0.070, w_w1=w1_s1, w_env=env_s1, w_coh=1.0, enable_residual=False, enable_range_dep=False),
            ContinuationStage("S2_mid", [0, 1, 2, 3], n_iters=20, lr=0.050, w_w1=w1_s2, w_env=env_s2, w_coh=1.6, enable_residual=False, enable_range_dep=False),
            ContinuationStage("S3_full", f_tr.tolist(), n_iters=20, lr=0.035, w_w1=w1_s3, w_env=env_s3, w_coh=2.0, enable_residual=False, enable_range_dep=range_dep),
            ContinuationStage("S4_decouple", f_tr.tolist(), n_iters=8, lr=0.015, w_w1=w1_s4, w_env=env_s4, w_coh=2.0, enable_residual=enable_residual_s4, enable_range_dep=range_dep),
        ]

    param_groups = [
        {"params": [mismatch.vla_tilt_en], "lr_scale": 4.0},
        {"params": [mismatch.tla_tilt_u], "lr_scale": 1.3},
        {"params": [geo.u_global], "lr_scale": 2.0},
        {"params": [ssp.eof_z], "lr_scale": 1.4},
        {
            "params": (
                [p for p in list(ssp.parameters()) + list(geo.parameters()) if p is not geo.u_global and p is not ssp.eof_z]
                + list(res_vla.parameters())
                + list(res_tla.parameters())
            ),
            "lr_scale": 0.9,
        },
    ]
    tag_lbl = ab.get("name", "Full") if ab else "Full"
    print(f"\n================ [Suite A] Diff-PE ({tag_lbl}) Joint Inversion + UQ ================", flush=True)
    opt = MultiFreqContinuationOptimizer(params_fn=lambda: param_groups, eval_step_fn=_eval_step, on_stage_start=_on_stage)
    opt.run(stages, verbose=True)
    geo.u_global.requires_grad_(True)

    # Record MAP evaluation first (preserving enabled residuals for with_res check, then cleanly disabling)
    with torch.no_grad():
        vmag_map, vvec_map = mismatch.vla_tilt_deg()
        # Radial tilt along u_sa = [1, 0] preserves sign cleanly
        vla_tilt_signed_map = float(vvec_map[0].item())
        tla_tilt_map = float(mismatch.tla_tilt_deg().item())

    metrics = _evaluate_method_metrics(
        "diff_pe" if not ab else str(ab.get("name", "diff_pe")), data, grid, ssp, geo,
        vla_tilt_deg_val=vla_tilt_signed_map, tla_tilt_deg_val=tla_tilt_map,
        res_vla=res_vla, res_tla=res_tla,
        elapsed_s=float(time.time() - t_start), n_forward_evals=int(n_fwd_evals),
    )
    if ab:
        metrics["ablation"] = ab

    if save_map_path is not None:
        save_map_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "ssp": ssp.state_dict(),
            "geo": geo.state_dict(),
            "mismatch": mismatch.state_dict(),
            "vla_tilt_signed_map": vla_tilt_signed_map,
            "tla_tilt_map": tla_tilt_map,
            "metrics": {k: v for k, v in metrics.items() if k != "ssp_anom_2d"},
        }, save_map_path)

    res_vla.set_enabled(False)
    res_tla.set_enabled(False)
    if not run_uq:
        return metrics

    # SVGD + Diagonal Laplace Bayesian UQ on [eof_z(4), eof_range_0(2), geo.u_global(6), vla_tilt_e(1), tla_tilt_u(1)]
    print("  Running SVGD Bayesian UQ (12 particles x 10 iters) + Laplace cross-check...", flush=True)
    f_uq = [0, 1, 2]
    solver_uq = solvers["S1_low"]
    priors_uq = PhysicsPriors(
        w_eof=1.0, w_eof_range=0.8, w_res_norm=0.45, w_hamilton=0.80,
        hamilton_sigma_rho=0.14, w_geo_range=0.40, w_geo_prior=0.04,
    )

    eof_z_map = ssp.eof_z.detach().clone()
    eof_r_map = ssp.eof_range_coeffs.detach().clone()  # (4, 2)
    geo_u_map = geo.u_global.detach().clone()
    vla_e_map = mismatch.vla_tilt_en.detach()[0:1].clone()
    tla_u_map = mismatch.tla_tilt_u.detach().view(1).clone()

    # Latent vector dims: 4 eof_z + 2 first range harmonic coeffs (EOF0, EOF1) + 6 geo + 1 vla_e + 1 tla_u = 14
    theta_map = torch.cat([eof_z_map, eof_r_map[:2, 0], geo_u_map, vla_e_map, tla_u_map])
    scales = torch.tensor([0.7] * 4 + [0.6] * 2 + [0.35] * 6 + [0.9, 0.35], dtype=RDTYPE)

    def _neg_log_prob(vec: torch.Tensor) -> torch.Tensor:
        ez = vec[0:4]
        er0 = vec[4:6]
        gu = vec[6:12]
        ve = vec[12:13]
        tu = vec[13]

        er_full = torch.cat([torch.cat([er0, eof_r_map[2:, 0]]).unsqueeze(-1), eof_r_map[:, 1:2]], dim=-1)
        v_en_full = torch.cat([ve, torch.zeros(1, dtype=RDTYPE)])

        orig = (ssp.eof_z, ssp.eof_range_coeffs, geo.u_global, mismatch.vla_tilt_en, mismatch.tla_tilt_u)
        del ssp._parameters["eof_z"]
        del ssp._parameters["eof_range_coeffs"]
        del geo._parameters["u_global"]
        del mismatch._parameters["vla_tilt_en"]
        del mismatch._parameters["tla_tilt_u"]
        ssp.eof_z = ez
        ssp.eof_range_coeffs = er_full
        geo.u_global = gu
        mismatch.vla_tilt_en = v_en_full
        mismatch.tla_tilt_u = tu
        try:
            c_w, ssp_aux = ssp(r_steps, z)
            gr = geo.forward_range(r_steps)
            cf, rf, af, sponge = build_soft_layered_medium(
                z=z, c_water=c_w, bathymetry_h=h_bathy,
                h_sed=gr["h_sed"], c_sed_top=gr["c_sed_top"], c_sed_bot=gr["c_sed_top"] + gr["dc_sed"],
                rho_sed=gr["rho_sed"], alpha_sed=gr["alpha_sed"],
                h_mud=gr["h_mud"], c_mud_top=gr["c_mud_top"], c_mud_bot=gr["c_mud_top"] + gr["dc_mud"],
                rho_mud=gr["rho_mud"], alpha_mud=gr["alpha_mud"],
                c_base=gr["c_base"], rho_base=gr["rho_base"], alpha_base=gr["alpha_base"],
                sponge_fraction=grid.sponge_fraction,
            )
            u = solver_uq.forward_envelope(float(data["z_s_true"]), cf, rf, af, sponge)
            rvc, zvc = mismatch.vla_coords(r_vla0, z_vla_nom, float(z_vla_nom[0].item()), u_sa)
            rtc, ztc = mismatch.tla_coords(r_tla0, s_tla, z_tla_anch, 90.0, u_sa)
            pv = solver_uq.sample_pressure_at_coords(u, rvc.squeeze(0), zvc.squeeze(0))
            pt = solver_uq.sample_pressure_at_coords(u, rtc.squeeze(0), ztc.squeeze(0))
            Rv = torch.tensor(data["vla_csdms"][f_uq], dtype=CDTYPE)
            Rt = torch.tensor(data["tla_csdms"][f_uq], dtype=CDTYPE)
            lv = torch.tensor(data["vla_eig_max"][f_uq], dtype=RDTYPE)
            lt = torch.tensor(data["tla_eig_max"][f_uq], dtype=RDTYPE)
            lb_v, _ = bartlett_csdm_loss(pv, Rv, eig_max=lv)
            lb_t, _ = bartlett_csdm_loss(pt, Rt, eig_max=lt)
            iv = torch.clamp(torch.diagonal(Rv, dim1=-2, dim2=-1).real, min=1e-20)
            it = torch.clamp(torch.diagonal(Rt, dim1=-2, dim2=-1).real, min=1e-20)
            lw = 0.5 * (
                wasserstein_1d_loss(pv.real ** 2 + pv.imag ** 2, iv, dim=-1)
                + wasserstein_1d_loss(pt.real ** 2 + pt.imag ** 2, it, dim=-1)
            )
            l_prior, _ = priors_uq(ssp, geo, ssp_aux)
            l_mis = mismatch.prior_loss()
            eff_n = 16.0
            nll = eff_n * (1.2 * 0.5 * (lb_v + lb_t) + 0.5 * lw) + 1.0 * l_prior + 1.0 * l_mis
        finally:
            ssp.eof_z = orig[0]
            ssp.eof_range_coeffs = orig[1]
            geo.u_global = orig[2]
            mismatch.vla_tilt_en = orig[3]
            mismatch.tla_tilt_u = orig[4]
        return nll

    def _lp_and_grad(vec: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        v = vec.detach().requires_grad_(True)
        nll = _neg_log_prob(v)
        g = torch.autograd.grad(nll, v)[0]
        return -nll.detach(), -g.detach()

    sampler = SVGDSampler(_lp_and_grad, dim=theta_map.numel(), scales=scales, dtype=RDTYPE)
    particles, svgd_info = sampler.sample(theta_map, n_particles=12, n_iters=10, init_std=0.45, lr=0.10, verbose=True)

    # Decode 2D SSP particles and geo+tilt particles
    r_np = r_steps.numpy()
    z_np = z.numpy()
    h_inv_np = data["h_bathy_inv"][:, None]
    water_mask = z_np[None, :] <= (h_inv_np - 2.0)
    c_true_2d = data["c_true_2d"]

    ssp_2d_samples = []
    phys_samples = []
    with torch.no_grad():
        for pv in particles:
            ssp.eof_z.copy_(pv[0:4])
            ssp.eof_range_coeffs[:2, 0].copy_(pv[4:6])
            geo.u_global.copy_(pv[6:12])
            mismatch.vla_tilt_en[0].copy_(pv[12])
            mismatch.tla_tilt_u.copy_(pv[13])
            cw_p, _ = ssp(r_steps, z)
            ssp_2d_samples.append(cw_p.numpy())
            gg = geo.forward_global()
            phys_samples.append([
                float(gg["h_sed"].item()), float(gg["c_sed_top"].item()),
                float(gg["rho_sed"].item()), float(gg["alpha_sed"].item()),
                float(gg["c_mud_top"].item()), float(mismatch.vla_tilt_en[0].item()),
                float(mismatch.tla_tilt_deg().item()),
            ])
        ssp.eof_z.copy_(eof_z_map)
        ssp.eof_range_coeffs.copy_(eof_r_map)
        geo.u_global.copy_(geo_u_map)
        mismatch.vla_tilt_en[0].copy_(vla_e_map[0])
        mismatch.tla_tilt_u.copy_(tla_u_map[0])

    ssp_arr = np.asarray(ssp_2d_samples)  # (M, N_r, N_z)
    phys_arr = np.asarray(phys_samples)   # (M, 7)
    ssp_sum = summarize_posterior(ssp_arr, hpd_prob=0.95)
    phys_sum = summarize_posterior(phys_arr, hpd_prob=0.95)

    p_names = ["h_sed", "c_sed_top", "rho_sed", "alpha_sed", "c_mud_top", "vla_tilt_deg", "tla_tilt_deg"]
    truth_map = {str(k): float(v) for k, v in zip(data["truth_names"], data["truth_vals"])}
    geo_tilt_cov = float(np.mean([
        (truth_map[nm] >= phys_sum["ci_low"][i]) and (truth_map[nm] <= phys_sum["ci_high"][i])
        for i, nm in enumerate(p_names)
    ]))

    lap_stds = compute_diagonal_laplace_std(_neg_log_prob, theta_map, fd_eps=1e-2)
    metrics["elapsed_s"] = float(time.time() - t_start)
    metrics["uq"] = {
        "svgd_info": svgd_info,
        "ssp_2d_std": ssp_sum["std"].astype(np.float32).tolist(),
        "ssp_2d_mean_std_ms": float(np.mean(ssp_sum["std"][water_mask])),
        "ssp_2d_95_coverage": float(np.mean((c_true_2d[water_mask] >= ssp_sum["ci_low"][water_mask]) & (c_true_2d[water_mask] <= ssp_sum["ci_high"][water_mask]))),
        "geo_tilt_95_coverage": geo_tilt_cov,
        "laplace_latent_std_mean": float(torch.mean(lap_stds).item()),
        "posterior": {
            nm: {
                "mean": float(phys_sum["mean"][i]),
                "std": float(phys_sum["std"][i]),
                "ci_low": float(phys_sum["ci_low"][i]),
                "ci_high": float(phys_sum["ci_high"][i]),
            }
            for i, nm in enumerate(p_names)
        },
    }
    return metrics


def generate_synthetic_figures(summary: Dict[str, object], data: Dict[str, np.ndarray], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    r_km = data["r_inv"] / 1000.0
    z_m = data["z_inv"]
    h_b = data["h_bathy_inv"]
    z_max_plot = 215.0
    m_z = z_m <= z_max_plot
    z_p = z_m[m_z]

    c_bg_inv = np.interp(z_m, data["z_eof"], data["c_bg"])[None, :]
    true_anom = (data["c_true_2d"] - c_bg_inv)[:, m_z].copy()
    mask_sed = z_p[None, :] > h_b[:, None]
    true_anom[mask_sed] = np.nan

    # Figure 1: 2D SSP Anomaly & Uncertainty Comparison (2x4)
    fig, axes = plt.subplots(2, 4, figsize=(19.5, 8.2), sharex=True, sharey=True)
    vmin, vmax = -5.5, 5.5
    field_specs = [
        ("saga_ga", "SAGA/GA"),
        ("gp_bo", "GP-BO+PE"),
        ("turbo", "TuRBO+PE"),
        ("pinn", "Pure PINN"),
        ("ad_pe", "Unregularized AD-PE"),
        ("diff_pe", "Diff-PE (Ours)"),
    ]
    panels = [("Ground Truth SSP Anomaly\n(Slope + Knoll + Front + ISW)", true_anom)]
    for mk, mlbl in field_specs:
        if mk in summary:
            panels.append((f"{mlbl}\n(2D RMSE={summary[mk]['ssp_2d_rmse_ms']:.2f} m/s)", np.array(summary[mk]["ssp_anom_2d"])[:, m_z]))
    for ax, (title, arr) in zip(axes.flat[: len(panels)], panels):
        a = arr.copy()
        a[mask_sed] = np.nan
        im = ax.pcolormesh(r_km, z_p, a.T, shading="auto", cmap="RdBu_r", vmin=vmin, vmax=vmax)
        ax.plot(r_km, h_b, "k-", lw=2.0)
        ax.fill_between(r_km, h_b, z_max_plot, color="0.82", zorder=3)
        ax.set_ylim(z_max_plot, 0.0)
        ax.set_title(title, fontsize=10.5)
        fig.colorbar(im, ax=ax, label="dc (m/s)", fraction=0.046, pad=0.03)

    ax = axes.flat[len(panels)]
    std_2d = np.array(summary["diff_pe"]["uq"]["ssp_2d_std"])[:, m_z].copy()
    std_2d[mask_sed] = np.nan
    im_s = ax.pcolormesh(r_km, z_p, std_2d.T, shading="auto", cmap="viridis", vmin=0.0, vmax=max(2.0, float(np.nanmax(std_2d))))
    ax.plot(r_km, h_b, "k-", lw=2.0)
    ax.fill_between(r_km, h_b, z_max_plot, color="0.82", zorder=3)
    ax.set_ylim(z_max_plot, 0.0)
    ax.set_title(f"Diff-PE 2D Posterior Std\n(95% HPD Cov={summary['diff_pe']['uq']['ssp_2d_95_coverage']*100:.0f}%)", fontsize=10.5)
    fig.colorbar(im_s, ax=ax, label="Std (m/s)", fraction=0.046, pad=0.03)

    for ax_unused in axes.flat[len(panels) + 1 :]:
        ax_unused.axis("off")
    for r_i in range(2):
        axes[r_i, 0].set_ylabel("Depth (m)")
    for c_i in range(4):
        axes[1, c_i].set_xlabel("Range (km)")
    plt.tight_layout()
    fig.savefig(out_dir / "synth_2d_fields_comparison.png", dpi=180)
    plt.close(fig)

    # Figure 2: Quantitative Comparison across All Methods (1x3)
    fig, axes = plt.subplots(1, 3, figsize=(17.8, 5.4))
    all_specs = [
        ("prior", "Prior", "#b0b0b0"),
        ("saga_ga", "SAGA/GA", "#ff7f0e"),
        ("gp_bo", "GP-BO+PE", "#17becf"),
        ("turbo", "TuRBO+PE", "#2ca02c"),
        ("pinn", "Pure PINN", "#9467bd"),
        ("ad_pe", "AD-PE", "#d62728"),
        ("diff_pe", "Diff-PE\n(Ours)", "#1f77b4"),
    ]
    present = [(k, lbl, col) for k, lbl, col in all_specs if k in summary]
    methods = [k for k, _, _ in present]
    m_labels = [lbl for _, lbl, _ in present]
    colors = [col for _, _, col in present]

    # Panel A: 2D SSP RMSE & Front RMSE & 2D TL RMSE
    ax = axes[0]
    x = np.arange(len(methods))
    w = 0.25
    ssp_vals = [summary[m]["ssp_2d_rmse_ms"] for m in methods]
    front_vals = [summary[m]["ssp_front_rmse_ms"] for m in methods]
    tl_vals = [summary[m]["tl_2d_rmse_db"] for m in methods]
    ax.bar(x - w, ssp_vals, width=w, color="#1f77b4", label="2D SSP RMSE (m/s)")
    ax.bar(x, front_vals, width=w, color="#2ca02c", label="ISW/Front RMSE (m/s)")
    ax.bar(x + w, tl_vals, width=w, color="#ff7f0e", label="2D TL RMSE (dB)")
    ax.set_xticks(x); ax.set_xticklabels(m_labels, fontsize=8.0)
    ax.set_ylim(0.0, 8.2)
    ax.set_ylabel("Error (m/s or dB)")
    ax.set_title("2D Environmental & TL Field Accuracy")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=7.8, loc="upper right")

    # Panel B: Geoacoustic & TLA Tilt Recovery normalized to truth
    ax = axes[1]
    truth_map = {str(k): float(v) for k, v in zip(data["truth_names"], data["truth_vals"])}
    p_keys = ["h_sed", "c_sed_top", "rho_sed", "alpha_sed", "c_mud_top", "tla_tilt_deg"]
    p_lbls = ["h1", "c1_top", "rho1", "alpha1", "c2_top", "TLA tilt"]
    yp = np.arange(len(p_keys))
    inv_specs = [
        (k, "Diff-PE (95% HPD)" if k == "diff_pe" else lbl.replace("\n", " "), col)
        for k, lbl, col in present if k != "prior"
    ]
    offs = np.linspace(-0.30, 0.30, len(inv_specs))
    for (m_key, lbl, col), off in zip(inv_specs, offs):
        ms, elo, ehi = [], [], []
        for k in p_keys:
            tr = truth_map[k]
            if m_key == "diff_pe" and k in summary["diff_pe"]["uq"]["posterior"]:
                p = summary["diff_pe"]["uq"]["posterior"][k]
                ms.append(p["mean"] / tr)
                elo.append((p["mean"] - p["ci_low"]) / tr)
                ehi.append((p["ci_high"] - p["mean"]) / tr)
            else:
                val = summary[m_key]["tla_tilt_deg"] if k == "tla_tilt_deg" else summary[m_key]["geo_map"][k]
                ms.append(val / tr); elo.append(0.0); ehi.append(0.0)
        ax.errorbar(ms, yp + off, xerr=[elo, ehi], fmt="o", color=col, capsize=2.5, ms=4.2, label=lbl)
    ax.axvline(1.0, color="k", ls="--", lw=1.2, label="Truth = 1.0")
    ax.set_yticks(yp); ax.set_yticklabels(p_lbls)
    ax.set_xlabel("Estimate / Ground Truth")
    ax.set_title("Geoacoustic & Tilt Recovery")
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend(fontsize=7.2, loc="upper right")

    # Panel C: Bartlett Generalization (Train / Blind LFO / Blind LRO)
    ax = axes[2]
    cats = ["Train\n(6 freqs)", "Blind LFO\n(160/310 Hz)", "Blind LRO\n(Unseen 3.95 km)"]
    xc = np.arange(len(cats))
    n_m = len(methods)
    wm = 0.80 / max(1, n_m)
    for idx_m, (m_key, lbl, col) in enumerate(present):
        vals = [summary[m_key]["bartlett_train"], summary[m_key]["bartlett_lfo"], summary[m_key]["bartlett_lro"]]
        ax.bar(xc + (idx_m - 0.5 * (n_m - 1)) * wm, vals, width=wm, color=col, edgecolor="k", lw=0.4, label=lbl.replace("\n", " "))
    ax.set_xticks(xc); ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylim(0.0, 1.16)
    ax.set_ylabel("Mean Normalized Bartlett Power")
    ax.set_title("In-Sample & Blind Generalization")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=7.0, ncol=2, loc="upper right")

    plt.tight_layout()
    fig.savefig(out_dir / "synth_benchmark_metrics.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 Suite A: 2D Synthetic Benchmark Comparison")
    parser.add_argument(
        "--method",
        nargs="+",
        default=["all"],
        choices=["prior", "saga_ga", "gp_bo", "turbo", "pinn", "ad_pe", "diff_pe", "finalize", "replot", "all"],
    )
    args = parser.parse_args()
    sel = set(args.method)
    if "all" in sel:
        sel = {"prior", "saga_ga", "gp_bo", "turbo", "pinn", "ad_pe", "diff_pe", "finalize"}

    cache_p = REPO_ROOT / "data" / "processed" / "synth_slope_front_s2.npz"
    data = generate_synthetic_slope_front_benchmark(cache_p, seed=2026)
    grid = WaveguideGrid(dz=2.0, dr=25.0, z_max=340.0, r_max=4200.0, sponge_fraction=0.22)

    out_dir = REPO_ROOT / "results" / "stage2"
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "synth_metrics.json"
    all_methods = ["prior", "saga_ga", "gp_bo", "turbo", "pinn", "ad_pe", "diff_pe"]

    def _part_path(k: str) -> Path:
        return out_dir / f"synth_part_{k}.json"

    def _save_part(k: str, obj: Dict) -> None:
        with open(_part_path(k), "w") as f:
            json.dump(obj, f, indent=2)

    if "prior" in sel:
        _save_part("prior", run_prior_method(data, grid))
        print("-> Saved synth_part_prior.json", flush=True)
    if "saga_ga" in sel:
        _save_part("saga_ga", run_saga_method(data, grid))
        print("-> Saved synth_part_saga_ga.json", flush=True)
    if "gp_bo" in sel:
        _save_part("gp_bo", run_gp_bo_method(data, grid))
        print("-> Saved synth_part_gp_bo.json", flush=True)
    if "turbo" in sel:
        _save_part("turbo", run_turbo_method(data, grid))
        print("-> Saved synth_part_turbo.json", flush=True)
    if "pinn" in sel:
        _save_part("pinn", run_pinn_method(data, grid))
        print("-> Saved synth_part_pinn.json", flush=True)
    if "ad_pe" in sel:
        _save_part("ad_pe", run_ad_pe_method(data, grid))
        print("-> Saved synth_part_ad_pe.json", flush=True)
    if "diff_pe" in sel:
        _save_part("diff_pe", run_diff_pe_method(data, grid))
        print("-> Saved synth_part_diff_pe.json", flush=True)

    if "replot" in sel:
        with open(metrics_path, "r") as f:
            summary = json.load(f)
        generate_synthetic_figures(summary, data, out_dir)
        print("-> Regenerated Suite A figures from synth_metrics.json", flush=True)

    if "finalize" in sel:
        existing: Dict[str, Dict] = {}
        if metrics_path.exists():
            with open(metrics_path, "r") as f:
                existing = json.load(f)
        summary: Dict[str, object] = {}
        for k in all_methods:
            pp = _part_path(k)
            if pp.exists():
                with open(pp, "r") as f:
                    summary[k] = json.load(f)
            elif k in existing:
                summary[k] = existing[k]
        with open(metrics_path, "w") as f:
            json.dump(summary, f, indent=2)
        generate_synthetic_figures(summary, data, out_dir)
        print("\n=== SUITE A: 2D SYNTHETIC BENCHMARK SUMMARY ===")
        for mk in [m for m in all_methods if m in summary]:
            m = summary[mk]
            pe_t = m.get("pe_eval_time_s", m["elapsed_s"])
            gp_t = m.get("surrogate_time_s", 0.0)
            print(
                f"  {mk:8s} | time={m['elapsed_s']:5.1f}s (pe={pe_t:5.1f}s, gp={gp_t:4.1f}s) evals={m['n_forward_evals']:4d} | "
                f"SSP2D={m['ssp_2d_rmse_ms']:.3f} Front={m['ssp_front_rmse_ms']:.3f} TL2D={m['tl_2d_rmse_db']:.3f}dB | "
                f"Train/LFO/LRO=({m['bartlett_train']:.3f}/{m['bartlett_lfo']:.3f}/{m['bartlett_lro']:.3f}) | "
                f"h1={m['geo_map']['h_sed']:.2f} c1={m['geo_map']['c_sed_top']:.1f} TLA={m['tla_tilt_deg']:.2f}deg VLA={m['vla_tilt_deg']:.2f}deg | "
                f"PDE_res={m['pde_residual_rms']:.2e}"
            )


if __name__ == "__main__":
    main()
