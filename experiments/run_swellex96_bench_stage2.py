"""Stage 2 Suite B: Real SWellEx-96 Event S5 (VLA+TLA) benchmark against SAGA/GA, Pure PINN, and Unregularized AD-PE.

Evaluates all methods identically on Stage 1's held-out checks:
  - Held-out Station 5 CTD `i9605.prn` (SSP RMSE)
  - Official 3-layer SWellEx-96 Geoacoustic Truth + Surveyed TLA tilt (43.5 deg) & L_tow
  - In-sample Train (9 tones), Leave-Freq-Out (148-388 Hz), Leave-Range-Out (blind snaps),
    and Cross-Array Blind HLA (HLA-N & HLA-S).
Reuses Stage 1 Prior Baseline & Diff-PE (VLA+TLA) directly from results/stage1/swellex96_metrics.json.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from data_pipelines.swellex96 import SWELLEX_GEO_TRUTH
from diff_pe.baselines import UnconstrainedSSPGrid, run_ad_pe_baseline, run_pinn_inversion, run_saga_ga
from diff_pe.losses.hybrid_loss import bartlett_csdm_loss, wasserstein_1d_loss
from diff_pe.models.priors import PhysicsPriors, hamilton_density_from_vp
from diff_pe.solver.medium import WaveguideGrid, build_soft_layered_medium
from diff_pe.solver.pe_solver import DiffPESolver
from experiments.run_swellex96_stage1 import (
    CDTYPE,
    RDTYPE,
    SWellExJointSystem,
    TEST_FREQ_IDX,
    TEST_SNAP_IDX,
    TRAIN_FREQ_IDX,
    TRAIN_SNAP_IDX,
    _eval_arrays,
)


def _evaluate_swellex_system(
    name: str,
    sys_mod: SWellExJointSystem,
    data: Dict[str, np.ndarray],
    elapsed_s: float,
    n_forward_evals: int,
    pde_residual_rms: float = 0.0,
    pde_residual_rel: float = 0.0,
) -> Dict[str, object]:
    """Unified fine-grid Stage-1-compatible evaluation of any SWellEx-96 VLA+TLA inversion."""
    all_freqs = data["freqs"]
    grid_fine = WaveguideGrid(dz=1.5, dr=25.0, z_max=360.0, r_max=4500.0, sponge_fraction=0.22)
    z_fine = grid_fine.z_coords(torch.device("cpu"), RDTYPE)

    solver_tr = DiffPESolver(all_freqs[TRAIN_FREQ_IDX], z_fine, dr=grid_fine.dr, n_steps=grid_fine.n_r, c0=1500.0, n_pade=4, theta_rot=0.05, checkpoint_chunk=300, dtype=CDTYPE)
    solver_te = DiffPESolver(all_freqs[TEST_FREQ_IDX], z_fine, dr=grid_fine.dr, n_steps=grid_fine.n_r, c0=1500.0, n_pade=4, theta_rot=0.05, checkpoint_chunk=300, dtype=CDTYPE)

    def _mean_b(ev: Dict) -> Dict[str, float]:
        out = {}
        all_s = []
        for ak, v in ev["per_array"].items():
            sc = torch.cat(v["scores"], dim=-1)
            out[ak] = float(torch.mean(sc).item())
            all_s.append(sc.reshape(-1))
        out["overall"] = float(torch.mean(torch.cat(all_s)).item())
        return out

    with torch.no_grad():
        tr_ev = _eval_arrays(sys_mod, data, ["vla", "tla"], TRAIN_SNAP_IDX, TRAIN_FREQ_IDX, grid_fine, solver_tr)
        lfo_ev = _eval_arrays(sys_mod, data, ["vla", "tla"], TRAIN_SNAP_IDX, TEST_FREQ_IDX, grid_fine, solver_te)
        lro_ev = _eval_arrays(sys_mod, data, ["vla", "tla"], TEST_SNAP_IDX, TRAIN_FREQ_IDX, grid_fine, solver_tr)
        hla_ev = _eval_arrays(sys_mod, data, ["hlan", "hlas"], TRAIN_SNAP_IDX, TRAIN_FREQ_IDX, grid_fine, solver_tr)

        z_eval = torch.tensor(data["z_eof"][data["z_eof"] <= 215.0], dtype=RDTYPE)
        c_inv = sys_mod.ssp.profile_at_range(1500.0, z_eval).numpy()
        c_truth = data["c_truth_i9605"][data["z_eof"] <= 215.0]
        ssp_rmse = float(np.sqrt(np.mean((c_inv - c_truth) ** 2)))

        g_map = {k: float(v.item()) for k, v in sys_mod.geo.forward_global().items()}
        rho_ham = float(hamilton_density_from_vp(sys_mod.geo.forward_global()["c_sed_top"]).item())
        ham_res = abs(g_map["rho_sed"] - rho_ham)
        vla_tilt_mag, _ = sys_mod.mismatch.vla_tilt_deg()
        tla_tilt_val = float(sys_mod.mismatch.tla_tilt_deg().item())
        l_tow_val = float(sys_mod.l_tow().item())

    return {
        "method": name,
        "elapsed_s": float(elapsed_s),
        "n_forward_evals": int(n_forward_evals),
        "pde_residual_rms": float(pde_residual_rms),
        "pde_residual_rel": float(pde_residual_rel),
        "ssp_rmse_ms": ssp_rmse,
        "z_eval": z_eval.numpy().tolist(),
        "c_inv": c_inv.tolist(),
        "geo_map": g_map,
        "hamilton_residual": float(ham_res),
        "vla_tilt_deg": float(vla_tilt_mag.item()),
        "tla_tilt_deg": tla_tilt_val,
        "l_tow_m": l_tow_val,
        "bartlett_train": _mean_b(tr_ev),
        "bartlett_leave_freq_out": _mean_b(lfo_ev),
        "bartlett_leave_range_out": _mean_b(lro_ev),
        "bartlett_cross_array_hla": _mean_b(hla_ev),
    }


def run_swellex_saga(data: Dict[str, np.ndarray]) -> Dict[str, object]:
    """SAGA/GA + Powell over global SWellEx-96 parameters on coarse PE grid, then exact fine evaluation."""
    all_freqs = data["freqs"]
    f_coarse = [0, 1, 2, 3, 4]  # 49..112 Hz for tractable GA batch evals (still captures dispersion)
    grid_c = WaveguideGrid(dz=2.0, dr=30.0, z_max=340.0, r_max=4500.0, sponge_fraction=0.22)
    z_c = grid_c.z_coords(torch.device("cpu"), RDTYPE)
    r_c = grid_c.r_coords(torch.device("cpu"), RDTYPE)[:-1]
    solver_c = DiffPESolver(all_freqs[f_coarse], z_c, dr=grid_c.dr, n_steps=grid_c.n_r, c0=1500.0, n_pade=3, theta_rot=0.05, checkpoint_chunk=300, dtype=CDTYPE)

    c_bg_z = torch.tensor(np.interp(z_c.numpy(), data["z_eof"], data["c_bg"]), dtype=RDTYPE)
    eofs_z = torch.tensor(np.stack([np.interp(z_c.numpy(), data["z_eof"], data["eof_basis"][k]) for k in range(4)], axis=0), dtype=RDTYPE)
    eof_stds_t = torch.tensor(data["eof_stds"], dtype=RDTYPE)

    ship_en = torch.tensor(data["ship_en"][TRAIN_SNAP_IDX], dtype=RDTYPE)
    v_ship_en = torch.tensor(data["v_ship_en"][TRAIN_SNAP_IDX], dtype=RDTYPE)
    z_vla_nom = torch.tensor(data["vla_depths"], dtype=RDTYPE)
    s_tla = torch.tensor(data["tla_s_along"], dtype=RDTYPE)
    z_tla_anch = float(data["tla_depths"][0])
    vla_en = torch.tensor(data["vla_en"], dtype=RDTYPE)
    tla_en = torch.tensor(data["tla_en"], dtype=RDTYPE)
    s_bathy = np.linspace(0.0, 1.0, 101)

    # Pre-cache CSDMs and lambda1 for f_coarse x TRAIN_SNAP_IDX
    R_vla = [torch.tensor(data["vla_csdms"][f_coarse, si], dtype=CDTYPE) for si in TRAIN_SNAP_IDX]
    R_tla = [torch.tensor(data["tla_csdms"][f_coarse, si], dtype=CDTYPE) for si in TRAIN_SNAP_IDX]
    l_vla = [torch.tensor(data["vla_eig_max"][f_coarse, si], dtype=RDTYPE) for si in TRAIN_SNAP_IDX]
    l_tla = [torch.tensor(data["tla_eig_max"][f_coarse, si], dtype=RDTYPE) for si in TRAIN_SNAP_IDX]

    # 14D: [eof_z(4), h_sed, c_sed_top, dc_sed, rho_sed, alpha_sed, c_mud_top, vla_e, vla_n, tla_tilt, l_tow]
    bounds = [
        (-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5),
        (8.0, 45.0), (1490.0, 1730.0), (0.0, 60.0), (1.35, 2.25), (0.03, 0.65), (1700.0, 2200.0),
        (-5.0, 5.0), (-5.0, 5.0), (25.0, 70.0), (0.0, 200.0),
    ]
    x_init = np.array([
        0.0, 0.0, 0.0, 0.0,
        16.5, 1620.0, 25.0, 1.90, 0.32, 1960.0,
        0.0, 0.0, 36.0, 40.0,
    ], dtype=np.float64)

    sys_eval = SWellExJointSystem(data, r_max_grid=4500.0, arrays=("vla", "tla"), dtype=RDTYPE)

    def _eval_batch(X: np.ndarray) -> np.ndarray:
        b = X.shape[0]
        losses = []
        r_np = r_c.numpy()
        with torch.no_grad():
            # Evaluate each individual's 6 tracks cleanly; chunk individuals into groups of 4 (batch=24) for speed
            for start in range(0, b, 4):
                sub = X[start : start + 4]
                sb = sub.shape[0]
                H_list, cw_list = [], []
                h1_l, c1t_l, c1b_l, r1_l, a1_l, c2t_l = [], [], [], [], [], []
                track_meta = []
                for bi in range(sb):
                    x = sub[bi]
                    ltow = float(x[13])
                    src_en = ship_en - ltow * v_ship_en
                    ez = torch.tensor(x[:4], dtype=RDTYPE)
                    cw = c_bg_z + torch.matmul(ez * eof_stds_t, eofs_z)  # (N_z,)
                    for si_loc, si_glob in enumerate(TRAIN_SNAP_IDX):
                        for ak in ("vla", "tla"):
                            arr_en = vla_en if ak == "vla" else tla_en
                            vec = arr_en - src_en[si_loc]
                            r0 = float(torch.sqrt(torch.sum(vec ** 2) + 1e-6).item())
                            h_np = np.interp(r_np, s_bathy * max(r0, 100.0), data[f"{ak}_bathy_s"][si_glob])
                            H_list.append(torch.tensor(h_np, dtype=RDTYPE))
                            cw_list.append(cw.unsqueeze(0).expand(grid_c.n_r, -1))
                            h1_l.append(float(x[4])); c1t_l.append(float(x[5])); c1b_l.append(float(x[5] + x[6]))
                            r1_l.append(float(x[7])); a1_l.append(float(x[8])); c2t_l.append(float(x[9]))
                            track_meta.append((bi, si_loc, ak, vec, r0))

                nt = len(track_meta)
                c_f, rho_f, alp_f, sponge = build_soft_layered_medium(
                    z=z_c, c_water=torch.stack(cw_list, dim=0), bathymetry_h=torch.stack(H_list, dim=0).unsqueeze(-1),
                    h_sed=torch.tensor(h1_l, dtype=RDTYPE).view(nt, 1, 1),
                    c_sed_top=torch.tensor(c1t_l, dtype=RDTYPE).view(nt, 1, 1),
                    c_sed_bot=torch.tensor(c1b_l, dtype=RDTYPE).view(nt, 1, 1),
                    rho_sed=torch.tensor(r1_l, dtype=RDTYPE).view(nt, 1, 1),
                    alpha_sed=torch.tensor(a1_l, dtype=RDTYPE).view(nt, 1, 1),
                    h_mud=800.0,
                    c_mud_top=torch.tensor(c2t_l, dtype=RDTYPE).view(nt, 1, 1),
                    c_mud_bot=torch.tensor([v + 1364.0 for v in c2t_l], dtype=RDTYPE).view(nt, 1, 1),
                    rho_mud=2.06, alpha_mud=0.06, c_base=5200.0, rho_base=2.66, alpha_base=0.02,
                    sponge_fraction=grid_c.sponge_fraction,
                )
                u_b = solver_c.forward_envelope(54.0, c_f, rho_f, alp_f, sponge)

                per_ind_losses = [[] for _ in range(sb)]
                for t_idx, (bi, si_loc, ak, vec, r0) in enumerate(track_meta):
                    x = sub[bi]
                    u_sa = vec / max(r0, 1e-6)
                    if ak == "vla":
                        tilt_rad_en = torch.tensor([float(x[10]), float(x[11])], dtype=RDTYPE) * (math.pi / 180.0)
                        app_t = torch.sum(u_sa * tilt_rad_en)
                        dz_rel = z_vla_nom - float(z_vla_nom[0].item())
                        r_m = r0 + torch.sin(app_t) * dz_rel
                        z_m = float(z_vla_nom[0].item()) + torch.cos(app_t) * dz_rel
                        R_o, l_o = R_vla[si_loc], l_vla[si_loc]
                    else:
                        th_rad = math.radians(float(x[12]))
                        az_rad = math.radians(-68.0)
                        u_cab = torch.tensor([math.sin(az_rad), math.cos(az_rad)], dtype=RDTYPE)
                        cos_rel = torch.sum(u_sa * u_cab)
                        r_m = r0 + math.sin(th_rad) * s_tla * cos_rel
                        z_m = z_tla_anch - math.cos(th_rad) * s_tla
                        R_o, l_o = R_tla[si_loc], l_tla[si_loc]
                    p = solver_c.sample_pressure_at_coords(u_b[t_idx], r_m, z_m)
                    lb, _ = bartlett_csdm_loss(p, R_o, eig_max=l_o)
                    lw = wasserstein_1d_loss(p.real ** 2 + p.imag ** 2, torch.clamp(torch.diagonal(R_o, dim1=-2, dim2=-1).real, min=1e-20), dim=-1)
                    per_ind_losses[bi].append(float(lb.item() + 1.5 * lw.item()))

                for bi in range(sb):
                    reg = 0.015 * float(np.sum(sub[bi, :4] ** 2))
                    losses.append(float(np.mean(per_ind_losses[bi]) + reg))
        return np.array(losses, dtype=np.float64)

    print("\n================ [Suite B] SWellEx-96 SAGA/GA + Powell ================", flush=True)
    res_sg = run_saga_ga(_eval_batch, bounds=bounds, x_init=x_init, pop_size=16, n_gens=10, powell_maxfev=35, seed=2026, verbose=True)
    bx = res_sg["best_x"]

    with torch.no_grad():
        sys_eval.ssp.eof_z.copy_(torch.tensor(bx[:4], dtype=RDTYPE))
        sys_eval.ssp.range_dependent = False
        sys_eval.geo.set_range_dependent(False)
        for ig, nm in enumerate(["h_sed", "c_sed_top", "dc_sed", "rho_sed", "alpha_sed", "c_mud_top"]):
            idx = sys_eval.geo.learnable_names.index(nm)
            lo_v, hi_v = float(sys_eval.geo.lo_t[idx]), float(sys_eval.geo.hi_t[idx])
            mid, half = 0.5 * (lo_v + hi_v), 0.5 * (hi_v - lo_v)
            sys_eval.geo.u_global[idx] = float(math.atanh(max(-0.995, min(0.995, (float(bx[4 + ig]) - mid) / half))))
        sys_eval.mismatch.vla_tilt_en.copy_(torch.tensor([float(bx[10]), float(bx[11])], dtype=RDTYPE))
        tla_mid, tla_half = 47.5, 22.5
        sys_eval.mismatch.tla_tilt_u.data.fill_(math.atanh(max(-0.99, min(0.99, (float(bx[12]) - tla_mid) / tla_half))))
        sys_eval.l_tow_u.data.fill_(math.atanh(max(-0.99, min(0.99, (float(bx[13]) - 90.0) / 130.0))))

    return _evaluate_swellex_system("saga_ga", sys_eval, data, res_sg["elapsed_s"], res_sg["n_forward_evals"])


def run_swellex_pinn(data: Dict[str, np.ndarray]) -> Dict[str, object]:
    """Pure PINN weak-PDE baseline on real SWellEx-96 VLA+TLA (nominal init tilt=36 deg, L_tow=40 m)."""
    sys_eval = SWellExJointSystem(data, r_max_grid=4500.0, arrays=("vla", "tla"), dtype=RDTYPE)
    sys_eval.ssp.range_dependent = False
    sys_eval.geo.set_range_dependent(False)

    freqs_tr = data["freqs"][TRAIN_FREQ_IDX]
    s_bathy = np.linspace(0.0, 1.0, 101)
    # Build smooth mean along-track SWellEx bathymetry profile for single 2D PINN domain r in [0, 4500]
    h_mean_prof = np.mean([data["vla_bathy_s"][si] for si in TRAIN_SNAP_IDX] + [data["tla_bathy_s"][si] for si in TRAIN_SNAP_IDX], axis=0)
    r_b_ref = s_bathy * 4500.0
    r_b_t = torch.tensor(r_b_ref, dtype=RDTYPE)
    h_b_t = torch.tensor(h_mean_prof, dtype=RDTYPE)

    def _bathy_fn(rq: torch.Tensor) -> torch.Tensor:
        r_c = torch.clamp(rq, min=0.0, max=4500.0)
        idx_hi = torch.clamp(torch.searchsorted(r_b_t, r_c, right=False), min=1, max=r_b_t.numel() - 1)
        idx_lo = idx_hi - 1
        w = (r_c - r_b_t[idx_lo]) / torch.clamp(r_b_t[idx_hi] - r_b_t[idx_lo], min=1e-6)
        return h_b_t[idx_lo] + w * (h_b_t[idx_hi] - h_b_t[idx_lo])

    # Pre-compute nominal perturbed VLA and TLA element coords across the 3 training snapshots
    ship_en = torch.tensor(data["ship_en"][TRAIN_SNAP_IDX], dtype=RDTYPE)
    v_ship_en = torch.tensor(data["v_ship_en"][TRAIN_SNAP_IDX], dtype=RDTYPE)
    with torch.no_grad():
        src_en = ship_en - sys_eval.l_tow() * v_ship_en  # (S, 2)
        z_vla_nom = torch.tensor(data["vla_depths"], dtype=RDTYPE)
        vla_en = torch.tensor(data["vla_en"], dtype=RDTYPE)
        v_vla = vla_en.unsqueeze(0) - src_en
        r0_vla = torch.sqrt(torch.sum(v_vla ** 2, dim=-1) + 1e-6)
        r_vla_sm, z_vla_sm = sys_eval.mismatch.vla_coords(r0_vla, z_vla_nom, float(z_vla_nom[0].item()), v_vla / r0_vla.unsqueeze(-1))

        s_tla = torch.tensor(data["tla_s_along"], dtype=RDTYPE)
        tla_en = torch.tensor(data["tla_en"], dtype=RDTYPE)
        v_tla = tla_en.unsqueeze(0) - src_en
        r0_tla = torch.sqrt(torch.sum(v_tla ** 2, dim=-1) + 1e-6)
        r_tla_sm, z_tla_sm = sys_eval.mismatch.tla_coords(r0_tla, s_tla, float(data["tla_depths"][0]), -68.0, v_tla / r0_tla.unsqueeze(-1))

    R_vla = torch.tensor(data["vla_csdms"][np.ix_(TRAIN_FREQ_IDX, TRAIN_SNAP_IDX)], dtype=CDTYPE)
    R_tla = torch.tensor(data["tla_csdms"][np.ix_(TRAIN_FREQ_IDX, TRAIN_SNAP_IDX)], dtype=CDTYPE)
    lam_vla = torch.tensor(data["vla_eig_max"][np.ix_(TRAIN_FREQ_IDX, TRAIN_SNAP_IDX)], dtype=RDTYPE)
    lam_tla = torch.tensor(data["tla_eig_max"][np.ix_(TRAIN_FREQ_IDX, TRAIN_SNAP_IDX)], dtype=RDTYPE)

    receivers = [
        {"r_recv": r_vla_sm, "z_recv": z_vla_sm, "r_obs": R_vla, "eig_max": lam_vla},
        {"r_recv": r_tla_sm, "z_recv": z_tla_sm, "r_obs": R_tla, "eig_max": lam_tla},
    ]

    print("\n================ [Suite B] SWellEx-96 Pure PINN Baseline ================", flush=True)
    res_pinn = run_pinn_inversion(
        ssp_model=sys_eval.ssp, geo_model=sys_eval.geo, bathy_fn=_bathy_fn,
        freqs_hz=freqs_tr.tolist(), z_s=54.0, r_max=4500.0, z_max=360.0,
        receivers=receivers, n_iters=600, n_col=1024, lr=2.5e-3,
        sponge_fraction=0.22, priors=PhysicsPriors(w_eof=0.25, w_hamilton=0.20, w_geo_prior=0.02),
        seed=2026, verbose=True,
    )
    return _evaluate_swellex_system(
        "pinn", sys_eval, data, res_pinn["elapsed_s"], res_pinn["n_forward_evals"],
        pde_residual_rms=res_pinn["pde_residual_rms"], pde_residual_rel=res_pinn["pde_residual_rel"],
    )


def run_swellex_ad_pe(data: Dict[str, np.ndarray]) -> Dict[str, object]:
    """Unregularized deterministic AD-PE directly on all 9 train tones with grid SSP and fixed tilts."""
    all_freqs = data["freqs"]
    grid_fine = WaveguideGrid(dz=1.5, dr=25.0, z_max=360.0, r_max=4500.0, sponge_fraction=0.22)
    z_fine = grid_fine.z_coords(torch.device("cpu"), RDTYPE)
    solver_tr = DiffPESolver(all_freqs[TRAIN_FREQ_IDX], z_fine, dr=grid_fine.dr, n_steps=grid_fine.n_r, c0=1500.0, n_pade=4, theta_rot=0.05, checkpoint_chunk=300, dtype=CDTYPE)

    sys_eval = SWellExJointSystem(data, r_max_grid=4500.0, arrays=("vla", "tla"), dtype=RDTYPE)
    ssp_grid = UnconstrainedSSPGrid(torch.tensor(data["z_eof"], dtype=RDTYPE), torch.tensor(data["c_bg"], dtype=RDTYPE), r_max=4500.0, z_max_water=216.5, n_rc=5, n_zc=12, dtype=RDTYPE)
    sys_eval.ssp = ssp_grid
    sys_eval.geo.set_range_dependent(True)
    # Fix nuisances at perturbed initial state (no mismatch decoupling)
    for p in list(sys_eval.mismatch.parameters()) + [sys_eval.l_tow_u, sys_eval.z_s_u]:
        p.requires_grad_(False)

    def _eval_ad():
        res = _eval_arrays(sys_eval, data, ["vla", "tla"], TRAIN_SNAP_IDX, TRAIN_FREQ_IDX, grid_fine, solver_tr)
        l_bart = torch.mean(torch.stack([torch.mean(torch.stack(v["bart"])) for v in res["per_array"].values()]))
        return l_bart, 1.0 - float(l_bart.detach().item())

    print("\n================ [Suite B] SWellEx-96 Unregularized AD-PE ================", flush=True)
    res_ad = run_ad_pe_baseline(ssp_grid, sys_eval.geo, _eval_ad, n_iters=28, lr=0.03, verbose=True)
    return _evaluate_swellex_system("ad_pe", sys_eval, data, res_ad["elapsed_s"], res_ad["n_forward_evals"])


def generate_swellex_bench_figure(summary: Dict[str, object], data: Dict[str, np.ndarray], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2))

    # Panel A: SWellEx-96 Water-Column SSP vs Held-out Station 5 i9605.prn
    ax = axes[0]
    z_e = np.array(summary["diff_pe"]["z_eval"])
    ax.plot(summary["prior"]["c_inv"], z_e, "--", color="gray", lw=1.6, label=f"Prior (RMSE={summary['prior']['ssp_rmse_ms']:.2f})")
    ax.plot(summary["prior"]["c_truth"], z_e, "k-", lw=2.3, label="Held-out Truth (i9605)")
    for mk, lbl, col in [
        ("saga_ga", "SAGA/GA", "#ff7f0e"),
        ("pinn", "Pure PINN", "#9467bd"),
        ("ad_pe", "AD-PE", "#d62728"),
        ("diff_pe", "Diff-PE (Ours)", "#1f77b4"),
    ]:
        ax.plot(summary[mk]["c_inv"], z_e, "-", color=col, lw=1.9, label=f"{lbl} ({summary[mk]['ssp_rmse_ms']:.2f})")
    ax.fill_betweenx(
        z_e, summary["diff_pe"]["uq"]["ssp_ci_low"], summary["diff_pe"]["uq"]["ssp_ci_high"],
        color="#1f77b4", alpha=0.18, label=f"Diff-PE 95% HPD ({summary['diff_pe']['uq']['ssp_95_coverage']*100:.0f}%)"
    )
    ax.invert_yaxis()
    ax.set_xlabel("Sound Speed (m/s)"); ax.set_ylabel("Depth (m)")
    ax.set_title("SWellEx-96 Water-Column SSP Recovery")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=7.3, loc="lower right")

    # Panel B: Geoacoustic & TLA Tilt Normalized to Official Truth
    ax = axes[1]
    p_keys = ["h_sed", "c_sed_top", "rho_sed", "alpha_sed", "c_mud_top", "tla_tilt_deg"]
    truths = [SWELLEX_GEO_TRUTH["h_sed"], SWELLEX_GEO_TRUTH["c_sed_top"], SWELLEX_GEO_TRUTH["rho_sed"], SWELLEX_GEO_TRUTH["alpha_sed"], SWELLEX_GEO_TRUTH["c_mud_top"], 43.5]
    p_lbls = ["h1\n(m)", "c1_top\n(m/s)", "rho1\n(g/cc)", "alpha1\n(dB/kmHz)", "c2_top\n(m/s)", "TLA tilt\n(deg)"]
    yp = np.arange(len(p_keys))
    for mk, lbl, col, off in [
        ("saga_ga", "SAGA/GA", "#ff7f0e", -0.25),
        ("pinn", "Pure PINN", "#9467bd", -0.08),
        ("ad_pe", "AD-PE", "#d62728", 0.08),
        ("diff_pe", "Diff-PE (95% HPD)", "#1f77b4", 0.25),
    ]:
        ms, elo, ehi = [], [], []
        for k, tr in zip(p_keys, truths):
            if mk == "diff_pe" and k in summary["diff_pe"]["uq"]["posterior"]:
                p = summary["diff_pe"]["uq"]["posterior"][k]
                ms.append(p["mean"] / tr)
                elo.append((p["mean"] - p["ci_low"]) / tr)
                ehi.append((p["ci_high"] - p["mean"]) / tr)
            else:
                val = summary[mk]["tla_tilt_deg"] if k == "tla_tilt_deg" else summary[mk]["geo_map"][k]
                ms.append(val / tr); elo.append(0.0); ehi.append(0.0)
        ax.errorbar(ms, yp + off, xerr=[elo, ehi], fmt="o", color=col, capsize=2.5, ms=4.5, label=lbl)
    ax.axvline(1.0, color="k", ls="--", lw=1.2, label="Official Truth = 1.0")
    ax.set_yticks(yp); ax.set_yticklabels(p_lbls)
    ax.set_xlabel("Estimate / Official Truth")
    ax.set_title("Geoacoustic & TLA Tilt Recovery")
    ax.grid(True, axis="x", alpha=0.3); ax.legend(fontsize=7.3)

    # Panel C: Bartlett Generalization Across All 5 Methods
    ax = axes[2]
    cats = ["Train\n(VLA+TLA)", "Leave-Freq-Out\n(148-388 Hz)", "Leave-Range-Out\n(Blind Snaps)", "Cross-Array\n(Blind HLA)"]
    xc = np.arange(len(cats))
    wm = 0.16
    for idx_m, (mk, lbl, col) in enumerate([
        ("prior", "Prior", "#b0b0b0"),
        ("saga_ga", "SAGA/GA", "#ff7f0e"),
        ("pinn", "Pure PINN", "#9467bd"),
        ("ad_pe", "AD-PE", "#d62728"),
        ("diff_pe", "Diff-PE (Ours)", "#1f77b4"),
    ]):
        m = summary[mk]
        vals = [
            m["bartlett_train"]["overall"],
            m["bartlett_leave_freq_out"]["overall"],
            m["bartlett_leave_range_out"]["overall"],
            m["bartlett_cross_array_hla"]["overall"],
        ]
        ax.bar(xc + (idx_m - 2) * wm, vals, width=wm, color=col, edgecolor="k", lw=0.4, label=lbl)
    ax.set_xticks(xc); ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylim(0.0, 0.90)
    ax.set_ylabel("Mean Normalized Bartlett Power")
    ax.set_title("Real SWellEx-96 Cross-Paradigm Generalization")
    ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=7.5)

    plt.tight_layout()
    fig.savefig(out_dir / "swellex96_baselines_comparison.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 Suite B: SWellEx-96 VLA+TLA Baseline Comparisons")
    parser.add_argument("--method", nargs="+", default=["all"], choices=["saga_ga", "pinn", "ad_pe", "finalize", "all"])
    args = parser.parse_args()
    sel = set(args.method)
    if "all" in sel:
        sel = {"saga_ga", "pinn", "ad_pe", "finalize"}

    data = dict(np.load(REPO_ROOT / "data" / "processed" / "swellex96_s5_multiarray.npz"))
    out_dir = REPO_ROOT / "results" / "stage2"
    out_dir.mkdir(parents=True, exist_ok=True)

    def _part(k: str) -> Path:
        return out_dir / f"swellex_bench_part_{k}.json"

    def _save(k: str, obj: Dict) -> None:
        with open(_part(k), "w") as f:
            json.dump(obj, f, indent=2)

    def _load(k: str) -> Dict:
        with open(_part(k), "r") as f:
            return json.load(f)

    if "saga_ga" in sel:
        _save("saga_ga", run_swellex_saga(data))
        print("-> Saved swellex_bench_part_saga_ga.json", flush=True)
    if "pinn" in sel:
        _save("pinn", run_swellex_pinn(data))
        print("-> Saved swellex_bench_part_pinn.json", flush=True)
    if "ad_pe" in sel:
        _save("ad_pe", run_swellex_ad_pe(data))
        print("-> Saved swellex_bench_part_ad_pe.json", flush=True)

    if "finalize" in sel:
        # Load verified Stage 1 Prior & Diff-PE VLA+TLA results directly (zero redundant compute)
        with open(REPO_ROOT / "results" / "stage1" / "swellex96_metrics.json", "r") as f:
            s1 = json.load(f)
        vt = s1["vla_tla"]
        pb = s1["prior_baseline"]
        # Recompute Prior SSP profile cleanly from un-inverted bg profile
        z_eval = np.array(vt["z_eval"])
        prior_entry = {
            "method": "prior",
            "elapsed_s": 0.0,
            "n_forward_evals": 1,
            "pde_residual_rms": 0.0,
            "ssp_rmse_ms": float(vt["ssp_prior_rmse_ms"]),
            "z_eval": vt["z_eval"],
            "c_inv": vt["c_prior"],
            "c_truth": vt["c_truth"],
            "geo_map": {"h_sed": 16.5, "c_sed_top": 1620.0, "dc_sed": 25.0, "rho_sed": 1.90, "alpha_sed": 0.32, "c_mud_top": 1960.0},
            "tla_tilt_deg": 36.0,
            "l_tow_m": 40.0,
            "bartlett_train": {"overall": pb["vla_tla"]["train"]},
            "bartlett_leave_freq_out": {"overall": pb["vla_tla"]["lfo"]},
            "bartlett_leave_range_out": {"overall": pb["vla_tla"]["lro"]},
            "bartlett_cross_array_hla": {"overall": pb["hla_cross"]},
        }
        diff_entry = dict(vt)
        diff_entry["method"] = "diff_pe"
        diff_entry["pde_residual_rms"] = 0.0
        # Add Hamilton residual for Diff-PE MAP
        rho_ham_d = float(hamilton_density_from_vp(torch.tensor(vt["geo_map"]["c_sed_top"])).item())
        diff_entry["hamilton_residual"] = float(abs(vt["geo_map"]["rho_sed"] - rho_ham_d))

        summary = {
            "prior": prior_entry,
            "saga_ga": _load("saga_ga"),
            "pinn": _load("pinn"),
            "ad_pe": _load("ad_pe"),
            "diff_pe": diff_entry,
        }
        with open(out_dir / "swellex96_bench_metrics.json", "w") as f:
            json.dump(summary, f, indent=2)
        generate_swellex_bench_figure(summary, data, out_dir)
        print("\n=== SUITE B: REAL SWELLEX-96 (VLA+TLA) BASELINE SUMMARY ===")
        for mk in ["prior", "saga_ga", "pinn", "ad_pe", "diff_pe"]:
            m = summary[mk]
            b_tr = m["bartlett_train"]["overall"]
            b_lfo = m["bartlett_leave_freq_out"]["overall"]
            b_lro = m["bartlett_leave_range_out"]["overall"]
            b_hla = m["bartlett_cross_array_hla"]["overall"]
            print(
                f"  {mk:8s} | SSP={m['ssp_rmse_ms']:.3f} | TLA={m['tla_tilt_deg']:.2f}deg | "
                f"h1={m['geo_map']['h_sed']:.2f} c1={m['geo_map']['c_sed_top']:.1f} rho1={m['geo_map']['rho_sed']:.3f} | "
                f"Train/LFO/LRO/HLA=({b_tr:.3f}/{b_lfo:.3f}/{b_lro:.3f}/{b_hla:.3f}) | PDE_res={m['pde_residual_rms']:.2e}"
            )


if __name__ == "__main__":
    main()
