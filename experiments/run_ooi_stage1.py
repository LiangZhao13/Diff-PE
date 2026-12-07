"""Stage 1 Sea-Trial Validation: OOI Oregon Shelf (80 m) & Slope Base (2900 m).

Validates Diff-PE + physics-regularized INR + per-ship nuisance + Bayesian UQ on
uncontrolled ships of opportunity (NOAA AIS + OOI HYDBBA106/102 hydrophones +
ETOPO2022 bathymetry + held-out OOI CTD casts).

Evaluates:
  1. Strict Blind Cross-Ship Generalization: invert environment on ~60% of isolated
     transits, blind-predict relative TL curves (RMSE dB & Pearson r) on held-out
     ships (both with fixed nominal z_s and 1D profiled ship draft z_s_test).
  2. Held-out CTD SSP Reconstruction & 95% HPD Coverage (vs Sept 12-17 OOI CTDs).
  3. Cascadia 2-layer geoacoustic inversion + SVGD posterior predictive TL uncertainty.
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
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from diff_pe.inference import (
    ContinuationStage,
    MultiFreqContinuationOptimizer,
    SVGDSampler,
    summarize_posterior,
)
from diff_pe.losses import profile_likelihood_tl_loss
from diff_pe.models import (
    GeoacousticFieldINR,
    PhysicsPriors,
    PhysicsRegularizedSSP,
    SparseLowRankResidual,
    StructuredArrayMismatch,
)
from diff_pe.solver import DiffPESolver, WaveguideGrid, build_soft_layered_medium


RDTYPE = torch.float32
CDTYPE = torch.complex64


def _weighted_pearson_r(tl_mod: np.ndarray, rl_obs: np.ndarray, sl_hat: np.ndarray, w: np.ndarray) -> float:
    """Compute weighted Pearson r between predicted RL (SL_hat - TL_mod) and RL_obs across active bins."""
    mask = (w > 0) & np.isfinite(rl_obs) & np.isfinite(tl_mod)
    if np.sum(mask) < 6:
        return 0.0
    pred_rl = (sl_hat - tl_mod)[mask]
    obs_rl = rl_obs[mask]
    ww = w[mask]
    w_sum = np.sum(ww)
    mx = np.sum(ww * pred_rl) / w_sum
    my = np.sum(ww * obs_rl) / w_sum
    dx = pred_rl - mx
    dy = obs_rl - my
    den = math.sqrt(max(float(np.sum(ww * dx * dx) * np.sum(ww * dy * dy)), 1e-18))
    return float(np.sum(ww * dx * dy) / den)


def _profile_sl(tl_fk: np.ndarray, rl_fk: np.ndarray, w_fk: np.ndarray) -> np.ndarray:
    """Analytically profile unknown ship source level SL(f) over valid bins of shape (F, K_sub)."""
    w_sum = np.sum(w_fk, axis=-1, keepdims=True)
    num = np.sum(w_fk * (rl_fk + tl_fk), axis=-1, keepdims=True)
    return np.where(w_sum > 0.0, num / np.maximum(w_sum, 1e-12), 0.0)


def _ship_metrics_breakdown(
    tl_fk: np.ndarray,
    rl_fk: np.ndarray,
    sl_f1: np.ndarray,
    w_fk: np.ndarray,
    freqs_hz: Sequence[float],
) -> Dict[str, object]:
    """Compute overall RMSE, MAE, weighted Pearson r, bin count, and per-frequency metrics."""
    mask = (w_fk > 0) & np.isfinite(rl_fk) & np.isfinite(tl_fk)
    n_bins = int(np.sum(mask))
    if n_bins == 0:
        return {"rmse_db": float("nan"), "mae_db": float("nan"), "pearson_r": 0.0, "n_bins": 0, "per_freq": []}
    diff = (sl_f1 - tl_fk) - rl_fk
    ww = np.where(mask, w_fk, 0.0)
    w_tot = max(float(np.sum(ww)), 1e-12)
    rmse_db = math.sqrt(float(np.sum(ww * diff * diff) / w_tot))
    mae_db = float(np.sum(ww * np.abs(diff)) / w_tot)
    pearson_r = _weighted_pearson_r(tl_fk, rl_fk, sl_f1, ww)

    per_freq = []
    for fi, fv in enumerate(freqs_hz):
        mf = mask[fi]
        nf = int(np.sum(mf))
        if nf < 2:
            continue
        wf = ww[fi]
        wf_tot = max(float(np.sum(wf)), 1e-12)
        df = diff[fi]
        rmse_f = math.sqrt(float(np.sum(wf * df * df) / wf_tot))
        mae_f = float(np.sum(wf * np.abs(df)) / wf_tot)
        r_f = _weighted_pearson_r(tl_fk[fi : fi + 1], rl_fk[fi : fi + 1], sl_f1[fi : fi + 1], wf[None, :])
        per_freq.append({
            "freq_hz": float(fv),
            "rmse_db": rmse_f,
            "mae_db": mae_f,
            "pearson_r": r_f,
            "n_bins": nf,
        })
    return {
        "rmse_db": rmse_db,
        "mae_db": mae_db,
        "pearson_r": pearson_r,
        "n_bins": n_bins,
        "per_freq": per_freq,
    }


class OOISiteSystem(nn.Module):
    """Joint SSP + 2-layer Cascadia geoacoustic + per-ship nuisance + Phase-2 residual."""

    def __init__(
        self,
        data: Dict[str, np.ndarray],
        station_key: str,
        r_max_grid: float,
        n_train_ships: int,
        dtype: torch.dtype = RDTYPE,
    ) -> None:
        super().__init__()
        self.station_key = station_key
        self.dtype = dtype

        if station_key == "shelf":
            z_max_water = 82.0
            max_res_ms = 2.0
            geo_spec = {
                "h_sed": (18.0, 3.0, 50.0, True),
                "c_sed_top": (1680.0, 1480.0, 1850.0, True),
                "dc_sed": (25.0, 0.0, 80.0, True),
                "rho_sed": (1.92, 1.35, 2.25, True),
                "alpha_sed": (0.35, 0.02, 0.85, True),
                "c_base": (1950.0, 1700.0, 2600.0, True),
                "rho_base": (2.10, 1.80, 2.45, False),
                "alpha_base": (0.15, 0.02, 0.50, False),
            }
            z_s_init, z_s_bounds, dr_max = 5.5, (2.0, 10.0), 150.0
        else:
            z_max_water = 2910.0
            max_res_ms = 0.12
            geo_spec = {
                "h_sed": (45.0, 10.0, 140.0, True),
                "c_sed_top": (1660.0, 1490.0, 1800.0, True),
                "dc_sed": (40.0, 0.0, 120.0, True),
                "rho_sed": (1.85, 1.35, 2.20, True),
                "alpha_sed": (0.25, 0.01, 0.65, True),
                "c_base": (2200.0, 1750.0, 3500.0, True),
                "rho_base": (2.25, 1.90, 2.70, False),
                "alpha_base": (0.10, 0.01, 0.40, False),
            }
            z_s_init, z_s_bounds, dr_max = 7.0, (3.5, 12.0), 200.0

        self.z_s_init = z_s_init
        self.z_s_bounds = z_s_bounds

        self.ssp = PhysicsRegularizedSSP(
            z_eof=torch.tensor(data["z_eof"], dtype=dtype),
            c_bg=torch.tensor(data["c_bg"], dtype=dtype),
            eof_basis=torch.tensor(data["eof_basis"], dtype=dtype),
            eof_stds=torch.tensor(data["eof_stds"], dtype=dtype),
            r_max=r_max_grid,
            z_max_water=z_max_water,
            range_dependent=True,
            n_range_modes=2,
            use_neural_residual=True,
            max_res_ms=max_res_ms,
            dtype=dtype,
        )
        self.geo = GeoacousticFieldINR(
            spec=geo_spec,
            r_max=r_max_grid,
            range_dependent=True,
            n_range_modes=2,
            dtype=dtype,
        )
        self.mismatch = StructuredArrayMismatch(
            learn_vla_tilt=False,
            learn_tla_tilt=False,
            n_ships=n_train_ships,
            z_s_init=z_s_init,
            z_s_bounds=z_s_bounds,
            dr_ship_max=dr_max,
            dtype=dtype,
        )

        n_f = len(data["freqs"])
        k_max = int(data["r_samples"].shape[1])
        self.train_residuals = nn.ModuleList(
            [SparseLowRankResidual(n_f, k_max, rank=2, complex_output=False, dtype=dtype) for _ in range(n_train_ships)]
        )


def _split_ships(n_ships: int) -> Tuple[List[int], List[int]]:
    """Deterministic interleaved split (~60% train, ~40% blind test) keeping top SNR ships in both."""
    n_test = max(2, min(n_ships - 2, int(round(0.4 * n_ships))))
    # Pick odd ranks first (rank 1, 3, 5, ...) so #0 (best) is train and #1 (2nd best) is blind test
    cand = list(range(1, n_ships, 2)) + list(range(2, n_ships, 2))
    test_idx = sorted(cand[:n_test])
    test_set = set(test_idx)
    train_idx = [i for i in range(n_ships) if i not in test_set]
    return train_idx, test_idx


def _eval_ships(
    sys_mod: OOISiteSystem,
    data: Dict[str, np.ndarray],
    ship_indices: Sequence[int],
    freq_indices: Sequence[int],
    grid: WaveguideGrid,
    solver: DiffPESolver,
    z_hyd: float,
    h_bathy_grid: torch.Tensor,
    is_train: bool = True,
    z_s_override: Optional[torch.Tensor] = None,
    w_w1: float = 2.0,
    w_grad: float = 0.5,
) -> Dict[str, object]:
    """Batched forward PE across ships using acoustic reciprocity (source at z_hyd, receiver at z_s,i)."""
    device = torch.device("cpu")
    rdtype = sys_mod.dtype
    z = grid.z_coords(device, rdtype)
    r_steps = grid.r_coords(device, rdtype)[:-1]
    n_r = grid.n_r
    n_b = len(ship_indices)

    c_w_2d, ssp_aux = sys_mod.ssp(r_steps, z)       # (n_r, n_z)
    g_r = sys_mod.geo.forward_range(r_steps)        # each (n_r,)

    H_batch = h_bathy_grid[list(ship_indices)]      # (B, n_r)
    c_w_batch = c_w_2d.unsqueeze(0).expand(n_b, -1, -1)
    c_f, rho_f, alp_f, sponge = build_soft_layered_medium(
        z=z,
        c_water=c_w_batch,
        bathymetry_h=H_batch.unsqueeze(-1),
        h_sed=g_r["h_sed"].view(1, n_r, 1),
        c_sed_top=g_r["c_sed_top"].view(1, n_r, 1),
        c_sed_bot=(g_r["c_sed_top"] + g_r["dc_sed"]).view(1, n_r, 1),
        rho_sed=g_r["rho_sed"].view(1, n_r, 1),
        alpha_sed=g_r["alpha_sed"].view(1, n_r, 1),
        c_base=g_r["c_base"].view(1, n_r, 1),
        rho_base=g_r["rho_base"].view(1, n_r, 1),
        alpha_base=g_r["alpha_base"].view(1, n_r, 1),
        sponge_fraction=grid.sponge_fraction,
    )

    u_batch = solver.forward_envelope(z_hyd, c_f, rho_f, alp_f, sponge)  # (B, F_sub, n_r, n_z)

    r_raw = torch.tensor(data["r_samples"][ship_indices], dtype=rdtype)  # (B, K)
    rl_obs = torch.tensor(data["rl_obs"][np.ix_(ship_indices, freq_indices)], dtype=rdtype)  # (B, F_sub, K)
    w_obs = torch.tensor(data["weights"][np.ix_(ship_indices, freq_indices)], dtype=rdtype)  # (B, F_sub, K)

    if is_train:
        z_s_all, dr_all = sys_mod.mismatch.ship_nuisances()
        z_q = z_s_all.unsqueeze(-1).expand_as(r_raw)
        r_q = torch.clamp(r_raw + dr_all.unsqueeze(-1), min=grid.dr, max=grid.r_max - 1.0)
    else:
        if z_s_override is None:
            z_s_val = torch.full((n_b,), sys_mod.z_s_init, dtype=rdtype)
        else:
            z_s_val = z_s_override.to(dtype=rdtype).reshape(n_b)
        z_q = z_s_val.unsqueeze(-1).expand_as(r_raw)
        r_q = torch.clamp(r_raw, min=grid.dr, max=grid.r_max - 1.0)

    p_sub = solver.sample_pressure_at_coords(u_batch, r_q, z_q)  # (B, F_sub, K)
    tl_mod = -20.0 * torch.log10(torch.abs(p_sub) + 1e-12)

    if is_train:
        res_adds = []
        for local_i, rm in enumerate(sys_mod.train_residuals):
            if rm.enabled:
                res_adds.append(rm()[freq_indices, : tl_mod.shape[-1]])
            else:
                res_adds.append(torch.zeros_like(tl_mod[local_i]))
        tl_mod = tl_mod + torch.stack(res_adds, dim=0)

    loss_data, sl_hat, rmse_db = profile_likelihood_tl_loss(
        tl_mod, rl_obs, weights=w_obs, w_huber=1.0, w_w1=w_w1, w_grad=w_grad, huber_delta=3.0
    )
    return {
        "loss_data": loss_data,
        "sl_hat": sl_hat,
        "rmse_db": rmse_db,
        "tl_mod": tl_mod,
        "rl_obs": rl_obs,
        "w_obs": w_obs,
        "ssp_aux": ssp_aux,
    }


def run_ooi_station(
    station_key: str,
    npz_path: Path,
    run_uq: bool = True,
    ablation: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """Run Stage 1 inversion, blind cross-ship TL test, and SVGD UQ for Shelf or Slope."""
    t_start = time.time()
    torch.manual_seed(2026)
    np.random.seed(2026)
    ab = dict(ablation) if ablation is not None else {}
    data = dict(np.load(npz_path, allow_pickle=False))
    freqs = data["freqs"]
    n_ships = int(data["r_samples"].shape[0])
    train_idx, test_idx = _split_ships(n_ships)
    ship_names = [str(s) for s in data["ship_names"]] if "ship_names" in data else [str(m) for m in data["mmsis"]]

    z_hyd = float(data["station_depth_m"]) - (1.5 if station_key == "shelf" else 4.0)
    max_ship_r = float(np.max(data["r_samples"]))
    if station_key == "shelf":
        r_max_grid = min(max_ship_r + 300.0, 9500.0)
        grid = WaveguideGrid(dz=1.0, dr=25.0, z_max=220.0, r_max=r_max_grid, sponge_fraction=0.25)
        chunk_sz = 400
        n_pade_low, n_pade_hi = 4, 4
        n_iters_cfg = (14, 12, 12, 6)
    else:
        r_max_grid = min(max_ship_r + 400.0, 15000.0)
        grid = WaveguideGrid(dz=4.0, dr=60.0, z_max=3400.0, r_max=r_max_grid, sponge_fraction=0.14)
        chunk_sz = 300
        n_pade_low, n_pade_hi = 4, 4
        n_iters_cfg = (10, 9, 9, 5)

    z = grid.z_coords(torch.device("cpu"), RDTYPE)
    r_steps_np = grid.r_coords(torch.device("cpu"), RDTYPE)[:-1].numpy()
    h_bathy_grid = torch.stack(
        [
            torch.tensor(np.interp(r_steps_np, data["r_bathy"], data["h_bathy"][i]), dtype=RDTYPE)
            for i in range(n_ships)
        ],
        dim=0,
    )

    # Identify active frequency indices carrying usable signal across training ships
    train_w_f = np.sum(data["weights"][train_idx], axis=(0, 2))
    active_f = [fi for fi in range(len(freqs)) if train_w_f[fi] > 0.0]
    if len(active_f) < 3:
        active_f = list(range(len(freqs)))
    f_low = active_f[: max(4, len(active_f) // 2)]
    f_mid = active_f[: max(5, (3 * len(active_f)) // 4)]
    f_full = active_f

    ab_tag = f" [{ab.get('name', 'ablation')}]" if ab else ""
    print(
        f"\n================ OOI {station_key.upper()} Stage 1{ab_tag} ================\n"
        f"  Train ships ({len(train_idx)}): {[ship_names[i] for i in train_idx]}\n"
        f"  Blind test ships ({len(test_idx)}): {[ship_names[i] for i in test_idx]}\n"
        f"  Grid: dz={grid.dz}m (N_z={grid.n_z}), dr={grid.dr}m (N_r={grid.n_r}), z_hyd={z_hyd:.1f}m\n"
        f"  Active freqs ({len(f_full)}/{len(freqs)}): {freqs[f_full].tolist()} Hz",
        flush=True,
    )

    sys_mod = OOISiteSystem(data, station_key, r_max_grid=r_max_grid, n_train_ships=len(train_idx), dtype=RDTYPE)
    if station_key == "shelf":
        priors = PhysicsPriors(
            w_eof=0.25, w_eof_range=0.40, w_res_norm=1.5, w_res_smooth_r=0.30, w_res_smooth_z=0.30,
            w_hamilton=float(ab.get("w_hamilton", 0.55)), hamilton_sigma_rho=0.18, w_geo_range=0.35, w_geo_prior=0.02,
        )
    else:
        priors = PhysicsPriors(
            w_eof=0.80, w_eof_range=1.0, w_res_norm=5.0, w_res_smooth_r=0.80, w_res_smooth_z=0.80,
            w_hamilton=float(ab.get("w_hamilton", 0.55)), hamilton_sigma_rho=0.18, w_geo_range=0.45, w_geo_prior=0.02,
        )

    stage_freq_sets = {"S1_low": f_low, "S2_mid": f_mid, "S3_full": f_full, "S4_decouple": f_full}
    solvers = {
        k: DiffPESolver(
            freqs[fidx], z, dr=grid.dr, n_steps=grid.n_r, c0=1500.0,
            n_pade=(n_pade_low if k == "S1_low" else n_pade_hi),
            theta_rot=0.05, checkpoint_chunk=chunk_sz, dtype=CDTYPE,
        )
        for k, fidx in stage_freq_sets.items()
    }

    # Pre-evaluate uninverted prior baseline on train & blind test ships (zero data leakage)
    sys_mod.ssp.range_dependent = False
    sys_mod.geo.set_range_dependent(False)

    def _eval_blind_subset(
        label: str,
        optimize_zs: bool = True,
        z_s_train_mean: Optional[float] = None,
    ) -> Dict[str, object]:
        per_ship = []
        freqs_act = [float(x) for x in freqs[f_full]]
        with torch.no_grad():
            res_fix = _eval_ships(
                sys_mod, data, test_idx, f_full, grid, solvers["S3_full"], z_hyd, h_bathy_grid,
                is_train=False, z_s_override=None, w_w1=5.0, w_grad=0.03,
            )
            tl_tm = sl_tm = None
            if z_s_train_mean is not None:
                res_tm = _eval_ships(
                    sys_mod, data, test_idx, f_full, grid, solvers["S3_full"], z_hyd, h_bathy_grid,
                    is_train=False, z_s_override=torch.full((len(test_idx),), float(z_s_train_mean)),
                    w_w1=5.0, w_grad=0.03,
                )
                tl_tm = res_tm["tl_mod"].numpy()
                sl_tm = res_tm["sl_hat"].numpy()

        tl_fix = res_fix["tl_mod"].numpy()
        rl_fix = res_fix["rl_obs"].numpy()
        w_fix = res_fix["w_obs"].numpy()
        sl_fix = res_fix["sl_hat"].numpy()

        # Pre-compute split index (median active range bin) for causal half-track z_s adaptation per ship
        split_cols = []
        for bi in range(len(test_idx)):
            v_cols = np.where(np.sum(w_fix[bi], axis=0) > 0.0)[0]
            k_mid = int(v_cols[max(1, len(v_cols) // 2)]) if len(v_cols) >= 4 else (w_fix.shape[-1] // 2)
            split_cols.append(k_mid)

        # 1D scalar z_s scan (env held strictly fixed!) returning BOTH full-track and causal half-track metrics
        zs_prof_vals = np.full(len(test_idx), sys_mod.z_s_init)
        zs_half_vals = np.full(len(test_idx), sys_mod.z_s_init)
        best_half_fit_rmse = np.full(len(test_idx), float("inf"))
        tl_cand_cache: List[Tuple[float, np.ndarray, np.ndarray]] = []
        if optimize_zs:
            cand_zs = np.linspace(sys_mod.z_s_bounds[0], sys_mod.z_s_bounds[1], 7)
            best_rmse = np.full(len(test_idx), float("inf"))
            for zs_c in cand_zs:
                with torch.no_grad():
                    res_c = _eval_ships(
                        sys_mod, data, test_idx, f_full, grid, solvers["S3_full"], z_hyd, h_bathy_grid,
                        is_train=False, z_s_override=torch.full((len(test_idx),), float(zs_c)),
                        w_w1=5.0, w_grad=0.03,
                    )
                t_c = res_c["tl_mod"].numpy()
                s_c = res_c["sl_hat"].numpy()
                tl_cand_cache.append((float(zs_c), t_c, s_c))
                for bi in range(len(test_idx)):
                    diff = (s_c[bi] - t_c[bi]) - rl_fix[bi]
                    rm_b = math.sqrt(float(np.sum(w_fix[bi] * diff * diff) / max(np.sum(w_fix[bi]), 1e-8)))
                    if rm_b < best_rmse[bi]:
                        best_rmse[bi] = rm_b
                        zs_prof_vals[bi] = float(zs_c)

                    k_sp = split_cols[bi]
                    w_h1 = w_fix[bi, :, :k_sp]
                    rl_h1 = rl_fix[bi, :, :k_sp]
                    tl_h1 = t_c[bi, :, :k_sp]
                    sl_h1 = _profile_sl(tl_h1, rl_h1, w_h1)
                    d_h1 = (sl_h1 - tl_h1) - rl_h1
                    rm_h1 = math.sqrt(float(np.sum(w_h1 * d_h1 * d_h1) / max(np.sum(w_h1), 1e-8)))
                    if rm_h1 < best_half_fit_rmse[bi]:
                        best_half_fit_rmse[bi] = rm_h1
                        zs_half_vals[bi] = float(zs_c)

            tl_pr = np.zeros_like(tl_fix)
            sl_pr = np.zeros_like(sl_fix)
            tl_half_full = np.zeros_like(tl_fix)
            for bi in range(len(test_idx)):
                idx_full = min(range(len(tl_cand_cache)), key=lambda ii: abs(tl_cand_cache[ii][0] - zs_prof_vals[bi]))
                idx_half = min(range(len(tl_cand_cache)), key=lambda ii: abs(tl_cand_cache[ii][0] - zs_half_vals[bi]))
                tl_pr[bi] = tl_cand_cache[idx_full][1][bi]
                sl_pr[bi] = tl_cand_cache[idx_full][2][bi]
                tl_half_full[bi] = tl_cand_cache[idx_half][1][bi]
        else:
            tl_pr, sl_pr = tl_fix, sl_fix
            tl_half_full = tl_fix

        rmses_fix, maes_fix, corrs_fix = [], [], []
        rmses_pr, maes_pr, corrs_pr = [], [], []
        rmses_tm, rmses_half_eval, maes_half_eval, corrs_half_eval = [], [], [], []
        rmses_fix_half_eval = []

        for bi, s_glob in enumerate(test_idx):
            m_fix = _ship_metrics_breakdown(tl_fix[bi], rl_fix[bi], sl_fix[bi], w_fix[bi], freqs_act)
            m_pr = _ship_metrics_breakdown(tl_pr[bi], rl_fix[bi], sl_pr[bi], w_fix[bi], freqs_act)
            rmses_fix.append(m_fix["rmse_db"]); maes_fix.append(m_fix["mae_db"]); corrs_fix.append(m_fix["pearson_r"])
            rmses_pr.append(m_pr["rmse_db"]); maes_pr.append(m_pr["mae_db"]); corrs_pr.append(m_pr["pearson_r"])

            m_tm = None
            if tl_tm is not None and sl_tm is not None:
                m_tm = _ship_metrics_breakdown(tl_tm[bi], rl_fix[bi], sl_tm[bi], w_fix[bi], freqs_act)
                rmses_tm.append(m_tm["rmse_db"])

            # Causal half-track out-of-sample evaluation (k >= split_cols[bi])
            k_sp = split_cols[bi]
            w_e = w_fix[bi, :, k_sp:]
            rl_e = rl_fix[bi, :, k_sp:]
            tl_he = tl_half_full[bi, :, k_sp:]
            sl_he = _profile_sl(tl_he, rl_e, w_e)
            m_half_eval = _ship_metrics_breakdown(tl_he, rl_e, sl_he, w_e, freqs_act)
            tl_fe = tl_fix[bi, :, k_sp:]
            sl_fe = _profile_sl(tl_fe, rl_e, w_e)
            m_fix_half = _ship_metrics_breakdown(tl_fe, rl_e, sl_fe, w_e, freqs_act)
            rmses_half_eval.append(m_half_eval["rmse_db"])
            maes_half_eval.append(m_half_eval["mae_db"])
            corrs_half_eval.append(m_half_eval["pearson_r"])
            rmses_fix_half_eval.append(m_fix_half["rmse_db"])

            entry = {
                "ship_idx": int(s_glob),
                "mmsi": int(data["mmsis"][s_glob]),
                "name": ship_names[s_glob],
                "cpa_m": float(np.min(data["r_samples"][s_glob][data["r_samples"][s_glob] > 0])),
                "z_s_nominal_m": float(sys_mod.z_s_init),
                "rmse_fixed_zs_db": float(m_fix["rmse_db"]),
                "mae_fixed_zs_db": float(m_fix["mae_db"]),
                "pearson_r_fixed_zs": float(m_fix["pearson_r"]),
                "n_bins": int(m_fix["n_bins"]),
                "per_freq_fixed_zs": m_fix["per_freq"],
                "z_s_profiled_m": float(zs_prof_vals[bi]),
                "rmse_profiled_zs_db": float(m_pr["rmse_db"]),
                "mae_profiled_zs_db": float(m_pr["mae_db"]),
                "pearson_r_profiled_zs": float(m_pr["pearson_r"]),
                "per_freq_profiled_zs": m_pr["per_freq"],
                "half_track_adapted": {
                    "split_col": int(k_sp),
                    "z_s_fit_first_half_m": float(zs_half_vals[bi]),
                    "fit_half_rmse_db": float(best_half_fit_rmse[bi]),
                    "eval_half_rmse_db": float(m_half_eval["rmse_db"]),
                    "eval_half_mae_db": float(m_half_eval["mae_db"]),
                    "eval_half_pearson_r": float(m_half_eval["pearson_r"]),
                    "eval_half_n_bins": int(m_half_eval["n_bins"]),
                    "matched_fixed_nom_eval_half_rmse_db": float(m_fix_half["rmse_db"]),
                },
            }
            if m_tm is not None:
                entry["fixed_train_mean_zs"] = {
                    "z_s_m": float(z_s_train_mean),
                    "rmse_db": float(m_tm["rmse_db"]),
                    "mae_db": float(m_tm["mae_db"]),
                    "pearson_r": float(m_tm["pearson_r"]),
                }
            per_ship.append(entry)

        out_sub: Dict[str, object] = {
            "label": label,
            "mean_rmse_fixed_zs_db": float(np.mean(rmses_fix)),
            "mean_mae_fixed_zs_db": float(np.mean(maes_fix)),
            "mean_pearson_r_fixed_zs": float(np.mean(corrs_fix)),
            "mean_rmse_profiled_zs_db": float(np.mean(rmses_pr)),
            "mean_mae_profiled_zs_db": float(np.mean(maes_pr)),
            "mean_pearson_r_profiled_zs": float(np.mean(corrs_pr)),
            "mean_rmse_half_track_eval_db": float(np.mean(rmses_half_eval)),
            "mean_mae_half_track_eval_db": float(np.mean(maes_half_eval)),
            "mean_pearson_r_half_track_eval": float(np.mean(corrs_half_eval)),
            "mean_rmse_fixed_nom_half_eval_db": float(np.mean(rmses_fix_half_eval)),
            "per_ship": per_ship,
            "tl_first_blind": tl_pr[0].tolist(),
            "sl_first_blind": sl_pr[0].tolist(),
            "tl_first_blind_fixed": tl_fix[0].tolist(),
            "sl_first_blind_fixed": sl_fix[0].tolist(),
        }
        if rmses_tm:
            out_sub["z_s_train_mean_m"] = float(z_s_train_mean)
            out_sub["mean_rmse_train_mean_zs_db"] = float(np.mean(rmses_tm))
        return out_sub

    blind_prior = _eval_blind_subset("Prior Climatology", optimize_zs=True, z_s_train_mean=None)
    print(
        f"  Prior Blind Test ({len(test_idx)} ships): "
        f"RMSE_fixed={blind_prior['mean_rmse_fixed_zs_db']:.3f} dB (r={blind_prior['mean_pearson_r_fixed_zs']:.3f}) | "
        f"RMSE_half={blind_prior['mean_rmse_half_track_eval_db']:.3f} dB | "
        f"RMSE_fit={blind_prior['mean_rmse_profiled_zs_db']:.3f} dB (r={blind_prior['mean_pearson_r_profiled_zs']:.3f})",
        flush=True,
    )

    def _on_stage(stage: ContinuationStage) -> None:
        for rm in sys_mod.train_residuals:
            rm.set_enabled(stage.enable_residual, init_scale=0.35)
        sys_mod.ssp.range_dependent = stage.enable_range_dep
        sys_mod.geo.set_range_dependent(stage.enable_range_dep)

    def _eval_step(stage: ContinuationStage):
        fidx = list(stage.freq_indices)
        out = _eval_ships(
            sys_mod, data, train_idx, fidx, grid, solvers[stage.name], z_hyd, h_bathy_grid,
            is_train=True, w_w1=stage.w_w1, w_grad=stage.w_env,
        )
        l_prior, _ = priors(sys_mod.ssp, sys_mod.geo, out["ssp_aux"])
        l_mis = sys_mod.mismatch.prior_loss()
        l_res = sum(rm.reg_loss(w_nuc=0.008, w_l1=0.01) for rm in sys_mod.train_residuals)
        total = out["loss_data"] + 0.25 * l_prior + 0.25 * l_mis + l_res
        return total, {
            "tl_rmse": float(out["rmse_db"].item()),
            "l_data": float(out["loss_data"].detach().item()),
        }

    use_w1_grad = bool(ab.get("use_w1_grad", True))
    enable_residual_s4 = bool(ab.get("enable_residual_s4", True))
    single_stage_no_scan = bool(ab.get("single_stage_no_scan", False))

    n1, n2, n3, n4 = n_iters_cfg
    lr1, lr2, lr3, lr4 = (0.05, 0.03, 0.02, 0.015) if station_key == "shelf" else (0.025, 0.018, 0.015, 0.012)
    if single_stage_no_scan:
        stages = [
            ContinuationStage(
                "S3_full", f_full, n_iters=sum(n_iters_cfg), lr=0.03,
                w_w1=(5.0 if use_w1_grad else 0.0), w_env=(0.03 if use_w1_grad else 0.0), w_coh=1.0,
                enable_residual=False, enable_range_dep=True,
            ),
        ]
    else:
        stages = [
            ContinuationStage("S1_low", f_low, n_iters=n1, lr=lr1, w_w1=(12.0 if use_w1_grad else 0.0), w_env=(0.03 if use_w1_grad else 0.0), w_coh=1.0, enable_residual=False, enable_range_dep=False),
            ContinuationStage("S2_mid", f_mid, n_iters=n2, lr=lr2, w_w1=(8.0 if use_w1_grad else 0.0), w_env=(0.03 if use_w1_grad else 0.0), w_coh=1.0, enable_residual=False, enable_range_dep=True),
            ContinuationStage("S3_full", f_full, n_iters=n3, lr=lr3, w_w1=(5.0 if use_w1_grad else 0.0), w_env=(0.03 if use_w1_grad else 0.0), w_coh=1.0, enable_residual=False, enable_range_dep=True),
            ContinuationStage("S4_decouple", f_full, n_iters=n4, lr=lr4, w_w1=(4.0 if use_w1_grad else 0.0), w_env=(0.025 if use_w1_grad else 0.0), w_coh=1.0, enable_residual=enable_residual_s4, enable_range_dep=True),
        ]

    _on_stage(stages[0])
    if not single_stage_no_scan:
        cand_e1 = [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5]
        best_e1, best_e1_obj = 0.0, float("inf")
        with torch.no_grad():
            for e1 in cand_e1:
                sys_mod.ssp.eof_z.zero_()
                sys_mod.ssp.eof_z[0] = e1
                o_scan = _eval_ships(
                    sys_mod, data, train_idx, f_full, grid, solvers["S3_full"], z_hyd, h_bathy_grid,
                    is_train=True, w_w1=(6.0 if use_w1_grad else 0.0), w_grad=(0.03 if use_w1_grad else 0.0),
                )
                obj = float(o_scan["loss_data"].item()) + 0.25 * priors.w_eof * 0.5 * (e1 ** 2)
                if obj < best_e1_obj:
                    best_e1_obj = obj
                    best_e1 = e1
        with torch.no_grad():
            sys_mod.ssp.eof_z.zero_()
            sys_mod.ssp.eof_z[0] = best_e1
        print(f"  Coarse EOF1 basin scan -> eof1_init={best_e1:+.2f} (obj={best_e1_obj:.3f})", flush=True)

        c1_idx = sys_mod.geo.learnable_names.index("c_sed_top")
        c1_lo = float(sys_mod.geo.lo_t[c1_idx].item())
        c1_hi = float(sys_mod.geo.hi_t[c1_idx].item())
        c1_mid = 0.5 * (c1_lo + c1_hi)
        c1_half = 0.5 * (c1_hi - c1_lo)
        u_c1_init = float(sys_mod.geo.u_init[c1_idx].item())
        cand_c1 = np.linspace(c1_lo + 0.06 * (c1_hi - c1_lo), c1_hi - 0.30 * (c1_hi - c1_lo), 6)
        best_c1, best_c1_u, best_c1_obj = c1_mid + c1_half * math.tanh(u_c1_init), u_c1_init, float("inf")
        with torch.no_grad():
            for c1_v in cand_c1:
                u_v = math.atanh(max(-0.99, min(0.99, (float(c1_v) - c1_mid) / c1_half)))
                sys_mod.geo.u_global[c1_idx] = u_v
                o_scan = _eval_ships(
                    sys_mod, data, train_idx, f_full, grid, solvers["S3_full"], z_hyd, h_bathy_grid,
                    is_train=True, w_w1=(5.0 if use_w1_grad else 0.0), w_grad=(0.03 if use_w1_grad else 0.0),
                )
                obj = float(o_scan["loss_data"].item()) + 0.25 * priors.w_geo_prior * 0.5 * ((u_v - u_c1_init) ** 2)
                if obj < best_c1_obj:
                    best_c1_obj = obj
                    best_c1 = float(c1_v)
                    best_c1_u = u_v
            sys_mod.geo.u_global[c1_idx] = best_c1_u
        print(f"  Coarse c_sed_top basin scan -> c1_init={best_c1:.1f} m/s (obj={best_c1_obj:.3f})", flush=True)

    opt = MultiFreqContinuationOptimizer(
        params_fn=lambda: list(sys_mod.parameters()),
        eval_step_fn=_eval_step,
        on_stage_start=_on_stage,
    )
    history = opt.run(stages, verbose=True)

    # Record residual magnitude before disabling for blind generalization
    with torch.no_grad():
        res_abs = [float(torch.sqrt(torch.mean(rm()[f_full] ** 2)).item()) for rm in sys_mod.train_residuals]
        train_eval_res = _eval_ships(sys_mod, data, train_idx, f_full, grid, solvers["S3_full"], z_hyd, h_bathy_grid, is_train=True)

    for rm in sys_mod.train_residuals:
        rm.set_enabled(False)

    with torch.no_grad():
        train_eval_clean = _eval_ships(sys_mod, data, train_idx, f_full, grid, solvers["S3_full"], z_hyd, h_bathy_grid, is_train=True)
        zs_train, dr_train = sys_mod.mismatch.ship_nuisances()
        g_map = {k: float(v.item()) for k, v in sys_mod.geo.forward_global().items()}

    blind_inv = _eval_blind_subset(
        "Diff-PE Inverted", optimize_zs=True, z_s_train_mean=float(zs_train.mean().item())
    )
    print(
        f"  Diff-PE Blind Test ({len(test_idx)} ships): "
        f"RMSE_fixed={blind_inv['mean_rmse_fixed_zs_db']:.3f} dB (r={blind_inv['mean_pearson_r_fixed_zs']:.3f}) | "
        f"RMSE_half={blind_inv['mean_rmse_half_track_eval_db']:.3f} dB | "
        f"RMSE_prof={blind_inv['mean_rmse_profiled_zs_db']:.3f} dB (r={blind_inv['mean_pearson_r_profiled_zs']:.3f})",
        flush=True,
    )

    # Evaluate SSP reconstruction vs held-out Sept 12-17 OOI CTD truth
    z_eof_np = data["z_eof"]
    if station_key == "shelf":
        z_mask = (z_eof_np >= 5.0) & (z_eof_np <= 76.0)
    else:
        z_mask = (z_eof_np >= 5.0) & (z_eof_np <= 2890.0)
    z_eval_t = torch.tensor(z_eof_np[z_mask], dtype=RDTYPE)
    c_truth = data["c_truth"][z_mask]
    c_prior = data["c_bg"][z_mask]
    with torch.no_grad():
        c_inv = sys_mod.ssp.profile_at_range(0.5 * r_max_grid, z_eval_t).numpy()
    ssp_rmse = float(np.sqrt(np.mean((c_inv - c_truth) ** 2)))
    ssp_prior_rmse = float(np.sqrt(np.mean((c_prior - c_truth) ** 2)))

    upper_metrics = None
    if station_key == "slope":
        m_up = z_eof_np[z_mask] <= 250.0
        upper_metrics = {
            "upper250_ssp_rmse_ms": float(np.sqrt(np.mean((c_inv[m_up] - c_truth[m_up]) ** 2))),
            "upper250_prior_rmse_ms": float(np.sqrt(np.mean((c_prior[m_up] - c_truth[m_up]) ** 2))),
        }

    if run_uq:
        # Gradient-accelerated SVGD Bayesian UQ on [eof_z, geo.u_global]
        n_p_uq = 10
        n_it_uq = 8 if station_key == "shelf" else 6
        print(f"  Running SVGD Bayesian UQ ({n_p_uq} particles x {n_it_uq} iters)...", flush=True)
        f_uq = f_low[:3] if station_key == "slope" else f_low[: min(4, len(f_low))]
        if station_key == "shelf":
            grid_uq = WaveguideGrid(dz=1.25, dr=30.0, z_max=220.0, r_max=r_max_grid, sponge_fraction=0.25)
            chunk_uq = 400
        else:
            grid_uq = WaveguideGrid(dz=5.0, dr=75.0, z_max=3400.0, r_max=r_max_grid, sponge_fraction=0.14)
            chunk_uq = 250
        z_uq = grid_uq.z_coords(torch.device("cpu"), RDTYPE)
        r_uq_np = grid_uq.r_coords(torch.device("cpu"), RDTYPE)[:-1].numpy()
        h_bathy_uq = torch.stack(
            [
                torch.tensor(np.interp(r_uq_np, data["r_bathy"], data["h_bathy"][i]), dtype=RDTYPE)
                for i in range(n_ships)
            ],
            dim=0,
        )
        solver_uq = DiffPESolver(
            freqs[f_uq], z_uq, dr=grid_uq.dr, n_steps=grid_uq.n_r, c0=1500.0,
            n_pade=(4 if station_key == "slope" else 3), theta_rot=0.05, checkpoint_chunk=chunk_uq, dtype=CDTYPE,
        )

        uq_params = [sys_mod.ssp.eof_z, sys_mod.geo.u_global]
        theta_map = torch.cat([p.detach().reshape(-1) for p in uq_params])
        dim = theta_map.numel()
        scales = torch.tensor([1.0] * sys_mod.ssp.n_eof + [0.40] * len(sys_mod.geo.learnable_names), dtype=RDTYPE)

        def _assign_uq(vec: torch.Tensor) -> None:
            off = 0
            for p in uq_params:
                n = p.numel()
                p.data.copy_(vec[off : off + n].view_as(p))
                off += n

        priors_uq = PhysicsPriors(
            w_eof=1.0, w_eof_range=0.5, w_res_norm=1.5, w_hamilton=0.55,
            hamilton_sigma_rho=0.18, w_geo_range=0.35, w_geo_prior=0.05,
        )

        def _lp_and_grad(vec: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            v = vec.detach().requires_grad_(True)
            eof_v = v[: sys_mod.ssp.n_eof]
            geo_v = v[sys_mod.ssp.n_eof :]
            orig = (sys_mod.ssp.eof_z, sys_mod.geo.u_global)
            del sys_mod.ssp._parameters["eof_z"]
            del sys_mod.geo._parameters["u_global"]
            sys_mod.ssp.eof_z = eof_v
            sys_mod.geo.u_global = geo_v
            try:
                out = _eval_ships(
                    sys_mod, data, train_idx, f_uq, grid_uq, solver_uq, z_hyd, h_bathy_uq,
                    is_train=True, w_w1=6.0, w_grad=0.03,
                )
                l_prior, _ = priors_uq(sys_mod.ssp, sys_mod.geo, out["ssp_aux"])
                eff_n = 1.2 * len(train_idx) * len(f_uq)
                nll = eff_n * (out["loss_data"] / 4.0) + 1.0 * l_prior
                g = torch.autograd.grad(nll, v)[0]
            finally:
                sys_mod.ssp.eof_z = orig[0]
                sys_mod.geo.u_global = orig[1]
            return -nll.detach(), -g.detach()

        sampler = SVGDSampler(_lp_and_grad, dim=dim, scales=scales, dtype=RDTYPE)
        particles, svgd_info = sampler.sample(theta_map, n_particles=n_p_uq, n_iters=n_it_uq, init_std=0.75, lr=0.12, verbose=True)
        _assign_uq(theta_map)

        # Decode physical posterior particles & blind test TL posterior predictive ensemble!
        phys_samples = []
        ssp_samples = []
        tl_post_samples = []
        blind0 = test_idx[0]
        zs0_t = torch.tensor([blind_inv["per_ship"][0]["z_s_profiled_m"]], dtype=RDTYPE)
        with torch.no_grad():
            for p_vec in particles:
                _assign_uq(p_vec)
                gg = sys_mod.geo.forward_global()
                phys_samples.append([
                    float(gg["h_sed"].item()),
                    float(gg["c_sed_top"].item()),
                    float((gg["c_sed_top"] + gg["dc_sed"]).item()),
                    float(gg["rho_sed"].item()),
                    float(gg["alpha_sed"].item()),
                    float(gg["c_base"].item()),
                ])
                ssp_samples.append(sys_mod.ssp.profile_at_range(0.5 * r_max_grid, z_eval_t).numpy())
                pred_b = _eval_ships(
                    sys_mod, data, [blind0], f_full, grid, solvers["S3_full"], z_hyd, h_bathy_grid,
                    is_train=False, z_s_override=zs0_t,
                )
                # Store SL_hat - TL_mod directly aligned with RL_obs
                rl_pred = (pred_b["sl_hat"][0] - pred_b["tl_mod"][0]).numpy()
                tl_post_samples.append(rl_pred)
            _assign_uq(theta_map)

        phys_arr = np.asarray(phys_samples)
        ssp_arr = np.asarray(ssp_samples)
        tl_arr = np.asarray(tl_post_samples)  # (M, F_full, K)
        p_names = ["h_sed", "c_sed_top", "c_sed_bot", "rho_sed", "alpha_sed", "c_base"]
        p_sum = summarize_posterior(phys_arr, hpd_prob=0.95)
        ssp_sum = summarize_posterior(ssp_arr, hpd_prob=0.95)
        tl_sum = summarize_posterior(tl_arr, hpd_prob=0.95)

        uq_dict = {
            "svgd_info": svgd_info,
            "posterior": {
                nm: {
                    "mean": float(p_sum["mean"][i]),
                    "std": float(p_sum["std"][i]),
                    "ci_low": float(p_sum["ci_low"][i]),
                    "ci_high": float(p_sum["ci_high"][i]),
                }
                for i, nm in enumerate(p_names)
            },
            "ssp_mean": ssp_sum["mean"].tolist(),
            "ssp_ci_low": ssp_sum["ci_low"].tolist(),
            "ssp_ci_high": ssp_sum["ci_high"].tolist(),
            "ssp_mean_std_ms": float(np.mean(ssp_sum["std"])),
            "ssp_95_coverage": float(np.mean((c_truth >= ssp_sum["ci_low"]) & (c_truth <= ssp_sum["ci_high"]))),
            "upper1500_ssp_95_coverage": float(np.mean((c_truth[z_eof_np[z_mask] <= 1500.0] >= ssp_sum["ci_low"][z_eof_np[z_mask] <= 1500.0]) & (c_truth[z_eof_np[z_mask] <= 1500.0] <= ssp_sum["ci_high"][z_eof_np[z_mask] <= 1500.0]))) if station_key == "slope" else None,
        }
        blind0_showcase = {
            "ship_name": ship_names[blind0],
            "r_km": (data["r_samples"][blind0] / 1000.0).tolist(),
            "rl_obs": data["rl_obs"][blind0][f_full].tolist(),
            "w_obs": data["weights"][blind0][f_full].tolist(),
            "prior_pred_rl": (np.array(blind_prior["sl_first_blind_fixed"]) - np.array(blind_prior["tl_first_blind_fixed"])).tolist(),
            "prior_pred_rl_fitted": (np.array(blind_prior["sl_first_blind"]) - np.array(blind_prior["tl_first_blind"])).tolist(),
            "inv_pred_rl_mean": tl_sum["mean"].tolist(),
            "inv_pred_rl_lo": tl_sum["ci_low"].tolist(),
            "inv_pred_rl_hi": tl_sum["ci_high"].tolist(),
        }
    else:
        uq_dict = {}
        blind0_showcase = {}

    elapsed = time.time() - t_start
    return {
        "station": station_key,
        "elapsed_s": elapsed,
        "z_hyd_m": z_hyd,
        "train_ships": [ship_names[i] for i in train_idx],
        "test_ships": [ship_names[i] for i in test_idx],
        "active_freqs_hz": freqs[f_full].tolist(),
        "train_tl_rmse_clean_db": float(train_eval_clean["rmse_db"].item()),
        "train_tl_rmse_with_res_db": float(train_eval_res["rmse_db"].item()),
        "residual_rms_db": float(np.mean(res_abs)),
        "train_ship_zs_m": zs_train.tolist(),
        "train_ship_dr_m": dr_train.tolist(),
        "blind_prior": blind_prior,
        "blind_inverted": blind_inv,
        "ssp_rmse_ms": ssp_rmse,
        "ssp_prior_rmse_ms": ssp_prior_rmse,
        "upper250_metrics": upper_metrics,
        "z_eval": z_eval_t.numpy().tolist(),
        "c_inv": c_inv.tolist(),
        "c_prior": c_prior.tolist(),
        "c_truth": c_truth.tolist(),
        "geo_map": g_map,
        "uq": uq_dict,
        "blind0_showcase": blind0_showcase,
        "history_tail": history[-4:] if history else [],
    }


def plot_ooi_figures(res_shelf: Dict, res_slope: Dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # Figure 1: 2x2 Environmental Inversion + UQ + Blind Cross-Ship Summary
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.0))

    # Panel A: Shelf SSP
    ax = axes[0, 0]
    z_sh = np.array(res_shelf["z_eval"])
    ax.plot(res_shelf["c_prior"], z_sh, "--", color="gray", lw=1.8, label=f"CTD Prior (RMSE={res_shelf['ssp_prior_rmse_ms']:.2f} m/s)")
    ax.plot(res_shelf["c_truth"], z_sh, "k-", lw=2.3, label="Held-out OOI CTD Truth")
    ax.plot(res_shelf["c_inv"], z_sh, "-", color="#1f77b4", lw=2.2, label=f"Diff-PE Inv (RMSE={res_shelf['ssp_rmse_ms']:.2f} m/s)")
    ax.fill_betweenx(
        z_sh, res_shelf["uq"]["ssp_ci_low"], res_shelf["uq"]["ssp_ci_high"],
        color="#1f77b4", alpha=0.22, label=f"95% SVGD HPD (cov={res_shelf['uq']['ssp_95_coverage']*100:.0f}%)",
    )
    ax.invert_yaxis()
    ax.set_xlabel("Sound Speed (m/s)")
    ax.set_ylabel("Depth (m)")
    ax.set_title("Oregon Shelf (80 m) Water-Column SSP")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel B: Slope SSP (upper 300 m inset clarity -> or full 2900 m with clear scale)
    ax = axes[0, 1]
    z_sl = np.array(res_slope["z_eval"])
    ax.plot(res_slope["c_prior"], z_sl, "--", color="gray", lw=1.8, label=f"CTD Prior (RMSE={res_slope['ssp_prior_rmse_ms']:.2f} m/s)")
    ax.plot(res_slope["c_truth"], z_sl, "k-", lw=2.3, label="Held-out OOI CTD Truth")
    ax.plot(res_slope["c_inv"], z_sl, "-", color="#2ca02c", lw=2.2, label=f"Diff-PE Inv (RMSE={res_slope['ssp_rmse_ms']:.2f} m/s)")
    ax.fill_betweenx(
        z_sl, res_slope["uq"]["ssp_ci_low"], res_slope["uq"]["ssp_ci_high"],
        color="#2ca02c", alpha=0.22, label=f"95% SVGD HPD (cov={res_slope['uq']['ssp_95_coverage']*100:.0f}%)",
    )
    ax.invert_yaxis()
    ax.set_xlabel("Sound Speed (m/s)")
    ax.set_ylabel("Depth (m)")
    ax.set_title("Oregon Slope Base (2900 m) Full-Depth SSP")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel C: Geoacoustic Parameter Posteriors (Normalized to Prior Init = 1.0)
    ax = axes[1, 0]
    g_keys = ["h_sed", "c_sed_top", "rho_sed", "alpha_sed", "c_base"]
    g_lbls = ["h1 (m)", "c1_top (m/s)", "rho1 (g/cc)", "alpha1", "c_base (m/s)"]
    prior_sh = {"h_sed": 18.0, "c_sed_top": 1680.0, "rho_sed": 1.92, "alpha_sed": 0.35, "c_base": 1950.0}
    prior_sl = {"h_sed": 45.0, "c_sed_top": 1660.0, "rho_sed": 1.85, "alpha_sed": 0.25, "c_base": 2200.0}
    yp = np.arange(len(g_keys))
    for lbl, r_d, pr_d, col, off in [
        ("Shelf (80 m)", res_shelf, prior_sh, "#1f77b4", -0.15),
        ("Slope (2900 m)", res_slope, prior_sl, "#2ca02c", 0.15),
    ]:
        ms, lo, hi = [], [], []
        for k in g_keys:
            p = r_d["uq"]["posterior"][k]
            ref = pr_d[k]
            ms.append(p["mean"] / ref)
            lo.append((p["mean"] - p["ci_low"]) / ref)
            hi.append((p["ci_high"] - p["mean"]) / ref)
        ax.errorbar(ms, yp + off, xerr=[lo, hi], fmt="o", color=col, capsize=3, ms=5, label=lbl)
    ax.axvline(1.0, color="gray", ls="--", lw=1.2, label="Perturbed Prior Init = 1.0")
    ax.set_yticks(yp)
    ax.set_yticklabels(g_lbls)
    ax.set_xlabel("Posterior Mean / Perturbed Prior")
    ax.set_title("Inverted Cascadia Geoacoustic Posteriors (95% HPD)")
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend(fontsize=8)

    # Panel D: Apples-to-Apples Blind Cross-Ship TL Generalization (Prior vs Diff-PE, Fixed z_s vs Fitted z_s)
    ax = axes[1, 1]
    sites = ["Oregon Shelf (80 m)\nBlind Ships", "Oregon Slope (2900 m)\nBlind Ships"]
    x = np.arange(len(sites))
    w = 0.19
    v_pfix = [res_shelf["blind_prior"]["mean_rmse_fixed_zs_db"], res_slope["blind_prior"]["mean_rmse_fixed_zs_db"]]
    v_dfix = [res_shelf["blind_inverted"]["mean_rmse_fixed_zs_db"], res_slope["blind_inverted"]["mean_rmse_fixed_zs_db"]]
    v_pfit = [res_shelf["blind_prior"]["mean_rmse_profiled_zs_db"], res_slope["blind_prior"]["mean_rmse_profiled_zs_db"]]
    v_dfit = [res_shelf["blind_inverted"]["mean_rmse_profiled_zs_db"], res_slope["blind_inverted"]["mean_rmse_profiled_zs_db"]]
    bars = [
        (-1.5 * w, v_pfix, "#d0d0d0", "Prior (Fixed Nom. z_s)"),
        (-0.5 * w, v_dfix, "#ff7f0e", "Diff-PE (Fixed Nom. z_s)"),
        (0.5 * w, v_pfit, "#888888", "Prior (Fitted Target z_s)"),
        (1.5 * w, v_dfit, "#1f77b4", "Diff-PE (Fitted Target z_s)"),
    ]
    for off, vals, col_b, lbl_b in bars:
        ax.bar(x + off, vals, width=w, color=col_b, edgecolor="k", lw=0.5, label=lbl_b)
        for xi, val in zip(x, vals):
            ax.text(xi + off, val + 0.08, f"{val:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(sites)
    ax.set_ylabel("Blind Cross-Ship Relative TL RMSE (dB)")
    ax.set_title("Blind Ship TL: Zero-Shot Fixed vs Target-Fitted z_s")
    ax.set_ylim(0.0, max(v_pfix) + 1.2)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=7.3, ncol=2)

    plt.tight_layout()
    fig.savefig(out_dir / "ooi_shelf_slope_inversion.png", dpi=180)
    plt.close(fig)

    # Figure 2: Blind Cross-Ship TL Range Curves + 95% SVGD Posterior Predictive Band
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8))
    for row_i, (tag, res_d, col) in enumerate([
        ("Oregon Shelf (80 m)", res_shelf, "#1f77b4"),
        ("Oregon Slope (2900 m)", res_slope, "#2ca02c"),
    ]):
        sh = res_d["blind0_showcase"]
        r_km = np.array(sh["r_km"])
        rl_o = np.array(sh["rl_obs"])
        w_o = np.array(sh["w_obs"])
        rl_p = np.array(sh["prior_pred_rl"])
        rl_m = np.array(sh["inv_pred_rl_mean"])
        rl_lo = np.array(sh["inv_pred_rl_lo"])
        rl_hi = np.array(sh["inv_pred_rl_hi"])
        freqs_hz = np.array(res_d["active_freqs_hz"])

        # Pick 2 highest-weight active frequencies for clean panels
        f_weights = np.sum(w_o, axis=-1)
        top_fi = np.argsort(f_weights)[::-1][:2]
        for col_i, fi in enumerate(top_fi):
            ax = axes[row_i, col_i]
            valid = (r_km > 0) & (w_o[fi] > 0)
            ax.plot(r_km[valid], rl_o[fi, valid], "ko", ms=3.5, alpha=0.75, label="Obs. Ship RL (OOI + AIS)")
            ax.plot(r_km[valid], rl_p[fi, valid], "--", color="gray", lw=1.6, label="Prior Climatology (Fixed z_s)")
            ax.plot(r_km[valid], rl_m[fi, valid], "-", color=col, lw=2.0, label="Diff-PE Posterior Mean (Fit z_s)")
            ax.fill_between(r_km[valid], rl_lo[fi, valid], rl_hi[fi, valid], color=col, alpha=0.22, label="95% Post. Pred. Band")
            ax.set_xlabel("Source-Hydrophone Range (km)")
            ax.set_ylabel("Received Level (dB rel.)")
            ax.set_title(f"{tag} | Blind Ship: {sh['ship_name']} @ {freqs_hz[fi]:.0f} Hz")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(out_dir / "ooi_cross_ship_tl.png", dpi=180)
    plt.close(fig)

    # Figure 3: Per-Ship Breakdown (Zero-Shot Fixed vs Half-Track Causal vs Full-Fit) & Per-Frequency RMSE
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.5))
    ax = axes[0]
    ship_labels = []
    p_fix_s, d_fix_s, p_half_s, d_half_s, p_full_s, d_full_s = [], [], [], [], [], []
    for st_tag, r_st in [("Shelf", res_shelf), ("Slope", res_slope)]:
        for ps_p, ps_d in zip(r_st["blind_prior"]["per_ship"], r_st["blind_inverted"]["per_ship"]):
            short_nm = ps_d["name"].replace("ROBERT GORDON ", "R.G. ")
            ship_labels.append(f"{short_nm}\n({st_tag})")
            p_fix_s.append(ps_p["rmse_fixed_zs_db"])
            d_fix_s.append(ps_d["rmse_fixed_zs_db"])
            p_half_s.append(ps_p["half_track_adapted"]["eval_half_rmse_db"])
            d_half_s.append(ps_d["half_track_adapted"]["eval_half_rmse_db"])
            p_full_s.append(ps_p["rmse_profiled_zs_db"])
            d_full_s.append(ps_d["rmse_profiled_zs_db"])

    xs = np.arange(len(ship_labels))
    bw = 0.13
    series = [
        (-2.5 * bw, p_fix_s, "#d9d9d9", "Prior Fixed z_s"),
        (-1.5 * bw, d_fix_s, "#ff7f0e", "Diff-PE Fixed z_s"),
        (-0.5 * bw, p_half_s, "#a6a6a6", "Prior Half-Track z_s"),
        (0.5 * bw, d_half_s, "#2ca02c", "Diff-PE Half-Track z_s"),
        (1.5 * bw, p_full_s, "#6b6b6b", "Prior Full-Fit z_s"),
        (2.5 * bw, d_full_s, "#1f77b4", "Diff-PE Full-Fit z_s"),
    ]
    for off, vals, col_s, lbl_s in series:
        ax.bar(xs + off, vals, width=bw, color=col_s, edgecolor="k", lw=0.35, label=lbl_s)
    ax.axvline(1.5, color="k", ls=":", lw=1.0, alpha=0.6)
    ax.set_xticks(xs)
    ax.set_xticklabels(ship_labels, fontsize=8.5)
    ax.set_ylabel("Relative TL RMSE (dB)")
    ax.set_title("Per-Ship Blind Generalization: Fixed vs Adapted z_s")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=7.2, ncol=2, loc="upper right")

    ax = axes[1]
    for st_tag, r_st, ls_st, m_st in [("Shelf", res_shelf, "-", "o"), ("Slope", res_slope, "--", "s")]:
        for mode_key, lbl_mode, col_mode in [
            ("per_freq_fixed_zs", "Fixed z_s", None),
            ("per_freq_profiled_zs", "Fitted z_s", None),
        ]:
            for src_key, src_lbl, base_col in [
                ("blind_prior", "Prior", "#808080" if mode_key == "per_freq_fixed_zs" else "#404040"),
                ("blind_inverted", "Diff-PE", "#ff7f0e" if mode_key == "per_freq_fixed_zs" else "#1f77b4"),
            ]:
                freq_acc: Dict[float, List[float]] = {}
                for ps in r_st[src_key]["per_ship"]:
                    for item in ps[mode_key]:
                        freq_acc.setdefault(float(item["freq_hz"]), []).append(float(item["rmse_db"]))
                fs = sorted(freq_acc.keys())
                ys = [float(np.mean(freq_acc[f])) for f in fs]
                ax.plot(fs, ys, linestyle=ls_st, marker=m_st, color=base_col, ms=4.2, lw=1.7, label=f"{st_tag} {src_lbl} ({lbl_mode})")
    ax.set_xscale("log")
    ax.set_xticks([40, 50, 63, 80, 100, 125, 160, 200, 240])
    ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.tick_params(axis="x", which="minor", bottom=False)
    ax.set_ylim(1.7, 10.2)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Mean Blind-Ship TL RMSE (dB)")
    ax.set_title("Per-Frequency Blind TL RMSE Across Held-Out Ships")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=6.8, ncol=2, loc="upper right")

    plt.tight_layout()
    fig.savefig(out_dir / "ooi_blind_per_ship_breakdown.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="OOI Oregon Shelf & Slope Base Stage 1 Inversion & UQ")
    parser.add_argument(
        "--station",
        nargs="+",
        default=["all"],
        choices=["shelf", "slope", "finalize", "all"],
        help="Subset of stations/actions to run cleanly.",
    )
    args = parser.parse_args()
    sel = set(args.station)
    if "all" in sel:
        sel = {"shelf", "slope", "finalize"}

    proc_dir = REPO_ROOT / "data" / "processed"
    out_dir = REPO_ROOT / "results" / "stage1"
    out_dir.mkdir(parents=True, exist_ok=True)

    def _part_path(name: str) -> Path:
        return out_dir / f"ooi_part_{name}.json"

    def _save_part(name: str, obj: Dict) -> None:
        with open(_part_path(name), "w") as f:
            json.dump(obj, f, indent=2)

    def _load_part(name: str) -> Dict:
        with open(_part_path(name), "r") as f:
            return json.load(f)

    if "shelf" in sel:
        res_shelf = run_ooi_station("shelf", proc_dir / "ooi_shelf.npz")
        _save_part("shelf", res_shelf)
        print(f"  -> Saved {_part_path('shelf').name} (elapsed={res_shelf['elapsed_s']:.1f}s)", flush=True)

    if "slope" in sel:
        res_slope = run_ooi_station("slope", proc_dir / "ooi_slope.npz")
        _save_part("slope", res_slope)
        print(f"  -> Saved {_part_path('slope').name} (elapsed={res_slope['elapsed_s']:.1f}s)", flush=True)

    if "finalize" in sel:
        res_shelf = _load_part("shelf")
        res_slope = _load_part("slope")
        summary = {"shelf": res_shelf, "slope": res_slope}
        with open(out_dir / "ooi_metrics.json", "w") as f:
            json.dump(summary, f, indent=2)

        plot_ooi_figures(res_shelf, res_slope, out_dir)
        print("\n=== OOI STAGE 1 SUMMARY ===", flush=True)
        for tag, r in [("SHELF (80m)", res_shelf), ("SLOPE (2900m)", res_slope)]:
            print(
                f"  {tag:14s}: time={r['elapsed_s']:.1f}s | SSP_RMSE={r['ssp_rmse_ms']:.3f} m/s (prior={r['ssp_prior_rmse_ms']:.3f}), "
                f"cov={r['uq']['ssp_95_coverage']*100:.0f}% | "
                f"BlindTL Prior={r['blind_prior']['mean_rmse_fixed_zs_db']:.3f} dB (r={r['blind_prior']['mean_pearson_r_fixed_zs']:.3f}) -> "
                f"DiffPE_fix={r['blind_inverted']['mean_rmse_fixed_zs_db']:.3f} dB (r={r['blind_inverted']['mean_pearson_r_fixed_zs']:.3f}) | "
                f"DiffPE_prof={r['blind_inverted']['mean_rmse_profiled_zs_db']:.3f} dB (r={r['blind_inverted']['mean_pearson_r_profiled_zs']:.3f})",
                flush=True,
            )


if __name__ == "__main__":
    main()
