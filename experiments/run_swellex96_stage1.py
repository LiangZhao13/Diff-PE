"""Stage 1 Sea-Trial Validation: SWellEx-96 Event S5 Joint 4-Array Geoacoustic-SSP Inversion & UQ.

Evaluates:
  1. Multi-array progression: VLA-only vs VLA+TLA vs VLA+TLA+HLA-N/S (accuracy vs i9605.prn &
     official 3-layer geoacoustic truth + posterior uncertainty contraction + TLA/VLA tilt recovery).
  2. Three strict blind generalization tests:
     - Leave-Freq-Out (invert 9 tones, blind-predict 4 held-out tones [148, 235, 338, 388] Hz)
     - Leave-Range-Out (invert 5 track snapshots, blind-predict 3 held-out snapshots)
     - Cross-Array (VLA+TLA inverted model blind-predicting seafloor HLA-N & HLA-S)
  3. Gradient-accelerated Bayesian UQ (SVGD + diagonal Laplace cross-check).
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

from data_pipelines.swellex96 import SWELLEX_GEO_TRUTH
from diff_pe.inference import (
    ContinuationStage,
    MultiFreqContinuationOptimizer,
    SVGDSampler,
    compute_diagonal_laplace_std,
    summarize_posterior,
)
from diff_pe.losses import bartlett_csdm_loss, envelope_correlation_loss, wasserstein_1d_loss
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

TRAIN_FREQ_IDX = [0, 1, 2, 3, 4, 5, 7, 8, 10]  # 49, 64, 79, 94, 112, 130, 166, 201, 283 Hz
TEST_FREQ_IDX = [6, 9, 11, 12]                 # 148, 235, 338, 388 Hz (Leave-Freq-Out!)
TRAIN_SNAP_IDX = [2, 5, 7]                     # t = 30, 46, 54 min (1.0 - 4.25 km, all 4 arrays)
TEST_SNAP_IDX = [3, 6, 8]                      # t = 35, 50, 61 min (Leave-Range-Out!)


class SWellExJointSystem(nn.Module):
    """Couples PhysicsRegularizedSSP, GeoacousticFieldINR, tow/array geometry mismatch, and sparse residual."""

    def __init__(
        self,
        data: Dict[str, np.ndarray],
        r_max_grid: float,
        arrays: Sequence[str] = ("vla", "tla", "hlan", "hlas"),
        dtype: torch.dtype = RDTYPE,
    ) -> None:
        super().__init__()
        self.dtype = dtype
        self.ssp = PhysicsRegularizedSSP(
            z_eof=torch.tensor(data["z_eof"], dtype=dtype),
            c_bg=torch.tensor(data["c_bg"], dtype=dtype),
            eof_basis=torch.tensor(data["eof_basis"], dtype=dtype),
            eof_stds=torch.tensor(data["eof_stds"], dtype=dtype),
            r_max=r_max_grid,
            z_max_water=216.5,
            range_dependent=True,
            n_range_modes=2,
            use_neural_residual=True,
            max_res_ms=4.5,
            dtype=dtype,
        )
        # Perturbed initializations (truth: h=23.5, c1t=1572.4, dc=20.6, rho=1.76, alp=0.20, c2t=1881)
        self.geo = GeoacousticFieldINR(
            spec={
                "h_sed": (16.5, 8.0, 45.0, True),
                "c_sed_top": (1620.0, 1490.0, 1730.0, True),
                "dc_sed": (25.0, 0.0, 60.0, True),
                "rho_sed": (1.90, 1.35, 2.25, True),
                "alpha_sed": (0.32, 0.03, 0.65, True),
                "c_mud_top": (1960.0, 1700.0, 2200.0, True),
                "h_mud": (800.0, 400.0, 1200.0, False),
                "dc_mud": (1364.0, 500.0, 2000.0, False),
                "rho_mud": (2.06, 1.8, 2.4, False),
                "alpha_mud": (0.06, 0.01, 0.2, False),
                "c_base": (5200.0, 4500.0, 5600.0, False),
                "rho_base": (2.66, 2.4, 2.9, False),
                "alpha_base": (0.02, 0.005, 0.1, False),
            },
            r_max=r_max_grid,
            range_dependent=True,
            n_range_modes=2,
            dtype=dtype,
        )
        # Perturbed TLA tilt = 36.0 deg (-7.5 deg vs surveyed 43.5 deg), wide unbiased bounds (25, 70) -> mid 47.5
        self.mismatch = StructuredArrayMismatch(
            vla_tilt_init_deg=0.0,
            tla_tilt_init_deg=36.0,
            tla_tilt_bounds_deg=(25.0, 70.0),
            learn_vla_tilt=True,
            learn_tla_tilt=("tla" in arrays),
            dtype=dtype,
        )
        # Common towed-cable layback L_tow in [-40, 220] m, init 40 m
        self.l_tow_u = nn.Parameter(torch.tensor(math.atanh((40.0 - 90.0) / 130.0), dtype=dtype))
        # Fine deep-source depth adjustment around 54 m
        self.z_s_u = nn.Parameter(torch.tensor(0.0, dtype=dtype))
        # Seafloor HLA bearing offsets (deg) + small anchor EN shifts (m)
        self.hlan_rot_deg = nn.Parameter(torch.tensor(0.0, dtype=dtype))
        self.hlas_rot_deg = nn.Parameter(torch.tensor(0.0, dtype=dtype))
        self.hlan_shift_en = nn.Parameter(torch.zeros(2, dtype=dtype))
        self.hlas_shift_en = nn.Parameter(torch.zeros(2, dtype=dtype))

        # Phase-2 Sparse Low-Rank Residuals per array (freq x element)
        n_f = len(data["freqs"])
        self.res_vla = SparseLowRankResidual(n_f, 21, rank=2, dtype=dtype)
        self.res_tla = SparseLowRankResidual(n_f, 22, rank=2, dtype=dtype)
        self.res_hlan = SparseLowRankResidual(n_f, 27, rank=2, dtype=dtype)
        self.res_hlas = SparseLowRankResidual(n_f, 28, rank=2, dtype=dtype)
        self.residuals = {"vla": self.res_vla, "tla": self.res_tla, "hlan": self.res_hlan, "hlas": self.res_hlas}

    def l_tow(self) -> torch.Tensor:
        return 90.0 + 130.0 * torch.tanh(self.l_tow_u)

    def z_src(self) -> torch.Tensor:
        return 54.0 + 6.0 * torch.tanh(self.z_s_u)


def _eval_arrays(
    sys_mod: SWellExJointSystem,
    data: Dict[str, np.ndarray],
    arrays: Sequence[str],
    snap_indices: Sequence[int],
    freq_indices: Sequence[int],
    grid: WaveguideGrid,
    solver: DiffPESolver,
) -> Dict[str, Dict[str, torch.Tensor]]:
    """Run batched Diff-PE forward over requested (array, snapshot) tracks and compute losses/metrics."""
    device = torch.device("cpu")
    rdtype = sys_mod.dtype
    cdtype = torch.complex64 if rdtype == torch.float32 else torch.complex128
    z = grid.z_coords(device, rdtype)
    r_steps = grid.r_coords(device, rdtype)[:-1]
    n_r = grid.n_r

    ship_en = torch.tensor(data["ship_en"][snap_indices], dtype=rdtype)       # (S, 2)
    v_ship_en = torch.tensor(data["v_ship_en"][snap_indices], dtype=rdtype)   # (S, 2)
    L_tow = sys_mod.l_tow()
    src_en = ship_en - L_tow * v_ship_en  # (S, 2)
    z_s = sys_mod.z_src()

    # Build track list (array_name, snap_pos_in_subset, snap_global_idx)
    tracks = []
    for ak in arrays:
        for si_local, si_glob in enumerate(snap_indices):
            # Exclude HLAS at t=68m (r=5981m > 4500m grid) cleanly
            if ak == "hlas" and float(data["hlas_range_m"][si_glob]) > grid.r_max - 250.0:
                continue
            tracks.append((ak, si_local, si_glob))

    n_tracks = len(tracks)
    # Prepare batched range-dependent SSP & Geoacoustic fields (1D r shared, H_track distinct per track)
    c_w_2d, ssp_aux = sys_mod.ssp(r_steps, z)        # (n_r, n_z)
    g_r = sys_mod.geo.forward_range(r_steps)         # each (n_r,)

    # Interpolate each track's bathymetry H_t(r) along its physical source->array range
    s_bathy = np.linspace(0.0, 1.0, 101)
    H_tracks = []
    vec_tracks = []
    r0_tracks = []
    for ak, si_local, si_glob in tracks:
        arr_en = torch.tensor(data[f"{ak}_en"], dtype=rdtype)
        if ak == "hlan":
            arr_en = arr_en + 15.0 * torch.tanh(sys_mod.hlan_shift_en / 15.0)
        elif ak == "hlas":
            arr_en = arr_en + 15.0 * torch.tanh(sys_mod.hlas_shift_en / 15.0)
        vec = arr_en - src_en[si_local]
        r0 = torch.sqrt(torch.sum(vec ** 2) + 1e-6)
        vec_tracks.append(vec)
        r0_tracks.append(r0)

        # Interpolate ETOPO profile onto r_steps / r0
        r_np = r_steps.numpy()
        r0_val = float(r0.detach().item())
        h_np = np.interp(r_np, s_bathy * max(r0_val, 100.0), data[f"{ak}_bathy_s"][si_glob])
        H_tracks.append(torch.tensor(h_np, dtype=rdtype))

    H_batch = torch.stack(H_tracks, dim=0)  # (T, n_r)
    c_w_batch = c_w_2d.unsqueeze(0).expand(n_tracks, -1, -1)
    c_f, rho_f, alp_f, sponge = build_soft_layered_medium(
        z=z,
        c_water=c_w_batch,
        bathymetry_h=H_batch.unsqueeze(-1),
        h_sed=g_r["h_sed"].view(1, n_r, 1),
        c_sed_top=g_r["c_sed_top"].view(1, n_r, 1),
        c_sed_bot=(g_r["c_sed_top"] + g_r["dc_sed"]).view(1, n_r, 1),
        rho_sed=g_r["rho_sed"].view(1, n_r, 1),
        alpha_sed=g_r["alpha_sed"].view(1, n_r, 1),
        h_mud=g_r["h_mud"].view(1, n_r, 1),
        c_mud_top=g_r["c_mud_top"].view(1, n_r, 1),
        c_mud_bot=(g_r["c_mud_top"] + g_r["dc_mud"]).view(1, n_r, 1),
        rho_mud=g_r["rho_mud"].view(1, n_r, 1),
        alpha_mud=g_r["alpha_mud"].view(1, n_r, 1),
        c_base=g_r["c_base"].view(1, n_r, 1),
        rho_base=g_r["rho_base"].view(1, n_r, 1),
        alpha_base=g_r["alpha_base"].view(1, n_r, 1),
    )

    u_batch = solver.forward_envelope(z_s, c_f, rho_f, alp_f, sponge)  # (T, F_sub, n_r, n_z)

    out: Dict[str, Dict[str, torch.Tensor]] = {
        "ssp_aux": ssp_aux,
        "per_array": {},
    }

    for t_idx, (ak, si_local, si_glob) in enumerate(tracks):
        vec = vec_tracks[t_idx]
        r0 = r0_tracks[t_idx]
        u_sa = vec.unsqueeze(0) / r0  # (1, 2)

        if ak == "vla":
            z_nom = torch.tensor(data["vla_depths"], dtype=rdtype)
            r_m, z_m = sys_mod.mismatch.vla_coords(r0.view(1), z_nom, float(z_nom[0].item()), u_sa)
        elif ak == "tla":
            s_tla = torch.tensor(data["tla_s_along"], dtype=rdtype)
            z_anch = float(data["tla_depths"][0])
            r_m, z_m = sys_mod.mismatch.tla_coords(r0.view(1), s_tla, z_anch, -68.0, u_sa)
        else:
            e_rel = torch.tensor(data[f"{ak}_east_rel"], dtype=rdtype)
            n_rel = torch.tensor(data[f"{ak}_north_rel"], dtype=rdtype)
            rot_deg = 5.0 * torch.tanh((sys_mod.hlan_rot_deg if ak == "hlan" else sys_mod.hlas_rot_deg) / 5.0)
            rad = rot_deg * (math.pi / 180.0)
            er = e_rel * torch.cos(rad) + n_rel * torch.sin(rad)
            nr = -e_rel * torch.sin(rad) + n_rel * torch.cos(rad)
            r_m = torch.sqrt((vec[0] + er) ** 2 + (vec[1] + nr) ** 2 + 1e-6).unsqueeze(0)
            z_m = (torch.tensor(data[f"{ak}_depths"], dtype=rdtype) - 0.5).unsqueeze(0)

        p_mod = solver.sample_pressure_at_coords(u_batch[t_idx], r_m, z_m).squeeze(-2)  # (F_sub, M)

        res_mod = sys_mod.residuals[ak]()  # (F_all, M)
        if sys_mod.residuals[ak].enabled:
            res_sub = res_mod[freq_indices, :]
            p_scale = torch.norm(p_mod.detach(), dim=-1, keepdim=True) / math.sqrt(p_mod.shape[-1])
            p_res_add = p_scale * res_sub
            p_eff = p_mod + p_res_add
            res_rel = torch.norm(p_res_add) / torch.clamp(torch.norm(p_mod.detach()), min=1e-12)
        else:
            p_eff = p_mod
            res_rel = torch.zeros((), dtype=rdtype)

        R_obs = torch.tensor(data[f"{ak}_csdms"][freq_indices, si_glob], dtype=cdtype)  # (F_sub, M, M)
        lam1 = torch.tensor(data[f"{ak}_eig_max"][freq_indices, si_glob], dtype=rdtype)   # (F_sub,)
        snr = torch.tensor(data[f"{ak}_snr_db"][freq_indices, si_glob], dtype=rdtype)
        w_f = torch.clamp(snr / 15.0, min=0.25, max=1.5)

        l_bart, b_scores = bartlett_csdm_loss(p_eff, R_obs, eig_max=lam1, weights=w_f)
        i_mod = p_eff.real ** 2 + p_eff.imag ** 2
        i_obs = torch.clamp(torch.diagonal(R_obs, dim1=-2, dim2=-1).real, min=1e-20)
        l_w1 = wasserstein_1d_loss(i_mod, i_obs, dim=-1)
        l_env = envelope_correlation_loss(i_mod, i_obs, dim=-1)

        if ak not in out["per_array"]:
            out["per_array"][ak] = {"bart": [], "w1": [], "env": [], "scores": [], "res_rel": []}
        out["per_array"][ak]["bart"].append(l_bart)
        out["per_array"][ak]["w1"].append(l_w1)
        out["per_array"][ak]["env"].append(l_env)
        out["per_array"][ak]["scores"].append(b_scores)
        out["per_array"][ak]["res_rel"].append(res_rel)

    return out


def run_config(
    data: Dict[str, np.ndarray],
    arrays: Sequence[str],
    run_uq: bool = True,
    compute_laplace: bool = False,
    n_svgd_particles: int = 10,
    n_svgd_iters: int = 8,
    verbose: bool = True,
    include_scores_sf: bool = False,
    ablation: Optional[Dict[str, object]] = None,
) -> Dict:
    """Run full multi-freq continuation MAP + SVGD UQ + blind evaluations for an array subset."""
    t_start = time.time()
    ab = dict(ablation) if ablation is not None else {}
    use_siren = bool(ab.get("use_siren", True))
    range_dep = bool(ab.get("range_dependent", True))
    w_hamilton = float(ab.get("w_hamilton", 0.80))
    learn_mismatch = bool(ab.get("learn_mismatch", True))
    enable_residual_s4 = bool(ab.get("enable_residual_s4", True))
    use_w1_env = bool(ab.get("use_w1_env", True))
    single_stage = bool(ab.get("single_stage", False))
    laplace_only = bool(ab.get("laplace_only", False))

    all_freqs = data["freqs"]
    r_max_grid = 4500.0
    grid_coarse = WaveguideGrid(dz=2.0, dr=30.0, z_max=340.0, r_max=r_max_grid, sponge_fraction=0.22)
    grid_fine = WaveguideGrid(dz=1.5, dr=25.0, z_max=360.0, r_max=r_max_grid, sponge_fraction=0.22)
    z_coarse = grid_coarse.z_coords(torch.device("cpu"), RDTYPE)
    z_fine = grid_fine.z_coords(torch.device("cpu"), RDTYPE)

    sys_mod = SWellExJointSystem(data, r_max_grid=r_max_grid, arrays=arrays, dtype=RDTYPE)
    if not use_siren:
        sys_mod.ssp.use_neural_residual = False
        sys_mod.ssp.res_net = None
    if not range_dep:
        sys_mod.ssp.range_dependent = False
        sys_mod.geo.set_range_dependent(False)
    if not learn_mismatch:
        for p in list(sys_mod.mismatch.parameters()) + [
            sys_mod.l_tow_u, sys_mod.z_s_u, sys_mod.hlan_rot_deg, sys_mod.hlas_rot_deg, sys_mod.hlan_shift_en, sys_mod.hlas_shift_en
        ]:
            p.requires_grad_(False)

    priors = PhysicsPriors(
        w_eof=1.2, w_eof_range=0.8, w_res_norm=2.0, w_res_smooth_r=0.5, w_res_smooth_z=0.5,
        w_hamilton=w_hamilton, hamilton_sigma_rho=0.14, w_geo_range=0.50, w_geo_prior=0.04,
    )

    stage_freq_sets = {
        "S1_low": [0, 1, 2, 3],                 # 49, 64, 79, 94 Hz
        "S2_mid": [0, 1, 2, 3, 4, 5, 7],        # 49..201 Hz
        "S3_full": TRAIN_FREQ_IDX,              # all 9 train tones
        "S4_decouple": TRAIN_FREQ_IDX,          # Phase-2 residual decoupling
    }
    stage_grids = {
        "S1_low": grid_coarse,
        "S2_mid": grid_coarse,
        "S3_full": grid_fine,
        "S4_decouple": grid_fine,
    }
    solvers = {
        "S1_low": DiffPESolver(all_freqs[stage_freq_sets["S1_low"]], z_coarse, dr=grid_coarse.dr, n_steps=grid_coarse.n_r, c0=1500.0, n_pade=3, theta_rot=0.05, checkpoint_chunk=300, dtype=CDTYPE),
        "S2_mid": DiffPESolver(all_freqs[stage_freq_sets["S2_mid"]], z_coarse, dr=grid_coarse.dr, n_steps=grid_coarse.n_r, c0=1500.0, n_pade=4, theta_rot=0.05, checkpoint_chunk=300, dtype=CDTYPE),
        "S3_full": DiffPESolver(all_freqs[stage_freq_sets["S3_full"]], z_fine, dr=grid_fine.dr, n_steps=grid_fine.n_r, c0=1500.0, n_pade=4, theta_rot=0.05, checkpoint_chunk=300, dtype=CDTYPE),
        "S4_decouple": DiffPESolver(all_freqs[stage_freq_sets["S4_decouple"]], z_fine, dr=grid_fine.dr, n_steps=grid_fine.n_r, c0=1500.0, n_pade=4, theta_rot=0.05, checkpoint_chunk=300, dtype=CDTYPE),
    }

    def _on_stage(stage: ContinuationStage) -> None:
        for ak, rm in sys_mod.residuals.items():
            rm.set_enabled(stage.enable_residual and enable_residual_s4 and (ak in arrays), init_scale=0.12)
        sys_mod.ssp.range_dependent = stage.enable_range_dep and range_dep
        sys_mod.geo.set_range_dependent(stage.enable_range_dep and range_dep)

    def _eval_step(stage: ContinuationStage):
        fidx = list(stage.freq_indices)
        res = _eval_arrays(sys_mod, data, arrays, TRAIN_SNAP_IDX, fidx, stage_grids[stage.name], solvers[stage.name])
        l_bart = torch.mean(torch.stack([torch.mean(torch.stack(v["bart"])) for v in res["per_array"].values()]))
        l_w1 = torch.mean(torch.stack([torch.mean(torch.stack(v["w1"])) for v in res["per_array"].values()]))
        l_env = torch.mean(torch.stack([torch.mean(torch.stack(v["env"])) for v in res["per_array"].values()]))

        l_prior, _ = priors(sys_mod.ssp, sys_mod.geo, res["ssp_aux"])
        l_mis = (
            sys_mod.mismatch.prior_loss()
            + 0.05 * (sys_mod.l_tow_u ** 2)
            + 0.25 * (sys_mod.z_s_u ** 2)
            + 0.05 * ((sys_mod.hlan_rot_deg ** 2) + (sys_mod.hlas_rot_deg ** 2))
            + 0.05 * (torch.sum(sys_mod.hlan_shift_en ** 2) + torch.sum(sys_mod.hlas_shift_en ** 2))
        )
        l_res_reg = sum(rm.reg_loss(w_nuc=0.004, w_l1=0.004) for ak, rm in sys_mod.residuals.items() if ak in arrays)
        data_loss = stage.w_coh * l_bart + stage.w_w1 * l_w1 + stage.w_env * l_env
        total = data_loss + 0.10 * l_prior + 0.05 * l_mis + l_res_reg
        b_mean = 1.0 - float(l_bart.detach().item())
        return total, {"bartlett": b_mean, "w1": float(l_w1.detach().item()), "L_tow": float(sys_mod.l_tow().item())}

    if single_stage:
        stages = [
            ContinuationStage("S3_full", stage_freq_sets["S3_full"], n_iters=42, lr=0.03, w_w1=(0.8 if use_w1_env else 0.0), w_env=(0.4 if use_w1_env else 0.0), w_coh=2.0, enable_residual=False, enable_range_dep=range_dep),
        ]
    else:
        stages = [
            ContinuationStage("S1_low", stage_freq_sets["S1_low"], n_iters=14, lr=0.06, w_w1=(3.0 if use_w1_env else 0.0), w_env=(1.0 if use_w1_env else 0.0), w_coh=1.0, enable_residual=False, enable_range_dep=False),
            ContinuationStage("S2_mid", stage_freq_sets["S2_mid"], n_iters=12, lr=0.035, w_w1=(1.5 if use_w1_env else 0.0), w_env=(0.6 if use_w1_env else 0.0), w_coh=1.5, enable_residual=False, enable_range_dep=range_dep),
            ContinuationStage("S3_full", stage_freq_sets["S3_full"], n_iters=10, lr=0.02, w_w1=(0.8 if use_w1_env else 0.0), w_env=(0.4 if use_w1_env else 0.0), w_coh=2.0, enable_residual=False, enable_range_dep=range_dep),
            ContinuationStage("S4_decouple", stage_freq_sets["S4_decouple"], n_iters=6, lr=0.015, w_w1=(0.6 if use_w1_env else 0.0), w_env=(0.3 if use_w1_env else 0.0), w_coh=2.0, enable_residual=enable_residual_s4, enable_range_dep=range_dep),
        ]

    ab_tag = f" [{ab.get('name', 'ablation')}]" if ab else ""
    print(f"\n================ SWellEx-96 Run{ab_tag}: arrays={arrays} ================", flush=True)
    # Fast 5-point coarse L_tow scan on low freqs to avoid range-sidelobe trapping (disabled under fixed-mismatch or single-stage ablations)
    _on_stage(stages[0])
    if learn_mismatch and not single_stage:
        cand_ltows = [20.0, 50.0, 80.0, 110.0, 140.0]
        best_ltow, best_ltow_loss = 40.0, float("inf")
        with torch.no_grad():
            for lt in cand_ltows:
                sys_mod.l_tow_u.data.fill_(math.atanh((lt - 90.0) / 130.0))
                lv, _ = _eval_step(stages[0])
                l_val = float(lv.item())
                if l_val < best_ltow_loss:
                    best_ltow_loss = l_val
                    best_ltow = lt
        sys_mod.l_tow_u.data.fill_(math.atanh((best_ltow - 90.0) / 130.0))
        print(f"  Coarse L_tow init scan -> L_tow0={best_ltow:.1f} m (loss={best_ltow_loss:.4f})", flush=True)

    opt = MultiFreqContinuationOptimizer(
        params_fn=lambda: list(sys_mod.parameters()),
        eval_step_fn=_eval_step,
        on_stage_start=_on_stage,
    )
    history = opt.run(stages, verbose=verbose)

    def _mean_bartlett(eval_out: Dict) -> Dict[str, object]:
        res: Dict[str, object] = {}
        all_vals = []
        scores_sf: Dict[str, object] = {}
        for ak, v in eval_out["per_array"].items():
            # Each v["scores"] element has shape (F_sub,); stacked yields (S, F_sub)
            mat = torch.stack(v["scores"], dim=0)
            res[ak] = float(torch.mean(mat).item())
            all_vals.append(mat.reshape(-1))
            if include_scores_sf:
                scores_sf[ak] = mat.numpy().tolist()
        res["overall"] = float(torch.mean(torch.cat(all_vals)).item()) if all_vals else 0.0
        if include_scores_sf:
            res["scores_sf"] = scores_sf
        return res

    # Record Phase-2 residual relative energy and full Bartlett with residual BEFORE disabling
    with torch.no_grad():
        with_res_eval = _eval_arrays(sys_mod, data, arrays, TRAIN_SNAP_IDX, TRAIN_FREQ_IDX, grid_fine, solvers["S3_full"])
        bartlett_with_residual = _mean_bartlett(with_res_eval)
        residual_rel_norm = {
            ak: float(torch.mean(torch.stack(v["res_rel"])).item())
            for ak, v in with_res_eval["per_array"].items()
        }

    for rm in sys_mod.residuals.values():
        rm.set_enabled(False)

    solver_test_f = DiffPESolver(
        all_freqs[TEST_FREQ_IDX], z_fine, dr=grid_fine.dr, n_steps=grid_fine.n_r,
        c0=1500.0, n_pade=4, theta_rot=0.05, checkpoint_chunk=300, dtype=CDTYPE,
    )

    with torch.no_grad():
        train_eval = _eval_arrays(sys_mod, data, arrays, TRAIN_SNAP_IDX, TRAIN_FREQ_IDX, grid_fine, solvers["S3_full"])
        lfo_eval = _eval_arrays(sys_mod, data, arrays, TRAIN_SNAP_IDX, TEST_FREQ_IDX, grid_fine, solver_test_f)
        lro_eval = _eval_arrays(sys_mod, data, arrays, TEST_SNAP_IDX, TRAIN_FREQ_IDX, grid_fine, solvers["S3_full"])
        cross_eval = None
        cross_lro_eval = None
        if "hlan" not in arrays:
            cross_eval = _eval_arrays(sys_mod, data, ["hlan", "hlas"], TRAIN_SNAP_IDX, TRAIN_FREQ_IDX, grid_fine, solvers["S3_full"])
            if include_scores_sf:
                cross_lro_eval = _eval_arrays(sys_mod, data, ["hlan", "hlas"], TEST_SNAP_IDX, TRAIN_FREQ_IDX, grid_fine, solvers["S3_full"])

    z_eval = torch.tensor(data["z_eof"][data["z_eof"] <= 215.0], dtype=RDTYPE)
    with torch.no_grad():
        c_inv = sys_mod.ssp.profile_at_range(1500.0, z_eval).numpy()
    c_truth = data["c_truth_i9605"][data["z_eof"] <= 215.0]
    c_prior = data["c_bg"][data["z_eof"] <= 215.0]
    ssp_rmse = float(np.sqrt(np.mean((c_inv - c_truth) ** 2)))
    ssp_prior_rmse = float(np.sqrt(np.mean((c_prior - c_truth) ** 2)))

    with torch.no_grad():
        g_map = {k: float(v.item()) for k, v in sys_mod.geo.forward_global().items()}
        vla_tilt_mag, vla_tilt_vec = sys_mod.mismatch.vla_tilt_deg()
        tla_tilt_val = float(sys_mod.mismatch.tla_tilt_deg().item())
        l_tow_val = float(sys_mod.l_tow().item())

    uq_summary: Dict[str, object] = {}
    if run_uq or laplace_only:
        uq_params = [sys_mod.ssp.eof_z, sys_mod.geo.u_global, sys_mod.mismatch.vla_tilt_en, sys_mod.mismatch.tla_tilt_u, sys_mod.l_tow_u]
        theta_map = torch.cat([p.detach().reshape(-1) for p in uq_params])
        dim = theta_map.numel()
        scales = torch.tensor(
            [0.8] * sys_mod.ssp.n_eof + [0.35] * len(sys_mod.geo.learnable_names) + [1.2, 1.2, 0.35, 0.25],
            dtype=RDTYPE,
        )

        uq_snaps = [2, 5, 7]
        uq_freqs = [0, 1, 2, 3, 4]  # 49..112 Hz on coarse UQ grid
        solver_uq = DiffPESolver(
            all_freqs[uq_freqs], z_coarse, dr=grid_coarse.dr, n_steps=grid_coarse.n_r,
            c0=1500.0, n_pade=3, theta_rot=0.05, checkpoint_chunk=300, dtype=CDTYPE,
        )

        def _assign_vec(vec: torch.Tensor) -> None:
            off = 0
            for p in uq_params:
                n = p.numel()
                p.data.copy_(vec[off : off + n].view_as(p))
                off += n

        priors_uq = PhysicsPriors(
            w_eof=1.0, w_eof_range=0.8, w_res_norm=2.0, w_hamilton=w_hamilton,
            hamilton_sigma_rho=0.14, w_geo_range=0.50, w_geo_prior=0.04,
        )

        def _neg_log_prob(vec: torch.Tensor) -> torch.Tensor:
            off = 0
            eof_v = vec[off : off + sys_mod.ssp.n_eof]; off += sys_mod.ssp.n_eof
            geo_v = vec[off : off + len(sys_mod.geo.learnable_names)]; off += len(sys_mod.geo.learnable_names)
            vla_v = vec[off : off + 2]; off += 2
            tla_v = vec[off]; off += 1
            ltow_v = vec[off]

            orig = [sys_mod.ssp.eof_z, sys_mod.geo.u_global, sys_mod.mismatch.vla_tilt_en, sys_mod.mismatch.tla_tilt_u, sys_mod.l_tow_u]
            del sys_mod.ssp._parameters["eof_z"]
            del sys_mod.geo._parameters["u_global"]
            del sys_mod.mismatch._parameters["vla_tilt_en"]
            del sys_mod.mismatch._parameters["tla_tilt_u"]
            del sys_mod._parameters["l_tow_u"]
            sys_mod.ssp.eof_z = eof_v
            sys_mod.geo.u_global = geo_v
            sys_mod.mismatch.vla_tilt_en = vla_v
            sys_mod.mismatch.tla_tilt_u = tla_v
            sys_mod.l_tow_u = ltow_v
            try:
                res = _eval_arrays(sys_mod, data, arrays, uq_snaps, uq_freqs, grid_coarse, solver_uq)
                l_bart = torch.mean(torch.stack([torch.mean(torch.stack(v["bart"])) for v in res["per_array"].values()]))
                l_w1 = torch.mean(torch.stack([torch.mean(torch.stack(v["w1"])) for v in res["per_array"].values()]))
                l_prior, _ = priors_uq(sys_mod.ssp, sys_mod.geo, res["ssp_aux"])
                l_mis = sys_mod.mismatch.prior_loss() + 0.05 * (ltow_v ** 2)
                eff_n = 8.0 * len(arrays)
                nll = eff_n * (1.5 * l_bart + 0.5 * l_w1) + 1.0 * l_prior + 1.0 * l_mis
            finally:
                for mod, attr, p in [
                    (sys_mod.ssp, "eof_z", orig[0]),
                    (sys_mod.geo, "u_global", orig[1]),
                    (sys_mod.mismatch, "vla_tilt_en", orig[2]),
                    (sys_mod.mismatch, "tla_tilt_u", orig[3]),
                    (sys_mod, "l_tow_u", orig[4]),
                ]:
                    setattr(mod, attr, p)
            return nll

        def _lp_and_grad(vec: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            v = vec.detach().requires_grad_(True)
            nll = _neg_log_prob(v)
            g = torch.autograd.grad(nll, v)[0]
            return -nll.detach(), -g.detach()

        def _decode_ensemble(ens_particles: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
            phys_s, ssp_s = [], []
            with torch.no_grad():
                for p_vec in ens_particles:
                    _assign_vec(p_vec)
                    gg = sys_mod.geo.forward_global()
                    vmag, _ = sys_mod.mismatch.vla_tilt_deg()
                    phys_s.append([
                        float(gg["h_sed"].item()),
                        float(gg["c_sed_top"].item()),
                        float((gg["c_sed_top"] + gg["dc_sed"]).item()),
                        float(gg["rho_sed"].item()),
                        float(gg["alpha_sed"].item()),
                        float(gg["c_mud_top"].item()),
                        float(sys_mod.mismatch.tla_tilt_deg().item()),
                        float(vmag.item()),
                        float(sys_mod.l_tow().item()),
                    ])
                    ssp_s.append(sys_mod.ssp.profile_at_range(1500.0, z_eval).numpy())
                _assign_vec(theta_map)
            return np.asarray(phys_s), np.asarray(ssp_s)

        p_names = ["h_sed", "c_sed_top", "c_sed_bot", "rho_sed", "alpha_sed", "c_mud_top", "tla_tilt_deg", "vla_tilt_deg", "l_tow_m"]

        if run_uq:
            print(f"  Running SVGD Bayesian UQ ({n_svgd_particles} particles x {n_svgd_iters} iters)...", flush=True)
            sampler = SVGDSampler(_lp_and_grad, dim=dim, scales=scales, dtype=RDTYPE)
            particles, svgd_info = sampler.sample(
                theta_map, n_particles=n_svgd_particles, n_iters=n_svgd_iters, init_std=0.40, lr=0.10, verbose=verbose
            )
            _assign_vec(theta_map)
            phys_arr, ssp_arr = _decode_ensemble(particles)
            p_sum = summarize_posterior(phys_arr, hpd_prob=0.95)
            ssp_sum = summarize_posterior(ssp_arr, hpd_prob=0.95)
            uq_summary = {
                "svgd_info": svgd_info,
                "param_names": p_names,
                "posterior": {
                    name: {
                        "mean": float(p_sum["mean"][i]),
                        "std": float(p_sum["std"][i]),
                        "ci_low": float(p_sum["ci_low"][i]),
                        "ci_high": float(p_sum["ci_high"][i]),
                    }
                    for i, name in enumerate(p_names)
                },
                "ssp_mean": ssp_sum["mean"].tolist(),
                "ssp_ci_low": ssp_sum["ci_low"].tolist(),
                "ssp_ci_high": ssp_sum["ci_high"].tolist(),
                "ssp_mean_std_ms": float(np.mean(ssp_sum["std"])),
                "ssp_95_coverage": float(np.mean((c_truth >= ssp_sum["ci_low"]) & (c_truth <= ssp_sum["ci_high"]))),
                "laplace_latent_std_mean": None,
                "laplace_latent_stds": None,
            }

        if compute_laplace or laplace_only:
            print("  Computing diagonal Laplace cross-check & physical MC projection...", flush=True)
            t_lap0 = time.time()
            lap_stds = compute_diagonal_laplace_std(_neg_log_prob, theta_map, fd_eps=1e-2)
            latent_names = (
                [f"eof_z_{i}" for i in range(sys_mod.ssp.n_eof)]
                + list(sys_mod.geo.learnable_names)
                + ["vla_tilt_e", "vla_tilt_n", "tla_tilt_u", "l_tow_u"]
            )
            lap_dict = {nm: float(lap_stds[i].item()) for i, nm in enumerate(latent_names)}
            lap_mean = float(torch.mean(lap_stds).item())

            gen_lap = torch.Generator(device=theta_map.device).manual_seed(2026)
            lap_noise = torch.randn((200, dim), generator=gen_lap, dtype=RDTYPE, device=theta_map.device)
            lap_particles = theta_map.unsqueeze(0) + lap_noise * lap_stds.to(theta_map.dtype).unsqueeze(0)
            lap_phys_arr, lap_ssp_arr = _decode_ensemble(lap_particles)
            lap_p_sum = summarize_posterior(lap_phys_arr, hpd_prob=0.95)
            lap_ssp_sum = summarize_posterior(lap_ssp_arr, hpd_prob=0.95)
            lap_elapsed = float(time.time() - t_lap0)
            lap_phys_dict = {
                "elapsed_s": lap_elapsed,
                "n_grad_evals": int(2 * dim),
                "n_mc_samples": 200,
                "param_names": p_names,
                "posterior": {
                    name: {
                        "mean": float(lap_p_sum["mean"][i]),
                        "std": float(lap_p_sum["std"][i]),
                        "ci_low": float(lap_p_sum["ci_low"][i]),
                        "ci_high": float(lap_p_sum["ci_high"][i]),
                    }
                    for i, name in enumerate(p_names)
                },
                "ssp_mean": lap_ssp_sum["mean"].tolist(),
                "ssp_ci_low": lap_ssp_sum["ci_low"].tolist(),
                "ssp_ci_high": lap_ssp_sum["ci_high"].tolist(),
                "ssp_mean_std_ms": float(np.mean(lap_ssp_sum["std"])),
                "ssp_95_coverage": float(np.mean((c_truth >= lap_ssp_sum["ci_low"]) & (c_truth <= lap_ssp_sum["ci_high"]))),
                "laplace_latent_std_mean": lap_mean,
                "laplace_latent_stds": lap_dict,
            }
            if run_uq:
                uq_summary["laplace_latent_std_mean"] = lap_mean
                uq_summary["laplace_latent_stds"] = lap_dict
                uq_summary["laplace_physical"] = lap_phys_dict
            else:
                uq_summary = dict(lap_phys_dict)
                uq_summary["laplace_physical"] = lap_phys_dict
                uq_summary["method"] = "laplace_diagonal"

    elapsed = time.time() - t_start
    return {
        "arrays": list(arrays),
        "elapsed_s": elapsed,
        "ssp_rmse_ms": ssp_rmse,
        "ssp_prior_rmse_ms": ssp_prior_rmse,
        "z_eval": z_eval.numpy().tolist(),
        "c_inv": c_inv.tolist(),
        "c_prior": c_prior.tolist(),
        "c_truth": c_truth.tolist(),
        "geo_map": g_map,
        "vla_tilt_deg": float(vla_tilt_mag.item()),
        "vla_tilt_en_deg": vla_tilt_vec.tolist(),
        "tla_tilt_deg": tla_tilt_val,
        "l_tow_m": l_tow_val,
        "z_src_m": float(sys_mod.z_src().item()),
        "bartlett_train": _mean_bartlett(train_eval),
        "bartlett_with_residual": bartlett_with_residual,
        "residual_rel_norm": residual_rel_norm,
        "bartlett_leave_freq_out": _mean_bartlett(lfo_eval),
        "bartlett_leave_range_out": _mean_bartlett(lro_eval),
        "bartlett_cross_array_hla": _mean_bartlett(cross_eval) if cross_eval is not None else None,
        **({"bartlett_cross_array_hla_lro": _mean_bartlett(cross_lro_eval)} if cross_lro_eval is not None else {}),
        "uq": uq_summary,
        "history_tail": history[-5:] if history else [],
    }


def evaluate_prior_baseline(data: Dict[str, np.ndarray]) -> Dict[str, object]:
    """Evaluate un-inverted prior/climatology model (c_bg + perturbed initial geo + init tilt/tow) on fine grid."""
    grid = WaveguideGrid(dz=1.5, dr=25.0, z_max=360.0, r_max=4500.0, sponge_fraction=0.22)
    z = grid.z_coords(torch.device("cpu"), RDTYPE)
    sys_mod = SWellExJointSystem(data, r_max_grid=4500.0, dtype=RDTYPE)
    all_freqs = data["freqs"]
    with torch.no_grad():
        s_tr = DiffPESolver(all_freqs[TRAIN_FREQ_IDX], z, dr=grid.dr, n_steps=grid.n_r, c0=1500.0, n_pade=4, theta_rot=0.05, checkpoint_chunk=300, dtype=CDTYPE)
        s_lfo = DiffPESolver(all_freqs[TEST_FREQ_IDX], z, dr=grid.dr, n_steps=grid.n_r, c0=1500.0, n_pade=4, theta_rot=0.05, checkpoint_chunk=300, dtype=CDTYPE)
        tr_out = _eval_arrays(sys_mod, data, ["vla", "tla", "hlan", "hlas"], TRAIN_SNAP_IDX, TRAIN_FREQ_IDX, grid, s_tr)
        lfo_out = _eval_arrays(sys_mod, data, ["vla", "tla", "hlan", "hlas"], TRAIN_SNAP_IDX, TEST_FREQ_IDX, grid, s_lfo)
        lro_out = _eval_arrays(sys_mod, data, ["vla", "tla", "hlan", "hlas"], TEST_SNAP_IDX, TRAIN_FREQ_IDX, grid, s_tr)

        def _ov_subset(d: Dict, subset: Sequence[str]) -> float:
            vals = [torch.cat(d["per_array"][ak]["scores"], -1).reshape(-1) for ak in subset if ak in d["per_array"]]
            return float(torch.mean(torch.cat(vals)).item()) if vals else 0.0

        return {
            "train_bartlett": _ov_subset(tr_out, ["vla", "tla", "hlan", "hlas"]),
            "lfo_bartlett": _ov_subset(lfo_out, ["vla", "tla", "hlan", "hlas"]),
            "lro_bartlett": _ov_subset(lro_out, ["vla", "tla", "hlan", "hlas"]),
            "four_array": {
                "train": _ov_subset(tr_out, ["vla", "tla", "hlan", "hlas"]),
                "lfo": _ov_subset(lfo_out, ["vla", "tla", "hlan", "hlas"]),
                "lro": _ov_subset(lro_out, ["vla", "tla", "hlan", "hlas"]),
            },
            "vla_tla": {
                "train": _ov_subset(tr_out, ["vla", "tla"]),
                "lfo": _ov_subset(lfo_out, ["vla", "tla"]),
                "lro": _ov_subset(lro_out, ["vla", "tla"]),
            },
            "hla_cross": _ov_subset(tr_out, ["hlan", "hlas"]),
        }


def plot_swellex96_figures(res_vla: Dict, res_vt: Dict, res_4arr: Dict, prior_b: Dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # Fig 1: SSP inversion + UQ vs i9605.prn & 3-layer geoacoustic posteriors vs official truth
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    z_e = np.array(res_4arr["z_eval"])
    ax = axes[0]
    ax.plot(res_4arr["c_prior"], z_e, "--", color="gray", lw=1.8, label=f"CTD Prior Mean (RMSE={res_4arr['ssp_prior_rmse_ms']:.2f} m/s)")
    ax.plot(res_4arr["c_truth"], z_e, "k-", lw=2.3, label="Held-out Truth (Stn 5 i9605)")
    ax.plot(res_4arr["c_inv"], z_e, "-", color="#1f77b4", lw=2.2, label=f"Diff-PE 4-Array (RMSE={res_4arr['ssp_rmse_ms']:.2f} m/s)")
    if res_4arr["uq"]:
        ax.fill_betweenx(
            z_e, res_4arr["uq"]["ssp_ci_low"], res_4arr["uq"]["ssp_ci_high"],
            color="#1f77b4", alpha=0.22, label=f"95% SVGD HPD (cov={res_4arr['uq']['ssp_95_coverage']*100:.0f}%)"
        )
    ax.invert_yaxis()
    ax.set_xlabel("Sound Speed (m/s)")
    ax.set_ylabel("Depth (m)")
    ax.set_title("SWellEx-96 Water-Column SSP & UQ")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")

    # Panel B: Geoacoustic & TLA Tilt Posterior Contraction (Normalized to truth)
    ax = axes[1]
    keys = ["h_sed", "c_sed_top", "rho_sed", "alpha_sed", "c_mud_top", "tla_tilt_deg"]
    truths = [
        SWELLEX_GEO_TRUTH["h_sed"], SWELLEX_GEO_TRUTH["c_sed_top"], SWELLEX_GEO_TRUTH["rho_sed"],
        SWELLEX_GEO_TRUTH["alpha_sed"], SWELLEX_GEO_TRUTH["c_mud_top"], 43.5,
    ]
    labels = ["h1\n(m)", "c1_top\n(m/s)", "rho1\n(g/cc)", "alpha1\n(dB/kmHz)", "c2_top\n(m/s)", "TLA tilt\n(deg)"]
    y_pos = np.arange(len(keys))
    for lbl_c, res_c, col, off in [
        ("VLA only", res_vla, "#ff7f0e", -0.22),
        ("VLA + TLA", res_vt, "#2ca02c", 0.0),
        ("4-Array Joint", res_4arr, "#1f77b4", 0.22),
    ]:
        ys, means, errs_lo, errs_hi = [], [], [], []
        for idx_k, (k, tr) in enumerate(zip(keys, truths)):
            if lbl_c == "VLA only" and k == "tla_tilt_deg":
                continue
            if res_c["uq"] and k in res_c["uq"]["posterior"]:
                p = res_c["uq"]["posterior"][k]
                m = p["mean"] / tr
                lo = (p["mean"] - p["ci_low"]) / tr
                hi = (p["ci_high"] - p["mean"]) / tr
            else:
                val = res_c["tla_tilt_deg"] if k == "tla_tilt_deg" else res_c["geo_map"][k]
                m, lo, hi = val / tr, 0.0, 0.0
            ys.append(y_pos[idx_k] + off)
            means.append(m); errs_lo.append(lo); errs_hi.append(hi)
        ax.errorbar(means, ys, xerr=[errs_lo, errs_hi], fmt="o", color=col, capsize=3, ms=5, label=lbl_c)
    ax.axvline(1.0, color="k", ls="--", lw=1.2, label="Official Truth = 1.0")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Posterior Estimate / Official Truth")
    ax.set_title("Multi-Array Posterior Contraction & Tilt Recovery")
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend(fontsize=8)

    # Panel C: Blind Generalization Bartlett Scores (4-Array + Cross-Array HLA)
    ax = axes[2]
    cats = ["Train\n(9 tones)", "Leave-Freq-Out\n(148-388 Hz)", "Leave-Range-Out\n(Blind Snaps)", "Cross-Array\n(Blind HLA)"]
    prior_vals = [
        prior_b["four_array"]["train"],
        prior_b["four_array"]["lfo"],
        prior_b["four_array"]["lro"],
        prior_b["hla_cross"],
    ]
    vt_vals = [
        res_vt["bartlett_train"]["overall"],
        res_vt["bartlett_leave_freq_out"]["overall"],
        res_vt["bartlett_leave_range_out"]["overall"],
        res_vt["bartlett_cross_array_hla"]["overall"],
    ]
    arr4_vals = [
        res_4arr["bartlett_train"]["overall"],
        res_4arr["bartlett_leave_freq_out"]["overall"],
        res_4arr["bartlett_leave_range_out"]["overall"],
    ]
    x = np.arange(len(cats))
    w = 0.25
    ax.bar(x - w, prior_vals, width=w, color="lightgray", edgecolor="k", label="Uninverted Prior (Matched)")
    ax.bar(x, vt_vals, width=w, color="#2ca02c", label="Diff-PE (VLA+TLA)")
    ax.bar(x[:3] + w, arr4_vals, width=w, color="#1f77b4", label="Diff-PE (4-Array Joint)")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Mean Normalized Bartlett Power")
    ax.set_title("In-Sample & Blind Generalization Accuracy")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(out_dir / "swellex96_inversion_uq.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="SWellEx-96 Stage 1 Multi-Array Joint Inversion & UQ")
    parser.add_argument(
        "--config",
        nargs="+",
        default=["all"],
        choices=["prior", "vla", "vla_tla", "4arr", "finalize", "all"],
        help="Subset of configs/actions to run cleanly.",
    )
    args = parser.parse_args()
    sel = set(args.config)
    if "all" in sel:
        sel = {"prior", "vla", "vla_tla", "4arr", "finalize"}

    npz_path = REPO_ROOT / "data" / "processed" / "swellex96_s5_multiarray.npz"
    data = dict(np.load(npz_path))
    out_dir = REPO_ROOT / "results" / "stage1"
    out_dir.mkdir(parents=True, exist_ok=True)

    def _part_path(name: str) -> Path:
        return out_dir / f"swellex96_part_{name}.json"

    def _save_part(name: str, obj: Dict) -> None:
        with open(_part_path(name), "w") as f:
            json.dump(obj, f, indent=2)

    def _load_part(name: str) -> Dict:
        with open(_part_path(name), "r") as f:
            return json.load(f)

    if "prior" in sel:
        prior_b = evaluate_prior_baseline(data)
        print("Uninverted Prior Baseline:", prior_b, flush=True)
        _save_part("prior", prior_b)

    if "vla" in sel:
        res_vla = run_config(data, ["vla"], run_uq=True, compute_laplace=False, n_svgd_particles=10, n_svgd_iters=8)
        _save_part("vla", res_vla)
        print(f"  -> Saved {_part_path('vla').name} (elapsed={res_vla['elapsed_s']:.1f}s)", flush=True)

    if "vla_tla" in sel:
        res_vt = run_config(data, ["vla", "tla"], run_uq=True, compute_laplace=False, n_svgd_particles=10, n_svgd_iters=8)
        _save_part("vla_tla", res_vt)
        print(f"  -> Saved {_part_path('vla_tla').name} (elapsed={res_vt['elapsed_s']:.1f}s)", flush=True)

    if "4arr" in sel:
        res_4arr = run_config(data, ["vla", "tla", "hlan", "hlas"], run_uq=True, compute_laplace=True, n_svgd_particles=10, n_svgd_iters=6)
        _save_part("4arr", res_4arr)
        print(f"  -> Saved {_part_path('4arr').name} (elapsed={res_4arr['elapsed_s']:.1f}s)", flush=True)

    if "finalize" in sel:
        prior_b = _load_part("prior")
        res_vla = _load_part("vla")
        res_vt = _load_part("vla_tla")
        res_4arr = _load_part("4arr")

        summary = {
            "prior_baseline": prior_b,
            "official_geo_truth": SWELLEX_GEO_TRUTH,
            "vla_only": res_vla,
            "vla_tla": res_vt,
            "four_array_joint": res_4arr,
        }
        with open(out_dir / "swellex96_metrics.json", "w") as f:
            json.dump(summary, f, indent=2)

        plot_swellex96_figures(res_vla, res_vt, res_4arr, prior_b, out_dir)
        print("\n=== SWELLEX-96 STAGE 1 SUMMARY ===", flush=True)
        for tag, r in [("VLA-only", res_vla), ("VLA+TLA", res_vt), ("4-Array", res_4arr)]:
            cross_str = f" CrossHLA={r['bartlett_cross_array_hla']['overall']:.3f}" if r["bartlett_cross_array_hla"] else ""
            print(
                f"  {tag:10s}: SSP_RMSE={r['ssp_rmse_ms']:.3f} m/s (prior={r['ssp_prior_rmse_ms']:.3f}), "
                f"h1={r['geo_map']['h_sed']:.2f}m, c1={r['geo_map']['c_sed_top']:.1f}m/s, "
                f"rho1={r['geo_map']['rho_sed']:.3f}, alpha1={r['geo_map']['alpha_sed']:.3f}, "
                f"TLA_tilt={r['tla_tilt_deg']:.2f}deg, VLA_tilt={r['vla_tilt_deg']:.2f}deg, L_tow={r['l_tow_m']:.1f}m, "
                f"Bartlett(Train/LFO/LRO)=({r['bartlett_train']['overall']:.3f}/{r['bartlett_leave_freq_out']['overall']:.3f}/{r['bartlett_leave_range_out']['overall']:.3f}){cross_str}",
                flush=True,
            )


if __name__ == "__main__":
    main()
