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

from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from data_pipelines.swellex96 import SWELLEX_GEO_TRUTH
from diff_pe.baselines import (
    UnconstrainedSSPGrid,
    run_ad_pe_baseline,
    run_gp_bo,
    run_pinn_inversion,
    run_saga_ga,
    run_turbo,
)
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
    run_config,
)


class _TruthProfileSSP(torch.nn.Module):
    """Range-independent i9605.prn CTD reference SSP module for official truth check."""

    def __init__(self, z_eof: np.ndarray, c_truth: np.ndarray, dtype: torch.dtype = RDTYPE) -> None:
        super().__init__()
        self.register_buffer("z_ref", torch.tensor(z_eof, dtype=dtype))
        self.register_buffer("c_ref", torch.tensor(c_truth, dtype=dtype))

    def _interp(self, z_q: torch.Tensor) -> torch.Tensor:
        zq = torch.clamp(z_q, min=self.z_ref[0], max=self.z_ref[-1])
        hi = torch.clamp(torch.searchsorted(self.z_ref, zq, right=False), min=1, max=self.z_ref.numel() - 1)
        lo = hi - 1
        w = (zq - self.z_ref[lo]) / torch.clamp(self.z_ref[hi] - self.z_ref[lo], min=1e-6)
        return self.c_ref[lo] + w * (self.c_ref[hi] - self.c_ref[lo])

    def forward(self, r_steps: torch.Tensor, z_coords: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        prof = self._interp(z_coords)
        cw = prof.unsqueeze(0).expand(r_steps.numel(), -1)
        return cw, {"c_res": torch.zeros_like(cw)}

    def profile_at_range(self, r_m: float, z_eval: torch.Tensor) -> torch.Tensor:
        return self._interp(z_eval)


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

    def _mean_b(ev: Dict) -> Dict[str, object]:
        out: Dict[str, object] = {}
        all_s = []
        scores_sf: Dict[str, object] = {}
        for ak, v in ev["per_array"].items():
            mat = torch.stack(v["scores"], dim=0)  # (S, F_sub)
            out[ak] = float(torch.mean(mat).item())
            all_s.append(mat.reshape(-1))
            scores_sf[ak] = mat.numpy().tolist()
        out["overall"] = float(torch.mean(torch.cat(all_s)).item())
        out["scores_sf"] = scores_sf
        return out

    with torch.no_grad():
        tr_ev = _eval_arrays(sys_mod, data, ["vla", "tla"], TRAIN_SNAP_IDX, TRAIN_FREQ_IDX, grid_fine, solver_tr)
        lfo_ev = _eval_arrays(sys_mod, data, ["vla", "tla"], TRAIN_SNAP_IDX, TEST_FREQ_IDX, grid_fine, solver_te)
        lro_ev = _eval_arrays(sys_mod, data, ["vla", "tla"], TEST_SNAP_IDX, TRAIN_FREQ_IDX, grid_fine, solver_tr)
        hla_ev = _eval_arrays(sys_mod, data, ["hlan", "hlas"], TRAIN_SNAP_IDX, TRAIN_FREQ_IDX, grid_fine, solver_tr)
        hla_lro_ev = _eval_arrays(sys_mod, data, ["hlan", "hlas"], TEST_SNAP_IDX, TRAIN_FREQ_IDX, grid_fine, solver_tr)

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
        "c_truth": c_truth.tolist(),
        "geo_map": g_map,
        "hamilton_residual": float(ham_res),
        "vla_tilt_deg": float(vla_tilt_mag.item()),
        "tla_tilt_deg": tla_tilt_val,
        "l_tow_m": l_tow_val,
        "bartlett_train": _mean_b(tr_ev),
        "bartlett_leave_freq_out": _mean_b(lfo_ev),
        "bartlett_leave_range_out": _mean_b(lro_ev),
        "bartlett_cross_array_hla": _mean_b(hla_ev),
        "bartlett_cross_array_hla_lro": _mean_b(hla_lro_ev),
    }


def run_swellex_prior_and_truth(data: Dict[str, np.ndarray]) -> Dict[str, Dict[str, object]]:
    """Evaluate uninverted Prior AND official SWellEx-96 ground truth (L_tow=40 m and 89 m) on identical grids."""
    print("\n================ [Suite B] SWellEx-96 Prior & Official Truth References ================", flush=True)
    sys_pr = SWellExJointSystem(data, r_max_grid=4500.0, arrays=("vla", "tla"), dtype=RDTYPE)
    sys_pr.ssp.range_dependent = False
    sys_pr.geo.set_range_dependent(False)
    prior_res = _evaluate_swellex_system("prior", sys_pr, data, 0.0, 1)

    refs = {"prior": prior_res}
    for lt_val, tag in [(40.0, "official_truth_ltow40"), (89.0, "official_truth_ltow89")]:
        sys_tr = SWellExJointSystem(data, r_max_grid=4500.0, arrays=("vla", "tla"), dtype=RDTYPE)
        sys_tr.ssp = _TruthProfileSSP(data["z_eof"], data["c_truth_i9605"], dtype=RDTYPE)
        sys_tr.geo.set_range_dependent(False)
        truth_g = {"h_sed": 23.5, "c_sed_top": 1572.4, "dc_sed": 20.6, "rho_sed": 1.76, "alpha_sed": 0.20, "c_mud_top": 1881.0}
        with torch.no_grad():
            for nm, val in truth_g.items():
                idx = sys_tr.geo.learnable_names.index(nm)
                lo, hi = float(sys_tr.geo.lo_t[idx]), float(sys_tr.geo.hi_t[idx])
                mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
                sys_tr.geo.u_global[idx] = math.atanh(max(-0.995, min(0.995, (val - mid) / half)))
            sys_tr.mismatch.tla_tilt_u.data.fill_(math.atanh((43.5 - 47.5) / 22.5))
            sys_tr.l_tow_u.data.fill_(math.atanh((lt_val - 90.0) / 130.0))
        refs[tag] = _evaluate_swellex_system(tag, sys_tr, data, 0.0, 1)
    return refs


def run_swellex_diff_pe(data: Dict[str, np.ndarray]) -> Dict[str, object]:
    """Run Diff-PE (VLA+TLA) with include_scores_sf=True and attach verified Stage 1 SVGD UQ."""
    torch.manual_seed(2026)
    np.random.seed(2026)
    print("\n================ [Suite B] SWellEx-96 Diff-PE (VLA+TLA, scores_sf) ================", flush=True)
    vt = run_config(data, arrays=("vla", "tla"), run_uq=False, compute_laplace=False, verbose=True, include_scores_sf=True)
    vt["method"] = "diff_pe"
    vt["pde_residual_rms"] = 0.0
    vt["pde_residual_rel"] = 0.0
    rho_ham = float(hamilton_density_from_vp(torch.tensor(vt["geo_map"]["c_sed_top"])).item())
    vt["hamilton_residual"] = float(abs(vt["geo_map"]["rho_sed"] - rho_ham))

    s1_path = REPO_ROOT / "results" / "stage1" / "swellex96_metrics.json"
    if s1_path.exists():
        with open(s1_path, "r") as f:
            s1 = json.load(f)
        vt["uq"] = s1["vla_tla"]["uq"]
        vt["elapsed_s"] = float(s1["vla_tla"]["elapsed_s"])
        d_tr = abs(vt["bartlett_train"]["overall"] - s1["vla_tla"]["bartlett_train"]["overall"])
        d_lfo = abs(vt["bartlett_leave_freq_out"]["overall"] - s1["vla_tla"]["bartlett_leave_freq_out"]["overall"])
        d_lro = abs(vt["bartlett_leave_range_out"]["overall"] - s1["vla_tla"]["bartlett_leave_range_out"]["overall"])
        d_hla = abs(vt["bartlett_cross_array_hla"]["overall"] - s1["vla_tla"]["bartlett_cross_array_hla"]["overall"])
        print(f"  Stage 1 consistency check |diff| (Train/LFO/LRO/HLA)=({d_tr:.4f}/{d_lfo:.4f}/{d_lro:.4f}/{d_hla:.4f})", flush=True)
    return vt


def _build_swellex_blackbox_problem(data: Dict[str, np.ndarray]):
    """Construct unified 14D SWellEx-96 search bounds, init, PE evaluator, and fine-grid decoder."""
    all_freqs = data["freqs"]
    f_coarse = [0, 1, 2, 3, 4]  # 49..112 Hz for tractable candidate batch evals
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

    def _eval_batch(X: np.ndarray) -> np.ndarray:
        b = X.shape[0]
        losses = []
        r_np = r_c.numpy()
        with torch.no_grad():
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
                    cw = c_bg_z + torch.matmul(ez * eof_stds_t, eofs_z)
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

    def _decode_and_eval(name: str, res_opt: Dict[str, object]) -> Dict[str, object]:
        bx = res_opt["best_x"]
        sys_eval = SWellExJointSystem(data, r_max_grid=4500.0, arrays=("vla", "tla"), dtype=RDTYPE)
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
        out = _evaluate_swellex_system(name, sys_eval, data, float(res_opt["elapsed_s"]), int(res_opt["n_forward_evals"]))
        out["pe_eval_time_s"] = float(res_opt.get("pe_eval_time_s", res_opt["elapsed_s"]))
        out["surrogate_time_s"] = float(res_opt.get("surrogate_time_s", 0.0))
        out["best_train_loss"] = float(res_opt["best_loss"])
        if "n_restarts" in res_opt:
            out["n_restarts"] = int(res_opt["n_restarts"])
        if "n_init" in res_opt:
            out["n_init"] = int(res_opt["n_init"])
        return out

    return bounds, x_init, _eval_batch, _decode_and_eval


def run_swellex_saga(data: Dict[str, np.ndarray], seed: int = 2026, max_evals: int = 212) -> Dict[str, object]:
    """SAGA/GA + Powell over global SWellEx-96 parameters on coarse PE grid, then exact fine evaluation."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    bounds, x_init, _eval_batch, _decode_and_eval = _build_swellex_blackbox_problem(data)
    print(f"\n================ [Suite B] SWellEx-96 SAGA/GA + Powell (seed={seed}, max_evals={max_evals}) ================", flush=True)
    res_sg = run_saga_ga(_eval_batch, bounds=bounds, x_init=x_init, pop_size=16, n_gens=10, powell_maxfev=35, max_evals=max_evals, seed=seed, verbose=True)
    return _decode_and_eval("saga_ga", res_sg)


def run_swellex_gp_bo(data: Dict[str, np.ndarray], seed: int = 2026, max_evals: int = 212) -> Dict[str, object]:
    """GP-BO + PE (Jenkins et al., JASA 2024: Global ARD-GP + LogEI) over unified 14D SWellEx-96 problem."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    bounds, x_init, _eval_batch, _decode_and_eval = _build_swellex_blackbox_problem(data)
    print(f"\n================ [Suite B] SWellEx-96 GP-BO + PE (seed={seed}, max_evals={max_evals}) ================", flush=True)
    res_gp = run_gp_bo(_eval_batch, bounds=bounds, x_init=x_init, max_evals=max_evals, n_init=28, seed=seed, verbose=True)
    return _decode_and_eval("gp_bo", res_gp)


def run_swellex_turbo(data: Dict[str, np.ndarray], seed: int = 2026, max_evals: int = 212) -> Dict[str, object]:
    """TuRBO + PE (Jenkins et al., ICASSP 2026: Local ARD-GP Trust Region + batch TS q=4) on SWellEx-96."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    bounds, x_init, _eval_batch, _decode_and_eval = _build_swellex_blackbox_problem(data)
    print(f"\n================ [Suite B] SWellEx-96 TuRBO + PE (seed={seed}, max_evals={max_evals}) ================", flush=True)
    res_tb = run_turbo(_eval_batch, bounds=bounds, x_init=x_init, max_evals=max_evals, n_init=28, batch_size=4, seed=seed, verbose=True)
    return _decode_and_eval("turbo", res_tb)


def run_swellex_pinn(data: Dict[str, np.ndarray], seed: int = 2026) -> Dict[str, object]:
    """Pure PINN weak-PDE baseline on real SWellEx-96 VLA+TLA (nominal init tilt=36 deg, L_tow=40 m)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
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

    print(f"\n================ [Suite B] SWellEx-96 Pure PINN Baseline (seed={seed}) ================", flush=True)
    res_pinn = run_pinn_inversion(
        ssp_model=sys_eval.ssp, geo_model=sys_eval.geo, bathy_fn=_bathy_fn,
        freqs_hz=freqs_tr.tolist(), z_s=54.0, r_max=4500.0, z_max=360.0,
        receivers=receivers, n_iters=600, n_col=1024, lr=2.5e-3,
        sponge_fraction=0.22, priors=PhysicsPriors(w_eof=0.25, w_hamilton=0.20, w_geo_prior=0.02),
        seed=seed, verbose=True,
    )
    return _evaluate_swellex_system(
        "pinn", sys_eval, data, res_pinn["elapsed_s"], res_pinn["n_forward_evals"],
        pde_residual_rms=res_pinn["pde_residual_rms"], pde_residual_rel=res_pinn["pde_residual_rel"],
    )


def run_swellex_ad_pe(data: Dict[str, np.ndarray], seed: int = 2026) -> Dict[str, object]:
    """Unregularized deterministic AD-PE directly on all 9 train tones with grid SSP and fixed tilts."""
    torch.manual_seed(seed)
    np.random.seed(seed)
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

    print(f"\n================ [Suite B] SWellEx-96 Unregularized AD-PE (seed={seed}) ================", flush=True)
    res_ad = run_ad_pe_baseline(ssp_grid, sys_eval.geo, _eval_ad, n_iters=28, lr=0.03, verbose=True)
    return _evaluate_swellex_system("ad_pe", sys_eval, data, res_ad["elapsed_s"], res_ad["n_forward_evals"])


def generate_swellex_bench_figure(summary: Dict[str, object], data: Dict[str, np.ndarray], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4))

    # Panel A: SWellEx-96 Water-Column SSP vs Held-out Station 5 i9605.prn
    ax = axes[0]
    z_e = np.array(summary["diff_pe"]["z_eval"])
    ax.plot(summary["prior"]["c_inv"], z_e, "--", color="gray", lw=1.6, label=f"Prior ({summary['prior']['ssp_rmse_ms']:.2f})")
    ax.plot(summary["prior"]["c_truth"], z_e, "k-", lw=2.3, label="Held-out Truth (i9605)")
    for mk, lbl, col in [
        ("saga_ga", "SAGA/GA", "#ff7f0e"),
        ("gp_bo", "GP-BO+PE", "#17becf"),
        ("turbo", "TuRBO+PE", "#2ca02c"),
        ("pinn", "Pure PINN", "#9467bd"),
        ("ad_pe", "AD-PE", "#d62728"),
        ("diff_pe", "Diff-PE (Ours)", "#1f77b4"),
    ]:
        if mk in summary:
            ax.plot(summary[mk]["c_inv"], z_e, "-", color=col, lw=1.85, label=f"{lbl} ({summary[mk]['ssp_rmse_ms']:.2f})")
    ax.fill_betweenx(
        z_e, summary["diff_pe"]["uq"]["ssp_ci_low"], summary["diff_pe"]["uq"]["ssp_ci_high"],
        color="#1f77b4", alpha=0.18, label=f"Diff-PE 95% CI ({summary['diff_pe']['uq']['ssp_95_coverage']*100:.0f}%)"
    )
    ax.invert_yaxis()
    ax.set_xlabel("Sound Speed (m/s)"); ax.set_ylabel("Depth (m)")
    ax.set_title("SWellEx-96 Water-Column SSP Recovery")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=6.8, loc="lower right")

    # Panel B: Geoacoustic & TLA Tilt Normalized to Official Truth
    ax = axes[1]
    p_keys = ["h_sed", "c_sed_top", "rho_sed", "alpha_sed", "c_mud_top", "tla_tilt_deg"]
    truths = [SWELLEX_GEO_TRUTH["h_sed"], SWELLEX_GEO_TRUTH["c_sed_top"], SWELLEX_GEO_TRUTH["rho_sed"], SWELLEX_GEO_TRUTH["alpha_sed"], SWELLEX_GEO_TRUTH["c_mud_top"], 43.5]
    p_lbls = ["h1\n(m)", "c1_top\n(m/s)", "rho1\n(g/cc)", "alpha1\n(dB/kmHz)", "c2_top\n(m/s)", "TLA tilt\n(deg)"]
    yp = np.arange(len(p_keys))
    specs_b = [
        (mk, lbl, col)
        for mk, lbl, col in [
            ("saga_ga", "SAGA/GA", "#ff7f0e"),
            ("gp_bo", "GP-BO+PE", "#17becf"),
            ("turbo", "TuRBO+PE", "#2ca02c"),
            ("pinn", "Pure PINN", "#9467bd"),
            ("ad_pe", "AD-PE", "#d62728"),
            ("diff_pe", "Diff-PE (95% CI)", "#1f77b4"),
        ]
        if mk in summary
    ]
    offs = np.linspace(-0.32, 0.32, len(specs_b))
    for off, (mk, lbl, col) in zip(offs, specs_b):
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
        ax.errorbar(ms, yp + off, xerr=[elo, ehi], fmt="o", color=col, capsize=2.2, ms=4.0, label=lbl)
    ax.axvline(1.0, color="k", ls="--", lw=1.2, label="Official Truth = 1.0")
    ax.set_yticks(yp); ax.set_yticklabels(p_lbls)
    ax.set_xlabel("Estimate / Official Truth")
    ax.set_title("Geoacoustic & TLA Tilt Recovery")
    ax.grid(True, axis="x", alpha=0.3); ax.legend(fontsize=6.6, loc="upper right")

    # Panel C: Bartlett Generalization Across All Methods
    ax = axes[2]
    cats = ["Train\n(VLA+TLA)", "Leave-Freq-Out\n(148-388 Hz)", "Leave-Range-Out\n(Blind Snaps)", "Cross-Array\n(Blind HLA)"]
    xc = np.arange(len(cats))
    methods_c = [
        (mk, lbl, col)
        for mk, lbl, col in [
            ("prior", "Prior", "#b0b0b0"),
            ("saga_ga", "SAGA/GA", "#ff7f0e"),
            ("gp_bo", "GP-BO+PE", "#17becf"),
            ("turbo", "TuRBO+PE", "#2ca02c"),
            ("pinn", "Pure PINN", "#9467bd"),
            ("ad_pe", "AD-PE", "#d62728"),
            ("diff_pe", "Diff-PE (Ours)", "#1f77b4"),
        ]
        if mk in summary
    ]
    wm = 0.84 / max(1, len(methods_c))
    mid_i = 0.5 * (len(methods_c) - 1)
    for idx_m, (mk, lbl, col) in enumerate(methods_c):
        m = summary[mk]
        vals = [
            m["bartlett_train"]["overall"],
            m["bartlett_leave_freq_out"]["overall"],
            m["bartlett_leave_range_out"]["overall"],
            m["bartlett_cross_array_hla"]["overall"],
        ]
        ax.bar(xc + (idx_m - mid_i) * wm, vals, width=wm, color=col, edgecolor="k", lw=0.35, label=lbl)
    ax.set_xticks(xc); ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylim(0.0, 0.92)
    ax.set_ylabel("Mean Normalized Bartlett Power")
    ax.set_title("Real SWellEx-96 Cross-Paradigm Generalization")
    ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=6.8, ncol=2, loc="upper right")

    plt.tight_layout()
    fig.savefig(out_dir / "swellex96_baselines_comparison.png", dpi=180)
    plt.close(fig)


SWELLEX_MULTISEEDS = [2026, 2027, 2028]


def _summarize_multiseed_swellex(runs: List[Dict[str, object]], seeds: List[int]) -> Dict[str, object]:
    """Compute mean/std/median/IQR/min/max across multiple stochastic baseline seeds on SWellEx-96."""
    extractors = {
        "ssp_rmse_ms": lambda r: float(r["ssp_rmse_ms"]),
        "tla_tilt_deg": lambda r: float(r["tla_tilt_deg"]),
        "tla_tilt_err_deg": lambda r: abs(float(r["tla_tilt_deg"]) - 43.5),
        "l_tow_m": lambda r: float(r["l_tow_m"]),
        "h_sed": lambda r: float(r["geo_map"]["h_sed"]),
        "c_sed_top": lambda r: float(r["geo_map"]["c_sed_top"]),
        "rho_sed": lambda r: float(r["geo_map"]["rho_sed"]),
        "hamilton_residual": lambda r: float(r["hamilton_residual"]),
        "train_overall": lambda r: float(r["bartlett_train"]["overall"]),
        "train_vla": lambda r: float(r["bartlett_train"]["vla"]),
        "train_tla": lambda r: float(r["bartlett_train"]["tla"]),
        "lfo_overall": lambda r: float(r["bartlett_leave_freq_out"]["overall"]),
        "lfo_vla": lambda r: float(r["bartlett_leave_freq_out"]["vla"]),
        "lfo_tla": lambda r: float(r["bartlett_leave_freq_out"]["tla"]),
        "lro_overall": lambda r: float(r["bartlett_leave_range_out"]["overall"]),
        "lro_vla": lambda r: float(r["bartlett_leave_range_out"]["vla"]),
        "lro_tla": lambda r: float(r["bartlett_leave_range_out"]["tla"]),
        "hla_overall": lambda r: float(r["bartlett_cross_array_hla"]["overall"]),
        "hla_hlan": lambda r: float(r["bartlett_cross_array_hla"]["hlan"]),
        "hla_hlas": lambda r: float(r["bartlett_cross_array_hla"]["hlas"]),
        "hla_lro_overall": lambda r: float(r["bartlett_cross_array_hla_lro"]["overall"]),
        "hla_lro_hlan": lambda r: float(r["bartlett_cross_array_hla_lro"]["hlan"]),
        "hla_lro_hlas": lambda r: float(r["bartlett_cross_array_hla_lro"]["hlas"]),
        "n_forward_evals": lambda r: float(r["n_forward_evals"]),
        "elapsed_s": lambda r: float(r["elapsed_s"]),
        "pe_eval_time_s": lambda r: float(r.get("pe_eval_time_s", r["elapsed_s"])),
        "surrogate_time_s": lambda r: float(r.get("surrogate_time_s", 0.0)),
    }
    if all("best_train_loss" in r for r in runs):
        extractors["best_train_loss"] = lambda r: float(r["best_train_loss"])
    stats_out: Dict[str, object] = {"seeds": [int(s) for s in seeds], "metrics": {}}
    for k, fn in extractors.items():
        vals = np.array([fn(r) for r in runs], dtype=np.float64)
        q25, q75 = np.percentile(vals, [25.0, 75.0])
        stats_out["metrics"][k] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0,
            "median": float(np.median(vals)),
            "q25": float(q25),
            "q75": float(q75),
            "iqr": float(q75 - q25),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
            "values": [float(v) for v in vals],
        }
    return stats_out


def _pair_diff_stats(a_arr: np.ndarray, b_arr: np.ndarray) -> Dict[str, object]:
    a = np.asarray(a_arr, dtype=np.float64).ravel()
    b = np.asarray(b_arr, dtype=np.float64).ravel()
    d = a - b
    n = int(d.size)
    std_d = float(np.std(d, ddof=1)) if n > 1 else 0.0
    sem_d = float(std_d / math.sqrt(n)) if n > 1 else 0.0
    q25, q75 = np.percentile(d, [25.0, 75.0])
    if n >= 2 and std_d > 1e-12:
        t_p = float(stats.ttest_rel(a, b).pvalue)
    else:
        t_p = 1.0
    if np.any(np.abs(d) > 1e-12):
        try:
            w_p = float(stats.wilcoxon(d, zero_method="wilcox").pvalue)
        except Exception:
            w_p = 1.0
    else:
        w_p = 1.0
    return {
        "n_pairs": n,
        "diff_pe_mean": float(np.mean(a)),
        "base_mean": float(np.mean(b)),
        "mean_diff": float(np.mean(d)),
        "std_diff": std_d,
        "sem_diff": sem_d,
        "median_diff": float(np.median(d)),
        "q25_diff": float(q25),
        "q75_diff": float(q75),
        "iqr_diff": float(q75 - q25),
        "wins": int(np.sum(d > 0.0)),
        "losses": int(np.sum(d < 0.0)),
        "ties": int(np.sum(np.isclose(d, 0.0, atol=1e-12))),
        "paired_t_p": t_p,
        "wilcoxon_p": w_p,
    }


def _paired_array_stats(diff_entry: Dict[str, object], base_entry: Dict[str, object]) -> Dict[str, Dict[str, object]]:
    """Compute exact paired (snapshot, frequency) Diff-PE minus Baseline differences per array & split."""
    specs = [
        ("bartlett_train", "train", ["vla", "tla"]),
        ("bartlett_leave_freq_out", "lfo", ["vla", "tla"]),
        ("bartlett_leave_range_out", "lro", ["vla", "tla"]),
        ("bartlett_cross_array_hla", "hla", ["hlan", "hlas"]),
        ("bartlett_cross_array_hla_lro", "hla_lro", ["hlan", "hlas"]),
    ]
    out: Dict[str, Dict[str, object]] = {}
    for split_key, tag, arrs in specs:
        a_all, b_all = [], []
        for ak in arrs:
            a_sf = np.asarray(diff_entry[split_key]["scores_sf"][ak], dtype=np.float64)
            b_sf = np.asarray(base_entry[split_key]["scores_sf"][ak], dtype=np.float64)
            out[f"{tag}_{ak}"] = _pair_diff_stats(a_sf, b_sf)
            a_all.append(a_sf.ravel())
            b_all.append(b_sf.ravel())
        out[f"{tag}_overall"] = _pair_diff_stats(np.concatenate(a_all), np.concatenate(b_all))
    return out


def _compute_hla_snap_breakdown(summary: Dict[str, object], data: Dict[str, np.ndarray]) -> Dict[str, object]:
    """Extract snap-by-snap HLA-N vs HLA-S Bartlett behavior across models and Official Truth."""
    models = ["prior", "saga_ga", "gp_bo", "turbo", "pinn", "ad_pe", "diff_pe", "official_truth_ltow40", "official_truth_ltow89"]
    per_m: Dict[str, Dict[str, List[float]]] = {}
    for mk in models:
        if mk not in summary:
            continue
        m = summary[mk]
        per_m[mk] = {
            "hlan_train_snaps": [float(np.mean(r)) for r in m["bartlett_cross_array_hla"]["scores_sf"]["hlan"]],
            "hlas_train_snaps": [float(np.mean(r)) for r in m["bartlett_cross_array_hla"]["scores_sf"]["hlas"]],
            "hlan_lro_snaps": [float(np.mean(r)) for r in m["bartlett_cross_array_hla_lro"]["scores_sf"]["hlan"]],
            "hlas_lro_snaps": [float(np.mean(r)) for r in m["bartlett_cross_array_hla_lro"]["scores_sf"]["hlas"]],
        }
    return {
        "train_snap_mins": [float(x) for x in data["snap_mins"][TRAIN_SNAP_IDX]],
        "test_snap_mins": [float(x) for x in data["snap_mins"][TEST_SNAP_IDX]],
        "train_hlan_range_m": [float(x) for x in data["hlan_range_m"][TRAIN_SNAP_IDX]],
        "train_hlas_range_m": [float(x) for x in data["hlas_range_m"][TRAIN_SNAP_IDX]],
        "test_hlan_range_m": [float(x) for x in data["hlan_range_m"][TEST_SNAP_IDX]],
        "test_hlas_range_m": [float(x) for x in data["hlas_range_m"][TEST_SNAP_IDX]],
        "models": per_m,
    }


def generate_swellex_paired_figure(summary: Dict[str, object], data: Dict[str, np.ndarray], out_dir: Path) -> None:
    """Visualize Suite B per-array paired (snap, freq) differences, HLA-N vs HLA-S diagnosis, and multi-seed spread."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(15.4, 10.6))
    paired = summary["paired_per_array_vs_diff_pe"]
    baselines = [
        (mk, lbl, col)
        for mk, lbl, col in [
            ("prior", "vs Prior", "#8c8c8c"),
            ("saga_ga", "vs SAGA/GA", "#ff7f0e"),
            ("gp_bo", "vs GP-BO+PE", "#17becf"),
            ("turbo", "vs TuRBO+PE", "#2ca02c"),
            ("pinn", "vs Pure PINN", "#9467bd"),
            ("ad_pe", "vs AD-PE", "#d62728"),
        ]
        if mk in paired
    ]

    # Panel A: VLA & TLA Per-Array Paired Differences (Diff-PE - Baseline) on Train / LFO / LRO
    ax = axes[0, 0]
    cats_a = ["train_vla", "train_tla", "lfo_vla", "lfo_tla", "lro_vla", "lro_tla"]
    lbls_a = ["Train\nVLA", "Train\nTLA", "LFO\nVLA", "LFO\nTLA", "LRO\nVLA", "LRO\nTLA"]
    xa = np.arange(len(cats_a))
    w = 0.84 / max(1, len(baselines))
    mid_b = 0.5 * (len(baselines) - 1)
    for bi, (mk, lbl, col) in enumerate(baselines):
        means = [paired[mk][c]["mean_diff"] for c in cats_a]
        errs = [1.96 * paired[mk][c]["sem_diff"] for c in cats_a]
        ax.bar(xa + (bi - mid_b) * w, means, width=w, yerr=errs, capsize=1.8, color=col, edgecolor="k", lw=0.35, alpha=0.88, label=lbl)
    ax.axhline(0.0, color="k", lw=1.0, ls="--")
    ax.set_xticks(xa); ax.set_xticklabels(lbls_a, fontsize=8.5)
    ax.set_ylim(-0.12, 0.64)
    ax.set_ylabel("Paired Diff Δ = Diff-PE − Baseline (mean ± 95% CI)")
    ax.set_title("A. Same-(Snap, Freq) Paired Diff on VLA & TLA Splits")
    ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=7.0, loc="upper left", ncol=2)

    # Panel B: Blind HLA-S vs HLA-N & HLA-LRO Per-Array Paired Differences
    ax = axes[0, 1]
    cats_b = ["hla_hlas", "hla_hlan", "hla_overall", "hla_lro_hlas", "hla_lro_hlan", "hla_lro_overall"]
    lbls_b = ["HLA (Tr)\nHLA-S", "HLA (Tr)\nHLA-N", "HLA (Tr)\nOverall", "HLA-LRO\nHLA-S", "HLA-LRO\nHLA-N", "HLA-LRO\nOverall"]
    xb = np.arange(len(cats_b))
    for bi, (mk, lbl, col) in enumerate(baselines):
        means = [paired[mk][c]["mean_diff"] for c in cats_b]
        errs = [1.96 * paired[mk][c]["sem_diff"] for c in cats_b]
        ax.bar(xb + (bi - mid_b) * w, means, width=w, yerr=errs, capsize=1.8, color=col, edgecolor="k", lw=0.35, alpha=0.88, label=lbl)
    ax.axhline(0.0, color="k", lw=1.0, ls="--")
    ax.set_xticks(xb); ax.set_xticklabels(lbls_b, fontsize=8.2)
    ax.set_ylabel("Paired Diff Δ = Diff-PE − Baseline (mean ± 95% CI)")
    ax.set_title("B. Blind Cross-Array Paired Diff: HLA-S vs HLA-N")
    ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=7.0, loc="upper right", ncol=2)

    # Panel C: Snapshot-by-Snapshot HLA-N Behavior Including Exact Official Truth (CPA @ t=46 min Collapse)
    ax = axes[1, 0]
    hla_bd = summary["hla_snap_breakdown"]
    snaps = np.array(hla_bd["train_snap_mins"])
    r_hlan = hla_bd["train_hlan_range_m"]
    xs = np.arange(len(snaps))
    styles = [
        ("official_truth_ltow89", "Official Truth (Lt=89m)", "k-", 2.2, "o"),
        ("official_truth_ltow40", "Official Truth (Lt=40m)", "k--", 1.7, "s"),
        ("prior", "Prior", "#8c8c8c", 1.4, "^"),
        ("saga_ga", "SAGA/GA", "#ff7f0e", 1.6, "D"),
        ("gp_bo", "GP-BO+PE", "#17becf", 1.6, "x"),
        ("turbo", "TuRBO+PE", "#2ca02c", 1.6, "+"),
        ("pinn", "Pure PINN", "#9467bd", 1.6, "v"),
        ("ad_pe", "AD-PE", "#d62728", 1.6, "P"),
        ("diff_pe", "Diff-PE (Ours)", "#1f77b4", 2.3, "*"),
    ]
    for mk, lbl, ls, lw, marker in styles:
        if mk in hla_bd["models"]:
            ax.plot(xs, hla_bd["models"][mk]["hlan_train_snaps"], ls, lw=lw, marker=marker, ms=6.2, label=lbl)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"t={int(tm)} min\n(r={rm:.0f} m)" for tm, rm in zip(snaps, r_hlan)], fontsize=8.5)
    ax.set_ylim(0.0, 0.48)
    ax.set_ylabel("Mean Normalized Bartlett Power (HLA-N)")
    ax.set_title("C. HLA-N Collapse at CPA (t=46 min, r=711 m) Under Exact Truth")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=6.8, loc="upper right", ncol=2)

    # Panel D: 3-Seed Stochastic Baseline Dispersion vs Deterministic AD-PE & Diff-PE
    ax = axes[1, 1]
    d_metrics = [("lfo_overall", "LFO\n(148-388Hz)"), ("lro_overall", "LRO\n(Blind Snap)"), ("hla_hlas", "Blind\nHLA-S"), ("hla_hlan", "Blind\nHLA-N")]
    xd = np.arange(len(d_metrics))
    ms_dict = summary.get("multiseed_stochastic", {})
    methods_d = [
        (mk, lbl, col)
        for mk, lbl, col in [
            ("prior", "Prior", "#b0b0b0"),
            ("saga_ga", "SAGA/GA (3s)", "#ff7f0e"),
            ("gp_bo", "GP-BO+PE (3s)", "#17becf"),
            ("turbo", "TuRBO+PE (3s)", "#2ca02c"),
            ("pinn", "PINN (3s)", "#9467bd"),
            ("ad_pe", "AD-PE", "#d62728"),
            ("diff_pe", "Diff-PE (Ours)", "#1f77b4"),
        ]
        if mk in summary
    ]
    w_d = 0.84 / max(1, len(methods_d))
    mid_d = 0.5 * (len(methods_d) - 1)
    for mi, (mk, lbl, col) in enumerate(methods_d):
        vals, stds = [], []
        for k_ms, _ in d_metrics:
            if mk in ms_dict and k_ms in ms_dict[mk]["metrics"]:
                vals.append(ms_dict[mk]["metrics"][k_ms]["mean"])
                stds.append(ms_dict[mk]["metrics"][k_ms]["std"])
            else:
                split_tag, arr_tag = k_ms.split("_")
                split_map = {"lfo": "bartlett_leave_freq_out", "lro": "bartlett_leave_range_out", "hla": "bartlett_cross_array_hla"}
                vals.append(float(summary[mk][split_map[split_tag]][arr_tag]))
                stds.append(0.0)
        ax.bar(xd + (mi - mid_d) * w_d, vals, width=w_d, yerr=stds, capsize=2.0, color=col, edgecolor="k", lw=0.35, label=lbl)
    ax.set_xticks(xd); ax.set_xticklabels([x[1] for x in d_metrics], fontsize=8.5)
    ax.set_ylim(0.0, 0.94)
    ax.set_ylabel("Normalized Bartlett Power (mean ± std)")
    ax.set_title("D. Multi-Seed Stochastic Dispersion (Seeds 2026–2028)")
    ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=6.8, loc="upper right", ncol=2)

    fig.suptitle("Stage 2 Suite B: SWellEx-96 Per-Array Paired Analysis, HLA-N CPA Diagnosis & Multi-Seed Stability", fontsize=12.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "swellex96_paired_array_diff.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 Suite B: SWellEx-96 VLA+TLA Baseline Comparisons")
    parser.add_argument(
        "--method", nargs="+", default=["all"],
        choices=["prior", "diff_pe", "saga_ga", "gp_bo", "turbo", "pinn", "ad_pe", "finalize", "replot", "all"],
    )
    args = parser.parse_args()
    sel = set(args.method)
    if "all" in sel:
        sel = {"prior", "diff_pe", "saga_ga", "gp_bo", "turbo", "pinn", "ad_pe", "finalize"}

    data = dict(np.load(REPO_ROOT / "data" / "processed" / "swellex96_s5_multiarray.npz"))
    out_dir = REPO_ROOT / "results" / "stage2"
    out_dir.mkdir(parents=True, exist_ok=True)
    final_path = out_dir / "swellex96_bench_metrics.json"

    def _part(k: str) -> Path:
        return out_dir / f"swellex_bench_part_{k}.json"

    def _save(k: str, obj: Dict) -> None:
        with open(_part(k), "w") as f:
            json.dump(obj, f, indent=2)

    if "prior" in sel:
        refs = run_swellex_prior_and_truth(data)
        for rk, rval in refs.items():
            _save(rk, rval)
            print(f"-> Saved swellex_bench_part_{rk}.json", flush=True)
    if "diff_pe" in sel:
        _save("diff_pe", run_swellex_diff_pe(data))
        print("-> Saved swellex_bench_part_diff_pe.json", flush=True)
    if "saga_ga" in sel:
        sg_runs = [run_swellex_saga(data, seed=s, max_evals=212) for s in SWELLEX_MULTISEEDS]
        sg_primary = dict(sg_runs[0])
        sg_primary["multiseed"] = _summarize_multiseed_swellex(sg_runs, SWELLEX_MULTISEEDS)
        _save("saga_ga", sg_primary)
        print("-> Saved swellex_bench_part_saga_ga.json (3 seeds)", flush=True)
    if "gp_bo" in sel:
        gp_runs = [run_swellex_gp_bo(data, seed=s, max_evals=212) for s in SWELLEX_MULTISEEDS]
        gp_primary = dict(gp_runs[0])
        gp_primary["multiseed"] = _summarize_multiseed_swellex(gp_runs, SWELLEX_MULTISEEDS)
        _save("gp_bo", gp_primary)
        print("-> Saved swellex_bench_part_gp_bo.json (3 seeds)", flush=True)
    if "turbo" in sel:
        tb_runs = [run_swellex_turbo(data, seed=s, max_evals=212) for s in SWELLEX_MULTISEEDS]
        tb_primary = dict(tb_runs[0])
        tb_primary["multiseed"] = _summarize_multiseed_swellex(tb_runs, SWELLEX_MULTISEEDS)
        _save("turbo", tb_primary)
        print("-> Saved swellex_bench_part_turbo.json (3 seeds)", flush=True)
    if "pinn" in sel:
        pn_runs = [run_swellex_pinn(data, seed=s) for s in SWELLEX_MULTISEEDS]
        pn_primary = dict(pn_runs[0])
        pn_primary["multiseed"] = _summarize_multiseed_swellex(pn_runs, SWELLEX_MULTISEEDS)
        _save("pinn", pn_primary)
        print("-> Saved swellex_bench_part_pinn.json (3 seeds)", flush=True)
    if "ad_pe" in sel:
        _save("ad_pe", run_swellex_ad_pe(data, seed=2026))
        print("-> Saved swellex_bench_part_ad_pe.json", flush=True)

    if "finalize" in sel:
        existing: Dict[str, object] = {}
        if final_path.exists():
            with open(final_path, "r") as f:
                existing = json.load(f)

        def _load_or_existing(k: str) -> Dict[str, object]:
            p = _part(k)
            if p.exists():
                with open(p, "r") as f:
                    return json.load(f)
            if k in existing:
                return existing[k]
            raise FileNotFoundError(f"Missing {p} and not found in {final_path}")

        prior_entry = _load_or_existing("prior")
        diff_entry = _load_or_existing("diff_pe")
        saga_entry = _load_or_existing("saga_ga")
        gp_entry = _load_or_existing("gp_bo")
        tb_entry = _load_or_existing("turbo")
        pinn_entry = _load_or_existing("pinn")
        ad_pe_entry = _load_or_existing("ad_pe")

        summary: Dict[str, object] = {
            "prior": prior_entry,
            "saga_ga": saga_entry,
            "gp_bo": gp_entry,
            "turbo": tb_entry,
            "pinn": pinn_entry,
            "ad_pe": ad_pe_entry,
            "diff_pe": diff_entry,
        }
        for truth_k in ("official_truth_ltow40", "official_truth_ltow89"):
            if _part(truth_k).exists() or truth_k in existing:
                summary[truth_k] = _load_or_existing(truth_k)

        summary["paired_per_array_vs_diff_pe"] = {
            mk: _paired_array_stats(diff_entry, summary[mk])
            for mk in ["prior", "saga_ga", "gp_bo", "turbo", "pinn", "ad_pe"]
        }
        summary["paired_per_array_bo_vs_saga"] = {
            "gp_bo_vs_saga_ga": _paired_array_stats(gp_entry, saga_entry),
            "turbo_vs_saga_ga": _paired_array_stats(tb_entry, saga_entry),
            "turbo_vs_gp_bo": _paired_array_stats(tb_entry, gp_entry),
        }
        summary["hla_snap_breakdown"] = _compute_hla_snap_breakdown(summary, data)
        summary["multiseed_seeds"] = SWELLEX_MULTISEEDS
        summary["multiseed_stochastic"] = {}
        existing_ms = existing.get("multiseed_stochastic", {}) if isinstance(existing, dict) else {}
        for mk in ["saga_ga", "gp_bo", "turbo", "pinn"]:
            if isinstance(summary[mk], dict) and "multiseed" in summary[mk]:
                summary["multiseed_stochastic"][mk] = summary[mk]["multiseed"]
            elif mk in existing_ms:
                summary["multiseed_stochastic"][mk] = existing_ms[mk]

        with open(final_path, "w") as f:
            json.dump(summary, f, indent=2)
        generate_swellex_bench_figure(summary, data, out_dir)
        generate_swellex_paired_figure(summary, data, out_dir)

        print("\n=== SUITE B: REAL SWELLEX-96 (VLA+TLA) BASELINE SUMMARY ===", flush=True)
        for mk in ["prior", "saga_ga", "gp_bo", "turbo", "pinn", "ad_pe", "diff_pe", "official_truth_ltow40", "official_truth_ltow89"]:
            if mk not in summary:
                continue
            m = summary[mk]
            b_tr = m["bartlett_train"]["overall"]
            b_lfo = m["bartlett_leave_freq_out"]["overall"]
            b_lro = m["bartlett_leave_range_out"]["overall"]
            b_hla = m["bartlett_cross_array_hla"]["overall"]
            b_hn = m["bartlett_cross_array_hla"]["hlan"]
            b_hs = m["bartlett_cross_array_hla"]["hlas"]
            print(
                f"  {mk:22s} | evals={m.get('n_forward_evals', 0):4d} t={m.get('elapsed_s', 0.0):5.1f}s | "
                f"SSP={m['ssp_rmse_ms']:.3f} | TLA={m['tla_tilt_deg']:.2f}deg | "
                f"Train/LFO/LRO/HLA=({b_tr:.3f}/{b_lfo:.3f}/{b_lro:.3f}/{b_hla:.3f}) "
                f"[HLA-N={b_hn:.3f}, HLA-S={b_hs:.3f}]",
                flush=True,
            )

    if "replot" in sel:
        with open(final_path, "r") as f:
            summary = json.load(f)
        generate_swellex_bench_figure(summary, data, out_dir)
        generate_swellex_paired_figure(summary, data, out_dir)
        print("-> Replotted Suite B figures from swellex96_bench_metrics.json", flush=True)


if __name__ == "__main__":
    main()
