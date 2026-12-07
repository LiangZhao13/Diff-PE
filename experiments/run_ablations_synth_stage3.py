"""Stage 3 Suite A: Controlled Component Ablations, 9-pt Bragg Scan, and UQ Strategy Comparison.

Evaluates isolated single-axis ablations of Diff-PE on the Zero-Inverse-Crime 2D slope-knoll + front
benchmark (`data/processed/synth_slope_front.npz`):
  1. Architecture & Physical Priors: `wo_siren`, `1d_eof_only`, `wo_hamilton`
  2. Mismatch & Loss Engineering: `wo_mismatch`, `wo_residual_s4`, `wo_w1_env`, `single_stage_broadband`
  3. Non-convex Thickness Scan Density: `dense_bragg_9pt` across seeds [2026, 2028, 2029] vs Stage 2 5-pt
  4. Bayesian UQ Ablation: `Preconditioned SVGD` vs `Unpreconditioned SVGD` vs `Diagonal Laplace` +
     7x7 physical parameter posterior correlation matrix.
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

from diff_pe.benchmarks.synthetic_env import (
    build_multiseed_synthetic_trial,
    compute_reference_clean_pressures,
    generate_synthetic_slope_front_benchmark,
)
from diff_pe.inference.bayesian_uq import (
    SVGDSampler,
    compute_diagonal_laplace_std,
    summarize_posterior,
)
from diff_pe.losses.hybrid_loss import bartlett_csdm_loss, wasserstein_1d_loss
from diff_pe.models.inr import GeoacousticFieldINR, PhysicsRegularizedSSP
from diff_pe.models.mismatch import StructuredArrayMismatch
from diff_pe.models.priors import PhysicsPriors
from diff_pe.solver.medium import WaveguideGrid, build_soft_layered_medium
from diff_pe.solver.pe_solver import DiffPESolver
from experiments.run_synthetic_stage2 import (
    CDTYPE,
    RDTYPE,
    _geo_spec_from_data,
    run_diff_pe_method,
)

CACHE_PATH = REPO_ROOT / "data" / "processed" / "synth_slope_front.npz"
STAGE2_METRICS_PATH = REPO_ROOT / "results" / "stage2" / "synth_metrics.json"
STAGE2_MULTISEED_PATH = REPO_ROOT / "results" / "stage2" / "synth_multiseed_metrics.json"
OUT_DIR = REPO_ROOT / "results" / "stage3"
MAP_CKPT_PATH = OUT_DIR / "synth_ablation_part_map.pt"

STRUCTURAL_VARIANTS: Dict[str, Dict[str, object]] = {
    "wo_siren": {
        "name": "wo_siren",
        "label": "w/o SIREN",
        "use_siren": False,
        "range_dependent": True,
        "w_hamilton": 0.50,
        "learn_mismatch": True,
        "enable_residual_s4": True,
        "use_w1_env": True,
        "single_stage": False,
    },
    "1d_eof_only": {
        "name": "1d_eof_only",
        "label": "1D EOF Only",
        "use_siren": False,
        "range_dependent": False,
        "w_hamilton": 0.50,
        "learn_mismatch": True,
        "enable_residual_s4": True,
        "use_w1_env": True,
        "single_stage": False,
    },
    "wo_hamilton": {
        "name": "wo_hamilton",
        "label": "w/o Hamilton",
        "use_siren": True,
        "range_dependent": True,
        "w_hamilton": 0.0,
        "learn_mismatch": True,
        "enable_residual_s4": True,
        "use_w1_env": True,
        "single_stage": False,
    },
    "wo_mismatch": {
        "name": "wo_mismatch",
        "label": "w/o Mismatch",
        "use_siren": True,
        "range_dependent": True,
        "w_hamilton": 0.50,
        "learn_mismatch": False,
        "enable_residual_s4": True,
        "use_w1_env": True,
        "single_stage": False,
    },
    "wo_residual_s4": {
        "name": "wo_residual_s4",
        "label": "w/o Residual S4",
        "use_siren": True,
        "range_dependent": True,
        "w_hamilton": 0.50,
        "learn_mismatch": True,
        "enable_residual_s4": False,
        "use_w1_env": True,
        "single_stage": False,
    },
    "wo_w1_env": {
        "name": "wo_w1_env",
        "label": "w/o W1 Env",
        "use_siren": True,
        "range_dependent": True,
        "w_hamilton": 0.50,
        "learn_mismatch": True,
        "enable_residual_s4": True,
        "use_w1_env": False,
        "single_stage": False,
    },
    "single_stage_broadband": {
        "name": "single_stage_broadband",
        "label": "Single-Stage",
        "use_siren": True,
        "range_dependent": True,
        "w_hamilton": 0.50,
        "learn_mismatch": True,
        "enable_residual_s4": True,
        "use_w1_env": True,
        "single_stage": True,
    },
}

PHYS_NAMES = ["h_sed", "c_sed_top", "rho_sed", "alpha_sed", "c_mud_top", "vla_tilt_deg", "tla_tilt_deg"]
BRAGG_SEEDS = [2026, 2028, 2029]
H1_SCAN_9PT = [11.0, 14.0, 17.0, 20.0, 23.0, 26.0, 29.0, 32.0, 35.0]


def _strip_large(d: Dict[str, object]) -> Dict[str, object]:
    out = {k: v for k, v in d.items() if k != "ssp_anom_2d"}
    if isinstance(out.get("uq"), dict):
        out["uq"] = {k: v for k, v in out["uq"].items() if k != "ssp_2d_std"}
    return out


def _part_path(name: str) -> Path:
    return OUT_DIR / f"synth_ablation_part_{name}.json"


def _save_part(name: str, payload: Dict[str, object]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(_part_path(name), "w") as f:
        json.dump(payload, f, indent=2)


def run_structural_variant(vname: str, data: Dict[str, np.ndarray], grid: WaveguideGrid, seed: int = 2026) -> Dict[str, object]:
    cfg = dict(STRUCTURAL_VARIANTS[vname])
    print(f"\n================ [Stage 3 Suite A] Ablation: {vname} ================", flush=True)
    res = _strip_large(run_diff_pe_method(data, grid, seed=seed, run_uq=False, ablation=cfg))
    _save_part(vname, res)
    return res


def run_dense_bragg_9pt(base_data: Dict[str, np.ndarray], grid: WaveguideGrid) -> Dict[str, object]:
    print("\n================ [Stage 3 Suite A] Bragg Scan Density: 9-pt on Seeds [2026, 2028, 2029] ================", flush=True)
    clean_ref = compute_reference_clean_pressures(seed=2026)
    per_seed: Dict[str, object] = {}
    for sd in BRAGG_SEEDS:
        trial_data, _ = build_multiseed_synthetic_trial(base_data, clean_ref, sd)
        ab = {"name": f"dense_bragg_9pt_s{sd}", "h1_scan_cands": H1_SCAN_9PT}
        res = _strip_large(run_diff_pe_method(trial_data, grid, seed=sd, run_uq=False, ablation=ab))
        per_seed[str(sd)] = res
    payload = {
        "h1_scan_cands_9pt": H1_SCAN_9PT,
        "seeds": BRAGG_SEEDS,
        "per_seed": per_seed,
    }
    _save_part("dense_bragg_9pt", payload)
    return payload


def _build_uq_context(data: Dict[str, np.ndarray], grid: WaveguideGrid):
    if not MAP_CKPT_PATH.exists():
        print("\n[Stage 3 Suite A] Generating shared Full Diff-PE MAP checkpoint for UQ comparison...", flush=True)
        run_diff_pe_method(data, grid, seed=2026, run_uq=False, ablation=None, save_map_path=MAP_CKPT_PATH)

    ckpt = torch.load(MAP_CKPT_PATH, map_location="cpu", weights_only=False)
    all_freqs = data["freqs"]
    z = grid.z_coords(torch.device("cpu"), RDTYPE)
    r_steps = grid.r_coords(torch.device("cpu"), RDTYPE)[:-1]
    h_bathy = torch.tensor(data["h_bathy_inv"], dtype=RDTYPE)
    inits = {str(k): float(v) for k, v in zip(data["init_names"], data["init_vals"])}

    ssp = PhysicsRegularizedSSP(
        data["z_eof"], data["c_bg"], data["eof_basis"], data["eof_stds"],
        r_max=4200.0, z_max_water=210.0, range_dependent=True, n_range_modes=2,
        use_neural_residual=True, max_res_ms=5.0, dtype=RDTYPE,
    )
    geo = GeoacousticFieldINR(_geo_spec_from_data(data), r_max=4200.0, range_dependent=True, n_range_modes=2, dtype=RDTYPE)
    mismatch = StructuredArrayMismatch(
        vla_tilt_init_deg=inits["vla_tilt_deg"], tla_tilt_init_deg=inits["tla_tilt_deg"],
        tla_tilt_bounds_deg=(25.0, 70.0), learn_vla_tilt=True, learn_tla_tilt=True, dtype=RDTYPE,
    )
    ssp.load_state_dict(ckpt["ssp"])
    geo.load_state_dict(ckpt["geo"])
    mismatch.load_state_dict(ckpt["mismatch"])

    f_uq = [0, 1, 2]
    solver_uq = DiffPESolver(
        all_freqs[f_uq], z, dr=grid.dr, n_steps=grid.n_r, c0=1500.0,
        n_pade=4, theta_rot=0.05, checkpoint_chunk=200, dtype=CDTYPE,
    )
    priors_uq = PhysicsPriors(
        w_eof=1.0, w_eof_range=0.8, w_res_norm=0.45, w_hamilton=0.80,
        hamilton_sigma_rho=0.14, w_geo_range=0.40, w_geo_prior=0.04,
    )

    z_vla_nom = torch.tensor(data["vla_depths"], dtype=RDTYPE)
    r_vla0 = torch.tensor([float(data["vla_r0"])], dtype=RDTYPE)
    s_tla = torch.tensor(data["tla_s_along"], dtype=RDTYPE)
    r_tla0 = torch.tensor([float(data["tla_r0"])], dtype=RDTYPE)
    z_tla_anch = float(data["tla_z_anch"])
    u_sa = torch.tensor([[1.0, 0.0]], dtype=RDTYPE)

    eof_z_map = ssp.eof_z.detach().clone()
    eof_r_map = ssp.eof_range_coeffs.detach().clone()
    geo_u_map = geo.u_global.detach().clone()
    vla_e_map = mismatch.vla_tilt_en.detach()[0:1].clone()
    tla_u_map = mismatch.tla_tilt_u.detach().view(1).clone()

    theta_map = torch.cat([eof_z_map, eof_r_map[:2, 0], geo_u_map, vla_e_map, tla_u_map])
    scales_precond = torch.tensor([0.7] * 4 + [0.6] * 2 + [0.35] * 6 + [0.9, 0.35], dtype=RDTYPE)

    Rv = torch.tensor(data["vla_csdms"][f_uq], dtype=CDTYPE)
    Rt = torch.tensor(data["tla_csdms"][f_uq], dtype=CDTYPE)
    lv = torch.tensor(data["vla_eig_max"][f_uq], dtype=RDTYPE)
    lt = torch.tensor(data["tla_eig_max"][f_uq], dtype=RDTYPE)
    iv = torch.clamp(torch.diagonal(Rv, dim1=-2, dim2=-1).real, min=1e-20)
    it = torch.clamp(torch.diagonal(Rt, dim1=-2, dim2=-1).real, min=1e-20)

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
            lb_v, _ = bartlett_csdm_loss(pv, Rv, eig_max=lv)
            lb_t, _ = bartlett_csdm_loss(pt, Rt, eig_max=lt)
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

    water_mask = z.numpy()[None, :] <= (data["h_bathy_inv"][:, None] - 2.0)
    c_true_2d = data["c_true_2d"]
    truth_map = {str(k): float(v) for k, v in zip(data["truth_names"], data["truth_vals"])}

    def _decode(samples: torch.Tensor) -> Dict[str, object]:
        ssp_2d_samples = []
        phys_samples = []
        with torch.no_grad():
            for pv in samples:
                ssp.eof_z.copy_(pv[0:4])
                ssp.eof_range_coeffs[:2, 0].copy_(pv[4:6])
                geo.u_global.copy_(pv[6:12])
                mismatch.vla_tilt_en[0].copy_(pv[12])
                mismatch.tla_tilt_u.copy_(pv[13])
                cw_p, _ = ssp(r_steps, z)
                gg = geo.forward_global()
                ssp_2d_samples.append(cw_p.numpy())
                phys_samples.append([
                    float(gg["h_sed"].item()),
                    float(gg["c_sed_top"].item()),
                    float(gg["rho_sed"].item()),
                    float(gg["alpha_sed"].item()),
                    float(gg["c_mud_top"].item()),
                    float(mismatch.vla_tilt_en[0].item()),
                    float(mismatch.tla_tilt_deg().item()),
                ])
            ssp.eof_z.copy_(eof_z_map)
            ssp.eof_range_coeffs.copy_(eof_r_map)
            geo.u_global.copy_(geo_u_map)
            mismatch.vla_tilt_en[0].copy_(vla_e_map[0])
            mismatch.tla_tilt_u.copy_(tla_u_map[0])

        ssp_arr = np.asarray(ssp_2d_samples)
        phys_arr = np.asarray(phys_samples)
        ssp_sum = summarize_posterior(ssp_arr, hpd_prob=0.95)
        phys_sum = summarize_posterior(phys_arr, hpd_prob=0.95)
        geo_cov = float(np.mean([
            (truth_map[nm] >= phys_sum["ci_low"][i]) and (truth_map[nm] <= phys_sum["ci_high"][i])
            for i, nm in enumerate(PHYS_NAMES)
        ]))
        std_col = np.std(phys_arr, axis=0)
        if np.any(std_col < 1e-12):
            corr = np.eye(len(PHYS_NAMES), dtype=np.float64)
            valid = std_col >= 1e-12
            if np.sum(valid) >= 2:
                corr[np.ix_(valid, valid)] = np.corrcoef(phys_arr[:, valid].T)
        else:
            corr = np.corrcoef(phys_arr.T)
        corr = np.nan_to_num(corr, nan=0.0)
        return {
            "n_samples": int(len(samples)),
            "ssp_2d_mean_std_ms": float(np.mean(ssp_sum["std"][water_mask])),
            "ssp_2d_95_coverage": float(np.mean((c_true_2d[water_mask] >= ssp_sum["ci_low"][water_mask]) & (c_true_2d[water_mask] <= ssp_sum["ci_high"][water_mask]))),
            "geo_tilt_95_coverage": geo_cov,
            "posterior": {
                nm: {
                    "mean": float(phys_sum["mean"][i]),
                    "std": float(phys_sum["std"][i]),
                    "ci_low": float(phys_sum["ci_low"][i]),
                    "ci_high": float(phys_sum["ci_high"][i]),
                    "truth": float(truth_map[nm]),
                    "covered": bool((truth_map[nm] >= phys_sum["ci_low"][i]) and (truth_map[nm] <= phys_sum["ci_high"][i])),
                }
                for i, nm in enumerate(PHYS_NAMES)
            },
            "corr_matrix": corr.tolist(),
        }

    return theta_map, scales_precond, _neg_log_prob, _decode


def run_uq_precond_and_laplace(data: Dict[str, np.ndarray], grid: WaveguideGrid) -> Dict[str, object]:
    print("\n================ [Stage 3 Suite A] UQ Comparison: Preconditioned SVGD vs Diagonal Laplace ================", flush=True)
    theta_map, scales_precond, _neg_log_prob, _decode = _build_uq_context(data, grid)

    grad_count = [0]

    def _lp_and_grad(vec: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        grad_count[0] += 1
        v = vec.detach().requires_grad_(True)
        nll = _neg_log_prob(v)
        g = torch.autograd.grad(nll, v)[0]
        return -nll.detach(), -g.detach()

    t0 = time.time()
    sampler = SVGDSampler(_lp_and_grad, dim=theta_map.numel(), scales=scales_precond, dtype=RDTYPE)
    particles, svgd_info = sampler.sample(theta_map, n_particles=12, n_iters=10, init_std=0.45, lr=0.10, seed=42, verbose=True)
    t_svgd = time.time() - t0
    svgd_res = _decode(particles)
    svgd_res["method"] = "preconditioned_svgd"
    svgd_res["elapsed_s"] = float(t_svgd)
    svgd_res["n_grad_evals"] = int(grad_count[0])
    svgd_res["svgd_info"] = svgd_info

    # Diagonal Laplace + 200-sample MC projection to physical + 2D SSP space
    lap_grad_count = [0]

    def _nll_counted(vec: torch.Tensor) -> torch.Tensor:
        lap_grad_count[0] += 1
        return _neg_log_prob(vec)

    t1 = time.time()
    lap_stds = compute_diagonal_laplace_std(_nll_counted, theta_map, fd_eps=1e-2)
    gen = torch.Generator().manual_seed(2026)
    lap_samples = theta_map.unsqueeze(0) + lap_stds.unsqueeze(0) * torch.randn((200, theta_map.numel()), generator=gen, dtype=RDTYPE)
    lap_res = _decode(lap_samples)
    t_lap = time.time() - t1
    lap_res["method"] = "diagonal_laplace"
    lap_res["elapsed_s"] = float(t_lap)
    lap_res["n_grad_evals"] = int(lap_grad_count[0])
    lap_res["laplace_latent_std_mean"] = float(torch.mean(lap_stds).item())
    lap_res["laplace_latent_stds"] = [float(x) for x in lap_stds.tolist()]

    payload = {
        "preconditioned_svgd": svgd_res,
        "diagonal_laplace": lap_res,
    }
    _save_part("uq_precond_laplace", payload)
    return payload


def run_uq_unpreconditioned(data: Dict[str, np.ndarray], grid: WaveguideGrid) -> Dict[str, object]:
    print("\n================ [Stage 3 Suite A] UQ Comparison: Unpreconditioned SVGD ================", flush=True)
    theta_map, _, _neg_log_prob, _decode = _build_uq_context(data, grid)
    scales_iso = torch.ones_like(theta_map)
    grad_count = [0]

    def _lp_and_grad(vec: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        grad_count[0] += 1
        v = vec.detach().requires_grad_(True)
        nll = _neg_log_prob(v)
        g = torch.autograd.grad(nll, v)[0]
        return -nll.detach(), -g.detach()

    t0 = time.time()
    sampler = SVGDSampler(_lp_and_grad, dim=theta_map.numel(), scales=scales_iso, dtype=RDTYPE)
    particles, svgd_info = sampler.sample(theta_map, n_particles=12, n_iters=10, init_std=0.45, lr=0.10, seed=42, verbose=True)
    t_un = time.time() - t0
    un_res = _decode(particles)
    un_res["method"] = "unpreconditioned_svgd"
    un_res["elapsed_s"] = float(t_un)
    un_res["n_grad_evals"] = int(grad_count[0])
    un_res["svgd_info"] = svgd_info

    payload = {"unpreconditioned_svgd": un_res}
    _save_part("uq_unprecond", payload)
    return payload


def finalize_synth_stage3() -> Dict[str, object]:
    with open(STAGE2_METRICS_PATH) as f:
        full_entry = _strip_large(json.load(f)["diff_pe"])
    with open(STAGE2_MULTISEED_PATH) as f:
        ms2 = json.load(f)

    ablations: Dict[str, Dict[str, object]] = {}
    for vname in STRUCTURAL_VARIANTS:
        p = _part_path(vname)
        if not p.exists():
            raise FileNotFoundError(f"Missing Suite A ablation part: {p}")
        with open(p) as f:
            ablations[vname] = json.load(f)

    delta_keys = [
        "ssp_2d_rmse_ms", "ssp_front_rmse_ms", "ssp_mean_profile_rmse_ms", "tl_2d_rmse_db",
        "bartlett_train", "bartlett_lfo", "bartlett_lro",
        "h_sed_err_m", "c_sed_top_err_ms", "rho_sed_err", "alpha_sed_err", "c_mud_top_err_ms",
        "h_sed_r_rmse_m", "c_sed_top_r_rmse_ms", "hamilton_residual",
        "vla_tilt_err_deg", "tla_tilt_err_deg", "residual_rel_norm", "elapsed_s", "n_forward_evals",
    ]
    deltas_vs_full: Dict[str, Dict[str, float]] = {}
    for vname, res in ablations.items():
        deltas_vs_full[vname] = {k: float(res[k]) - float(full_entry[k]) for k in delta_keys}

    with open(_part_path("dense_bragg_9pt")) as f:
        bragg_9pt = json.load(f)
    bragg_cmp: Dict[str, object] = {}
    for sd in BRAGG_SEEDS:
        s_str = str(sd)
        b5 = _strip_large(ms2["trials"][s_str]["methods"]["diff_pe"])
        b9 = bragg_9pt["per_seed"][s_str]
        bragg_cmp[s_str] = {
            "scan_5pt": {
                "h_sed_est_m": float(b5["geo_map"]["h_sed"]),
                "h_sed_err_m": float(b5["h_sed_err_m"]),
                "c_sed_top_err_ms": float(b5["c_sed_top_err_ms"]),
                "tl_2d_rmse_db": float(b5["tl_2d_rmse_db"]),
                "bartlett_train": float(b5["bartlett_train"]),
                "bartlett_lfo": float(b5["bartlett_lfo"]),
                "bartlett_lro": float(b5["bartlett_lro"]),
                "n_forward_evals": int(b5["n_forward_evals"]),
                "elapsed_s": float(b5["elapsed_s"]),
            },
            "scan_9pt": {
                "h_sed_est_m": float(b9["geo_map"]["h_sed"]),
                "h_sed_err_m": float(b9["h_sed_err_m"]),
                "c_sed_top_err_ms": float(b9["c_sed_top_err_ms"]),
                "tl_2d_rmse_db": float(b9["tl_2d_rmse_db"]),
                "bartlett_train": float(b9["bartlett_train"]),
                "bartlett_lfo": float(b9["bartlett_lfo"]),
                "bartlett_lro": float(b9["bartlett_lro"]),
                "n_forward_evals": int(b9["n_forward_evals"]),
                "elapsed_s": float(b9["elapsed_s"]),
            },
        }
    bragg_summary = {
        "h_sed_err_5pt_mean_m": float(np.mean([bragg_cmp[str(s)]["scan_5pt"]["h_sed_err_m"] for s in BRAGG_SEEDS])),
        "h_sed_err_9pt_mean_m": float(np.mean([bragg_cmp[str(s)]["scan_9pt"]["h_sed_err_m"] for s in BRAGG_SEEDS])),
        "c_sed_top_err_5pt_mean_ms": float(np.mean([bragg_cmp[str(s)]["scan_5pt"]["c_sed_top_err_ms"] for s in BRAGG_SEEDS])),
        "c_sed_top_err_9pt_mean_ms": float(np.mean([bragg_cmp[str(s)]["scan_9pt"]["c_sed_top_err_ms"] for s in BRAGG_SEEDS])),
        "tl_2d_rmse_5pt_mean_db": float(np.mean([bragg_cmp[str(s)]["scan_5pt"]["tl_2d_rmse_db"] for s in BRAGG_SEEDS])),
        "tl_2d_rmse_9pt_mean_db": float(np.mean([bragg_cmp[str(s)]["scan_9pt"]["tl_2d_rmse_db"] for s in BRAGG_SEEDS])),
        "n_fwd_5pt_mean": float(np.mean([bragg_cmp[str(s)]["scan_5pt"]["n_forward_evals"] for s in BRAGG_SEEDS])),
        "n_fwd_9pt_mean": float(np.mean([bragg_cmp[str(s)]["scan_9pt"]["n_forward_evals"] for s in BRAGG_SEEDS])),
    }

    with open(_part_path("uq_precond_laplace")) as f:
        uq_pl = json.load(f)
    with open(_part_path("uq_unprecond")) as f:
        uq_un = json.load(f)

    uq_comparison = {
        "preconditioned_svgd": uq_pl["preconditioned_svgd"],
        "unpreconditioned_svgd": uq_un["unpreconditioned_svgd"],
        "diagonal_laplace": uq_pl["diagonal_laplace"],
    }

    summary = {
        "full": full_entry,
        "ablations": ablations,
        "deltas_vs_full": deltas_vs_full,
        "bragg_scan_comparison": {
            "seeds": BRAGG_SEEDS,
            "h1_scan_cands_9pt": H1_SCAN_9PT,
            "per_seed": bragg_cmp,
            "summary": bragg_summary,
        },
        "uq_comparison": uq_comparison,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "ablation_synth_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)

    plot_synth_ablations(summary, OUT_DIR)
    plot_uq_comparison(summary, OUT_DIR)
    return summary


def plot_synth_ablations(summary: Dict[str, object], out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.4, 10.8))
    vnames = list(STRUCTURAL_VARIANTS.keys())
    vlabels = [str(STRUCTURAL_VARIANTS[v]["label"]) for v in vnames]
    deltas = summary["deltas_vs_full"]
    y = np.arange(len(vnames))

    # Panel A: 2D Environmental & TL Degradation (Delta vs Full, lower is better so >0 means ablation hurt)
    ax = axes[0, 0]
    h = 0.25
    d_ssp = [deltas[v]["ssp_2d_rmse_ms"] for v in vnames]
    d_front = [deltas[v]["ssp_front_rmse_ms"] for v in vnames]
    d_tl = [deltas[v]["tl_2d_rmse_db"] for v in vnames]
    ax.barh(y - h, d_ssp, height=h, color="#1f77b4", edgecolor="k", lw=0.4, label="Δ 2D SSP RMSE (m/s)")
    ax.barh(y, d_front, height=h, color="#ff7f0e", edgecolor="k", lw=0.4, label="Δ Front SSP RMSE (m/s)")
    ax.barh(y + h, d_tl, height=h, color="#d62728", edgecolor="k", lw=0.4, label="Δ 2D TL RMSE (dB)")
    ax.axvline(0.0, color="k", lw=1.0, ls="--")
    ax.set_yticks(y); ax.set_yticklabels(vlabels, fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlabel("Δ = Ablation − Full  (> 0 indicates degradation)")
    ax.set_title("A. Suite A Field & TL Error Shifts vs Full Diff-PE")
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend(fontsize=8.0, loc="upper right")

    # Panel B: Geoacoustic, Hamilton & Tilt Error Shifts
    ax = axes[0, 1]
    h_b = 0.21
    d_h1 = [deltas[v]["h_sed_err_m"] for v in vnames]
    d_c1 = [deltas[v]["c_sed_top_err_ms"] / 10.0 for v in vnames]
    d_ham = [deltas[v]["hamilton_residual"] * 100.0 for v in vnames]
    d_tla = [deltas[v]["tla_tilt_err_deg"] for v in vnames]
    ax.barh(y - 1.5 * h_b, d_h1, height=h_b, color="#2ca02c", edgecolor="k", lw=0.4, label="Δ |h1 err| (m)")
    ax.barh(y - 0.5 * h_b, d_c1, height=h_b, color="#9467bd", edgecolor="k", lw=0.4, label="Δ |c1 err| / 10 (m/s)")
    ax.barh(y + 0.5 * h_b, d_ham, height=h_b, color="#8c564b", edgecolor="k", lw=0.4, label="Δ Hamilton ×100 (g/cc)")
    ax.barh(y + 1.5 * h_b, d_tla, height=h_b, color="#e377c2", edgecolor="k", lw=0.4, label="Δ |TLA tilt err| (deg)")
    ax.axvline(0.0, color="k", lw=1.0, ls="--")
    ax.set_yticks(y); ax.set_yticklabels(vlabels, fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlabel("Δ = Ablation − Full  (> 0 indicates larger error / violation)")
    ax.set_title("B. Geoacoustic, Hamilton & Array Tilt Degradation")
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend(fontsize=7.6, loc="lower right")

    # Panel C: Acoustic Bartlett Shifts on Train / LFO / LRO
    ax = axes[1, 0]
    d_tr = [deltas[v]["bartlett_train"] for v in vnames]
    d_lfo = [deltas[v]["bartlett_lfo"] for v in vnames]
    d_lro = [deltas[v]["bartlett_lro"] for v in vnames]
    ax.barh(y - h, d_tr, height=h, color="#17becf", edgecolor="k", lw=0.4, label="Δ Bartlett Train")
    ax.barh(y, d_lfo, height=h, color="#1f77b4", edgecolor="k", lw=0.4, label="Δ Bartlett LFO")
    ax.barh(y + h, d_lro, height=h, color="#bcbd22", edgecolor="k", lw=0.4, label="Δ Bartlett LRO")
    ax.axvline(0.0, color="k", lw=1.0, ls="--")
    ax.set_yticks(y); ax.set_yticklabels(vlabels, fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlabel("Δ = Ablation − Full  (< 0 indicates acoustic loss)")
    ax.set_title("C. Acoustic In-Sample & Blind Generalization Shifts")
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend(fontsize=8.0, loc="upper left")

    # Panel D: Bragg 5-Point vs 9-Point Scan Across Seeds [2026, 2028, 2029]
    ax = axes[1, 1]
    br = summary["bragg_scan_comparison"]["per_seed"]
    xs = np.arange(len(BRAGG_SEEDS))
    w = 0.32
    err_5 = [br[str(s)]["scan_5pt"]["h_sed_err_m"] for s in BRAGG_SEEDS]
    err_9 = [br[str(s)]["scan_9pt"]["h_sed_err_m"] for s in BRAGG_SEEDS]
    b5 = ax.bar(xs - w / 2, err_5, width=w, color="#ff7f0e", edgecolor="k", lw=0.5, label="5-pt Bragg Scan (Stage 2)")
    b9 = ax.bar(xs + w / 2, err_9, width=w, color="#1f77b4", edgecolor="k", lw=0.5, label="9-pt Bragg Scan (Stage 3)")
    for rect, s in zip(b5, BRAGG_SEEDS):
        est = br[str(s)]["scan_5pt"]["h_sed_est_m"]
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.35, f"{est:.1f}m", ha="center", va="bottom", fontsize=7.8)
    for rect, s in zip(b9, BRAGG_SEEDS):
        est = br[str(s)]["scan_9pt"]["h_sed_est_m"]
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.35, f"{est:.1f}m", ha="center", va="bottom", fontsize=7.8)
    ymax = max(max(err_5), max(err_9))
    ax.set_ylim(0.0, ymax * 1.24)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"Seed {s}\n(truth h1=23.0m)" for s in BRAGG_SEEDS], fontsize=8.8)
    ax.set_ylabel("|h_sed − 23.0| Error (m)")
    ax.set_title("D. Bragg-Sidelobe Escape: 5-pt vs 9-pt h_sed Scan")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8.2, loc="upper left")

    fig.suptitle("Stage 3 Suite A: Controlled Component Ablations & Bragg Scan Density", fontsize=13.0, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "ablation_synth_suiteA.png", dpi=180)
    plt.close(fig)


def plot_uq_comparison(summary: Dict[str, object], out_dir: Path) -> None:
    uqc = summary["uq_comparison"]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4))

    # Panel A: Calibration Coverage & Spread
    ax = axes[0]
    mkeys = [("preconditioned_svgd", "Precond SVGD", "#1f77b4"), ("unpreconditioned_svgd", "Unprecond SVGD", "#ff7f0e"), ("diagonal_laplace", "Diag Laplace", "#2ca02c")]
    x = np.arange(len(mkeys))
    w = 0.28
    ssp_cov = [100.0 * uqc[mk]["ssp_2d_95_coverage"] for mk, _, _ in mkeys]
    geo_cov = [100.0 * uqc[mk]["geo_tilt_95_coverage"] for mk, _, _ in mkeys]
    b1 = ax.bar(x - w / 2, ssp_cov, width=w, color="#1f77b4", edgecolor="k", lw=0.5, label="2D SSP 95% Cov (%)")
    b2 = ax.bar(x + w / 2, geo_cov, width=w, color="#9467bd", edgecolor="k", lw=0.5, label="7D Geo+Tilt 95% Cov (%)")
    ax.axhline(95.0, color="k", ls="--", lw=1.0, label="Nominal 95%")
    for rect, (mk, _, _) in zip(b1, mkeys):
        ge = uqc[mk]["n_grad_evals"]
        ms = uqc[mk]["ssp_2d_mean_std_ms"]
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.5, f"{rect.get_height():.1f}%\n({ms:.2f}m/s)", ha="center", va="bottom", fontsize=7.2)
    for rect, (mk, _, _) in zip(b2, mkeys):
        ge = uqc[mk]["n_grad_evals"]
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.5, f"{rect.get_height():.1f}%\n({ge}g)", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{lbl}\n({uqc[mk]['n_grad_evals']} grads, {uqc[mk]['elapsed_s']:.0f}s)" for mk, lbl, _ in mkeys], fontsize=8.0)
    ax.set_ylim(0.0, 134.0)
    ax.set_ylabel("Empirical 95% Equal-Tailed Coverage (%)")
    ax.set_title("A. UQ Calibration vs Gradient Budget")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=7.3, loc="upper center", ncol=2)

    # Panel B: Normalized 95% Equal-Tailed Physical CIs
    ax = axes[1]
    lbl_map = {"h_sed": "h1", "c_sed_top": "c1", "rho_sed": "rho1", "alpha_sed": "alpha1", "c_mud_top": "c2", "vla_tilt_deg": "VLA tilt", "tla_tilt_deg": "TLA tilt"}
    yp = np.arange(len(PHYS_NAMES))
    for off, (mk, lbl, col) in zip([-0.22, 0.0, 0.22], mkeys):
        post = uqc[mk]["posterior"]
        means, elo, ehi = [], [], []
        for k in PHYS_NAMES:
            p = post[k]
            tr = p["truth"]
            means.append(p["mean"] / tr)
            elo.append((p["mean"] - p["ci_low"]) / tr)
            ehi.append((p["ci_high"] - p["mean"]) / tr)
        ax.errorbar(means, yp + off, xerr=[elo, ehi], fmt="o", color=col, capsize=2.8, lw=1.4, ms=4.5, label=lbl)
    ax.axvline(1.0, color="k", ls="--", lw=1.1, label="Exact Truth (1.0)")
    ax.set_yticks(yp); ax.set_yticklabels([lbl_map[k] for k in PHYS_NAMES], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Posterior Mean ± 95% Equal-Tailed CI / Truth")
    ax.set_title("B. 7D Physical Parameter 95% Intervals")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.6, loc="upper right")

    # Panel C: 7x7 SVGD Physical Posterior Correlation Matrix
    ax = axes[2]
    corr = np.asarray(uqc["preconditioned_svgd"]["corr_matrix"], dtype=np.float64)
    im = ax.imshow(corr, vmin=-1.0, vmax=1.0, cmap="RdBu_r", aspect="auto")
    short_p = [lbl_map[k] for k in PHYS_NAMES]
    ax.set_xticks(np.arange(len(PHYS_NAMES))); ax.set_xticklabels(short_p, rotation=35, ha="right", fontsize=8.0)
    ax.set_yticks(np.arange(len(PHYS_NAMES))); ax.set_yticklabels(short_p, fontsize=8.0)
    for i in range(len(PHYS_NAMES)):
        for j in range(len(PHYS_NAMES)):
            val = corr[i, j]
            tc = "white" if abs(val) > 0.55 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=tc, fontsize=7.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("C. Precond SVGD 7×7 Posterior Correlation")

    fig.suptitle("Stage 3 Suite A: Preconditioned SVGD vs Unpreconditioned SVGD vs Diagonal Laplace", fontsize=12.6, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "ablation_uq_comparison.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3 Suite A Synthetic Ablations & UQ Comparison")
    parser.add_argument(
        "--variant", nargs="+", required=True,
        choices=list(STRUCTURAL_VARIANTS.keys()) + ["dense_bragg_9pt", "uq_precond_laplace", "uq_unprecond", "finalize", "replot", "all"],
        help="Variant(s) or finalize/replot/all to execute",
    )
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    variants = list(args.variant)
    if "all" in variants:
        variants = list(STRUCTURAL_VARIANTS.keys()) + ["dense_bragg_9pt", "uq_precond_laplace", "uq_unprecond", "finalize"]

    need_data = any(v not in ("finalize", "replot") for v in variants)
    if need_data:
        base_data = generate_synthetic_slope_front_benchmark(CACHE_PATH, seed=2026)
        grid = WaveguideGrid(dz=2.0, dr=25.0, z_max=340.0, r_max=4200.0, sponge_fraction=0.22)
    else:
        base_data, grid = None, None

    for v in variants:
        if v in STRUCTURAL_VARIANTS:
            run_structural_variant(v, base_data, grid, seed=args.seed)
        elif v == "dense_bragg_9pt":
            run_dense_bragg_9pt(base_data, grid)
        elif v == "uq_precond_laplace":
            run_uq_precond_and_laplace(base_data, grid)
        elif v == "uq_unprecond":
            run_uq_unpreconditioned(base_data, grid)
        elif v == "finalize":
            finalize_synth_stage3()
            print(f"[Stage 3 Suite A] Finalized -> {OUT_DIR / 'ablation_synth_metrics.json'}", flush=True)
        elif v == "replot":
            with open(OUT_DIR / "ablation_synth_metrics.json") as f:
                summary = json.load(f)
            plot_synth_ablations(summary, OUT_DIR)
            plot_uq_comparison(summary, OUT_DIR)
            print(f"[Stage 3 Suite A] Replotted -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
