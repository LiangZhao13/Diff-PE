"""Zero-inverse-crime 2D range-dependent slope + knoll + ocean front/ISW synthetic benchmark."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict

import numpy as np
import torch

from diff_pe.solver.medium import WaveguideGrid, build_soft_layered_medium
from diff_pe.solver.pe_solver import DiffPESolver


def bathymetry_slope_knoll(r: np.ndarray) -> np.ndarray:
    """Continental upslope with a mid-track submarine knoll: H(r) in [~148.6, 205.0] m."""
    return 205.0 - 60.0 * (r / 4200.0) - 24.0 * np.exp(-((r - 1900.0) / 480.0) ** 2)


def eval_ssp_2d_numpy(
    r_grid: np.ndarray,
    z_grid: np.ndarray,
    z_eof: np.ndarray,
    c_bg: np.ndarray,
    eof_basis: np.ndarray,
    eof_stds: np.ndarray,
    eof_z_true: np.ndarray,
    front_amp: float = 0.75,
    isw_amp: float = -3.6,
) -> np.ndarray:
    """Evaluate ground-truth 2D SSP c(r, z) combining EOF shift, horizontal front, and internal solitary wave."""
    c_bg_z = np.interp(z_grid, z_eof, c_bg)
    eofs_z = np.stack([np.interp(z_grid, z_eof, eof_basis[k]) for k in range(len(eof_stds))], axis=0)  # (K, N_z)

    z_eff = np.broadcast_to(eof_z_true[None, :], (len(r_grid), len(eof_stds))).copy()
    z_eff[:, 0] += front_amp * np.cos(math.pi * r_grid / 4200.0)
    alpha = z_eff * eof_stds[None, :]
    c_eof = c_bg_z[None, :] + alpha @ eofs_z

    # Localized non-EOF internal solitary wave depression around (r=1850m, z=38m)
    rr = r_grid[:, None]
    zz = z_grid[None, :]
    c_isw = isw_amp * np.exp(-((rr - 1850.0) / 420.0) ** 2 - ((zz - 38.0) / 18.0) ** 2)
    return c_eof + c_isw


def _generate_ctd_eof_prior(seed: int = 2026) -> Dict[str, np.ndarray]:
    """Generate 40 synthetic shallow-water seasonal CTD profiles and compute EOF basis + climatology."""
    rng = np.random.default_rng(seed)
    z_eof = np.arange(0.0, 221.0, 1.0, dtype=np.float64)
    n_casts = 40
    casts = np.zeros((n_casts, len(z_eof)), dtype=np.float64)
    for i in range(n_casts):
        c_surf = 1521.0 + rng.normal(0.0, 2.2)
        c_deep = 1488.5 + rng.normal(0.0, 0.45)
        z_mld = 9.0 + rng.normal(0.0, 2.5)
        thick = 16.0 + rng.normal(0.0, 3.0)
        z_sub_core = 115.0 + rng.normal(0.0, 10.0)
        sub_amp = rng.normal(0.0, 0.7)
        prof = c_deep + (c_surf - c_deep) * 0.5 * (1.0 - np.tanh((z_eof - z_mld - 0.5 * thick) / max(0.5 * thick, 4.0)))
        prof += sub_amp * np.exp(-((z_eof - z_sub_core) / 18.0) ** 2)
        prof += rng.normal(0.0, 0.08, size=len(z_eof))
        casts[i] = prof

    c_bg = np.mean(casts, axis=0)
    _, s_vals, vt = np.linalg.svd(casts - c_bg[None, :], full_matrices=False)
    k = 4
    eof_stds = s_vals[:k] / math.sqrt(max(n_casts - 1, 1))
    return {
        "z_eof": z_eof,
        "c_bg": c_bg,
        "eof_basis": vt[:k],
        "eof_stds": eof_stds,
    }


def _noisy_csdm(
    p_clean: np.ndarray,
    cal_rel: float,
    snr_db: float,
    n_snaps: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Perturb clean replica (F, M) with rank-1 complex calibration bias + additive snapshot noise."""
    n_f, m_el = p_clean.shape
    amp_jit = rng.normal(0.0, 1.0, size=(n_f, m_el))
    ph_jit = rng.normal(0.0, 1.0, size=(n_f, m_el))
    delta_cal = amp_jit + 1j * ph_jit
    delta_cal = delta_cal / (np.sqrt(np.mean(np.abs(delta_cal) ** 2)) + 1e-12) * cal_rel
    p_true_sys = p_clean * (1.0 + delta_cal)

    sig_pow = np.mean(np.abs(p_true_sys) ** 2, axis=-1, keepdims=True)  # (F, 1)
    noise_var = sig_pow / (10.0 ** (snr_db / 10.0))

    csdms = np.zeros((n_f, m_el, m_el), dtype=np.complex64)
    eig_max = np.zeros((n_f,), dtype=np.float32)
    for fi in range(n_f):
        std_n = math.sqrt(0.5 * float(noise_var[fi, 0]))
        noise = std_n * (
            rng.normal(size=(n_snaps, m_el)) + 1j * rng.normal(size=(n_snaps, m_el))
        )
        # Random complex source phase across snapshots
        src_ph = np.exp(1j * rng.uniform(0.0, 2.0 * math.pi, size=(n_snaps, 1)))
        snaps = src_ph * p_true_sys[fi][None, :] + noise  # (S, M)
        R = (snaps.T @ snaps.conj()) / float(n_snaps)
        R = 0.5 * (R + R.conj().T)
        evals = np.linalg.eigvalsh(R)
        eig_max[fi] = float(max(np.real(evals[-1]), 1e-18))
        csdms[fi] = R.astype(np.complex64)

    p_n = np.linalg.norm(p_clean, axis=-1, keepdims=True) + 1e-12
    p_s_n = np.linalg.norm(p_true_sys, axis=-1, keepdims=True) + 1e-12
    clean_coh = float(np.mean(np.abs(np.sum(np.conj(p_clean / p_n) * (p_true_sys / p_s_n), axis=-1)) ** 2))
    return csdms, eig_max, clean_coh


def generate_synthetic_slope_front_benchmark(
    cache_path: Path | str,
    seed: int = 2026,
    force_rebuild: bool = False,
) -> Dict[str, np.ndarray]:
    """Build (or load cached) zero-inverse-crime Stage 2 2D synthetic benchmark.

    Reference forward model runs at dz_ref=1.0m, dr_ref=15.0m, Pade-[6/6], complex128.
    Inversion grid operates at dz_inv=2.0m, dr_inv=25.0m, Pade-[4/4], complex64.
    """
    cache_p = Path(cache_path)
    if cache_p.exists() and not force_rebuild:
        return dict(np.load(cache_p, allow_pickle=False))

    cache_p.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    prior = _generate_ctd_eof_prior(seed=seed)

    freqs = np.array([50.0, 70.0, 95.0, 125.0, 160.0, 200.0, 250.0, 310.0], dtype=np.float64)
    train_freq_idx = np.array([0, 1, 2, 3, 5, 6], dtype=np.int64)
    test_freq_idx = np.array([4, 7], dtype=np.int64)

    # Fine reference grid (zero inverse crime: finer dz, dr, higher Pade order, float64/complex128)
    r_max_ref = 4215.0
    grid_ref = WaveguideGrid(dz=1.0, dr=15.0, z_max=360.0, r_max=r_max_ref, sponge_fraction=0.22)
    z_ref = grid_ref.z_coords(torch.device("cpu"), torch.float64)
    r_ref = grid_ref.r_coords(torch.device("cpu"), torch.float64)[:-1]
    r_ref_np = r_ref.numpy()
    z_ref_np = z_ref.numpy()

    eof_z_true = np.array([-1.15, 0.80, -0.50, 0.35], dtype=np.float64)
    c_w_ref_np = eval_ssp_2d_numpy(
        r_ref_np, z_ref_np, prior["z_eof"], prior["c_bg"], prior["eof_basis"], prior["eof_stds"], eof_z_true
    )
    h_bathy_ref_np = bathymetry_slope_knoll(r_ref_np)

    # True range-dependent 3-layer geoacoustic fields
    h_sed_ref_np = 23.0 + 4.0 * np.cos(math.pi * r_ref_np / 4200.0)
    c_sed_top_ref_np = 1580.0 - 20.0 * np.cos(math.pi * r_ref_np / 4200.0)
    dc_sed_true = 22.0
    rho_sed_true = 1.78
    alpha_sed_true = 0.22
    h_mud_true = 800.0
    c_mud_top_true = 1880.0
    dc_mud_true = 1364.0
    rho_mud_true = 2.06
    alpha_mud_true = 0.06
    c_base_true = 5200.0
    rho_base_true = 2.66
    alpha_base_true = 0.02

    z_s_true = 50.0
    with torch.no_grad():
        c_f, rho_f, alp_f, sponge = build_soft_layered_medium(
            z=z_ref,
            c_water=torch.tensor(c_w_ref_np, dtype=torch.float64),
            bathymetry_h=torch.tensor(h_bathy_ref_np, dtype=torch.float64),
            h_sed=torch.tensor(h_sed_ref_np, dtype=torch.float64),
            c_sed_top=torch.tensor(c_sed_top_ref_np, dtype=torch.float64),
            c_sed_bot=torch.tensor(c_sed_top_ref_np + dc_sed_true, dtype=torch.float64),
            rho_sed=rho_sed_true,
            alpha_sed=alpha_sed_true,
            h_mud=h_mud_true,
            c_mud_top=c_mud_top_true,
            c_mud_bot=c_mud_top_true + dc_mud_true,
            rho_mud=rho_mud_true,
            alpha_mud=alpha_mud_true,
            c_base=c_base_true,
            rho_base=rho_base_true,
            alpha_base=alpha_base_true,
            sponge_fraction=grid_ref.sponge_fraction,
        )
        solver_ref = DiffPESolver(
            freqs, z_ref, dr=grid_ref.dr, n_steps=grid_ref.n_r,
            c0=1500.0, n_pade=6, theta_rot=0.05, checkpoint_chunk=350, dtype=torch.complex128,
        )
        u_ref = solver_ref.forward_envelope(z_s_true, c_f, rho_f, alp_f, sponge)  # (F, n_r_ref, n_z_ref)

        # Array 1 (Train): VLA at r0=2600 m, 21 elements z=25..125 m, radial tilt +3.0 deg
        vla_r0 = 2600.0
        vla_z_nom = np.linspace(25.0, 125.0, 21)
        vla_tilt_true = 3.0
        rad_vla = math.radians(vla_tilt_true)
        dz_v = vla_z_nom - vla_z_nom[0]
        r_vla = torch.tensor(vla_r0 + math.sin(rad_vla) * dz_v, dtype=torch.float64)
        z_vla = torch.tensor(vla_z_nom[0] + math.cos(rad_vla) * dz_v, dtype=torch.float64)
        p_vla_clean = solver_ref.sample_pressure_at_coords(u_ref, r_vla, z_vla).numpy()

        # Array 2 (Train): TLA at r_anchor=3400 m, z_anchor=148 m, 20 elements s=0..114 m, vertical tilt 42.5 deg
        tla_r0 = 3400.0
        tla_z_anch = 148.0
        tla_s_along = np.linspace(0.0, 114.0, 20)
        tla_tilt_true = 42.5
        rad_tla = math.radians(tla_tilt_true)
        r_tla = torch.tensor(tla_r0 + math.sin(rad_tla) * tla_s_along, dtype=torch.float64)
        z_tla = torch.tensor(tla_z_anch - math.cos(rad_tla) * tla_s_along, dtype=torch.float64)
        p_tla_clean = solver_ref.sample_pressure_at_coords(u_ref, r_tla, z_tla).numpy()

        # Array 3 (Blind Leave-Range-Out): VLA at r0=3950 m, z=20..120 m, 0 deg tilt
        blind_r0 = 3950.0
        blind_z_nom = np.linspace(20.0, 120.0, 21)
        p_blind_clean = solver_ref.sample_pressure_at_coords(
            u_ref, torch.full((21,), blind_r0, dtype=torch.float64), torch.tensor(blind_z_nom, dtype=torch.float64)
        ).numpy()

        # Ground-truth 2D TL and 2D SSP evaluated on standard Stage 2 inversion grid (dz=2.0, dr=25.0, r_max=4200, z_max=340)
        grid_inv = WaveguideGrid(dz=2.0, dr=25.0, z_max=340.0, r_max=4200.0, sponge_fraction=0.22)
        z_inv = grid_inv.z_coords(torch.device("cpu"), torch.float64)
        r_inv = grid_inv.r_coords(torch.device("cpu"), torch.float64)[1:]  # 25..4200 m (N_r=168)
        rr_inv, zz_inv = torch.meshgrid(r_inv, z_inv, indexing="ij")
        p_2d_ref = solver_ref.sample_pressure_at_coords(u_ref, rr_inv, zz_inv)[train_freq_idx]
        tl_2d_true = (-20.0 * torch.log10(torch.abs(p_2d_ref) + 1e-12)).numpy().astype(np.float32)

    r_inv_np = grid_inv.r_coords(torch.device("cpu"), torch.float64)[:-1].numpy()  # 0..4175 m (N_r=168)
    z_inv_np = z_inv.numpy()
    c_true_2d = eval_ssp_2d_numpy(
        r_inv_np, z_inv_np, prior["z_eof"], prior["c_bg"], prior["eof_basis"], prior["eof_stds"], eof_z_true
    ).astype(np.float32)
    h_bathy_inv = bathymetry_slope_knoll(r_inv_np).astype(np.float32)
    h_sed_r_true = (23.0 + 4.0 * np.cos(math.pi * r_inv_np / 4200.0)).astype(np.float32)
    c_sed_top_r_true = (1580.0 - 20.0 * np.cos(math.pi * r_inv_np / 4200.0)).astype(np.float32)

    vla_csdms, vla_eig_max, vla_cal_coh = _noisy_csdm(p_vla_clean, cal_rel=0.04, snr_db=18.0, n_snaps=25, rng=rng)
    tla_csdms, tla_eig_max, tla_cal_coh = _noisy_csdm(p_tla_clean, cal_rel=0.05, snr_db=18.0, n_snaps=25, rng=rng)

    # Clean outer product CSDM for blind LRO evaluation
    blind_csdms = np.einsum("fm,fn->fmn", p_blind_clean, np.conj(p_blind_clean)).astype(np.complex64)
    blind_eig_max = np.sum(np.abs(p_blind_clean) ** 2, axis=-1).astype(np.float32)

    # Perturbed initializations saved cleanly inside archive
    init_names = np.array(["h_sed", "c_sed_top", "dc_sed", "rho_sed", "alpha_sed", "c_mud_top", "vla_tilt_deg", "tla_tilt_deg"])
    init_vals = np.array([15.0, 1650.0, 28.0, 1.96, 0.42, 2010.0, 0.0, 34.0], dtype=np.float32)
    truth_names = np.array(["h_sed", "c_sed_top", "dc_sed", "rho_sed", "alpha_sed", "c_mud_top", "vla_tilt_deg", "tla_tilt_deg"])
    truth_vals = np.array([23.0, 1580.0, dc_sed_true, rho_sed_true, alpha_sed_true, c_mud_top_true, vla_tilt_true, tla_tilt_true], dtype=np.float32)

    out = {
        "freqs": freqs.astype(np.float32),
        "train_freq_idx": train_freq_idx,
        "test_freq_idx": test_freq_idx,
        "z_s_true": np.array(z_s_true, dtype=np.float32),
        "z_eof": prior["z_eof"].astype(np.float32),
        "c_bg": prior["c_bg"].astype(np.float32),
        "eof_basis": prior["eof_basis"].astype(np.float32),
        "eof_stds": prior["eof_stds"].astype(np.float32),
        "eof_z_true": eof_z_true.astype(np.float32),
        "r_inv": r_inv_np.astype(np.float32),
        "z_inv": z_inv_np.astype(np.float32),
        "c_true_2d": c_true_2d,
        "h_bathy_inv": h_bathy_inv,
        "h_sed_r_true": h_sed_r_true,
        "c_sed_top_r_true": c_sed_top_r_true,
        "tl_2d_true": tl_2d_true,
        "vla_r0": np.array(vla_r0, dtype=np.float32),
        "vla_depths": vla_z_nom.astype(np.float32),
        "vla_csdms": vla_csdms,
        "vla_eig_max": vla_eig_max,
        "vla_cal_coh": np.array(vla_cal_coh, dtype=np.float32),
        "tla_r0": np.array(tla_r0, dtype=np.float32),
        "tla_z_anch": np.array(tla_z_anch, dtype=np.float32),
        "tla_s_along": tla_s_along.astype(np.float32),
        "tla_csdms": tla_csdms,
        "tla_eig_max": tla_eig_max,
        "tla_cal_coh": np.array(tla_cal_coh, dtype=np.float32),
        "blind_r0": np.array(blind_r0, dtype=np.float32),
        "blind_depths": blind_z_nom.astype(np.float32),
        "blind_csdms": blind_csdms,
        "blind_eig_max": blind_eig_max,
        "init_names": init_names,
        "init_vals": init_vals,
        "truth_names": truth_names,
        "truth_vals": truth_vals,
    }
    np.savez(cache_p, **out)
    return out


# 5-trial Suite A robustness configs varying SNR, calibration jitter, RNG seed, and two-sided inits:
# init_names order: ["h_sed", "c_sed_top", "dc_sed", "rho_sed", "alpha_sed", "c_mud_top", "vla_tilt_deg", "tla_tilt_deg"]
MULTISEED_CONFIGS: Dict[int, Dict[str, object]] = {
    2026: {
        "snr_db": 18.0, "cal_vla": 0.04, "cal_tla": 0.05, "n_snaps": 25,
        "init_vals": [15.0, 1650.0, 28.0, 1.96, 0.42, 2010.0, 0.0, 34.0],
    },
    2027: {
        "snr_db": 15.0, "cal_vla": 0.06, "cal_tla": 0.07, "n_snaps": 25,
        "init_vals": [31.0, 1525.0, 12.0, 1.56, 0.10, 1770.0, -1.5, 51.0],
    },
    2028: {
        "snr_db": 20.0, "cal_vla": 0.03, "cal_tla": 0.04, "n_snaps": 25,
        "init_vals": [13.5, 1665.0, 35.0, 2.02, 0.48, 2040.0, 1.0, 36.0],
    },
    2029: {
        "snr_db": 16.0, "cal_vla": 0.05, "cal_tla": 0.06, "n_snaps": 25,
        "init_vals": [29.5, 1635.0, 15.0, 1.94, 0.36, 1785.0, -1.0, 49.5],
    },
    2030: {
        "snr_db": 19.0, "cal_vla": 0.06, "cal_tla": 0.05, "n_snaps": 25,
        "init_vals": [16.5, 1530.0, 32.0, 1.58, 0.12, 2025.0, 0.5, 33.5],
    },
}


def compute_reference_clean_pressures(seed: int = 2026) -> Dict[str, np.ndarray]:
    """Recompute noise-free complex pressures on fine dz=1.0m, dr=15.0m, Pade-[6/6], complex128 grid (~4s)."""
    prior = _generate_ctd_eof_prior(seed=seed)
    freqs = np.array([50.0, 70.0, 95.0, 125.0, 160.0, 200.0, 250.0, 310.0], dtype=np.float64)
    grid_ref = WaveguideGrid(dz=1.0, dr=15.0, z_max=360.0, r_max=4215.0, sponge_fraction=0.22)
    z_ref = grid_ref.z_coords(torch.device("cpu"), torch.float64)
    r_ref_np = grid_ref.r_coords(torch.device("cpu"), torch.float64)[:-1].numpy()
    eof_z_true = np.array([-1.15, 0.80, -0.50, 0.35], dtype=np.float64)
    c_w_ref_np = eval_ssp_2d_numpy(
        r_ref_np, z_ref.numpy(), prior["z_eof"], prior["c_bg"], prior["eof_basis"], prior["eof_stds"], eof_z_true
    )
    h_bathy_ref_np = bathymetry_slope_knoll(r_ref_np)
    h_sed_ref_np = 23.0 + 4.0 * np.cos(math.pi * r_ref_np / 4200.0)
    c_sed_top_ref_np = 1580.0 - 20.0 * np.cos(math.pi * r_ref_np / 4200.0)

    with torch.no_grad():
        c_f, rho_f, alp_f, sponge = build_soft_layered_medium(
            z=z_ref, c_water=torch.tensor(c_w_ref_np, dtype=torch.float64),
            bathymetry_h=torch.tensor(h_bathy_ref_np, dtype=torch.float64),
            h_sed=torch.tensor(h_sed_ref_np, dtype=torch.float64),
            c_sed_top=torch.tensor(c_sed_top_ref_np, dtype=torch.float64),
            c_sed_bot=torch.tensor(c_sed_top_ref_np + 22.0, dtype=torch.float64),
            rho_sed=1.78, alpha_sed=0.22,
            h_mud=800.0, c_mud_top=1880.0, c_mud_bot=1880.0 + 1364.0,
            rho_mud=2.06, alpha_mud=0.06, c_base=5200.0, rho_base=2.66, alpha_base=0.02,
            sponge_fraction=grid_ref.sponge_fraction,
        )
        solver_ref = DiffPESolver(
            freqs, z_ref, dr=grid_ref.dr, n_steps=grid_ref.n_r,
            c0=1500.0, n_pade=6, theta_rot=0.05, checkpoint_chunk=350, dtype=torch.complex128,
        )
        u_ref = solver_ref.forward_envelope(50.0, c_f, rho_f, alp_f, sponge)

        vla_z_nom = np.linspace(25.0, 125.0, 21)
        rad_vla = math.radians(3.0)
        dz_v = vla_z_nom - vla_z_nom[0]
        r_vla = torch.tensor(2600.0 + math.sin(rad_vla) * dz_v, dtype=torch.float64)
        z_vla = torch.tensor(vla_z_nom[0] + math.cos(rad_vla) * dz_v, dtype=torch.float64)
        p_vla_clean = solver_ref.sample_pressure_at_coords(u_ref, r_vla, z_vla).numpy()

        tla_s_along = np.linspace(0.0, 114.0, 20)
        rad_tla = math.radians(42.5)
        r_tla = torch.tensor(3400.0 + math.sin(rad_tla) * tla_s_along, dtype=torch.float64)
        z_tla = torch.tensor(148.0 - math.cos(rad_tla) * tla_s_along, dtype=torch.float64)
        p_tla_clean = solver_ref.sample_pressure_at_coords(u_ref, r_tla, z_tla).numpy()

        blind_z_nom = np.linspace(20.0, 120.0, 21)
        p_blind_clean = solver_ref.sample_pressure_at_coords(
            u_ref, torch.full((21,), 3950.0, dtype=torch.float64), torch.tensor(blind_z_nom, dtype=torch.float64)
        ).numpy()

    return {"p_vla_clean": p_vla_clean, "p_tla_clean": p_tla_clean, "p_blind_clean": p_blind_clean}


def build_multiseed_synthetic_trial(
    base_data: Dict[str, np.ndarray],
    clean_ref: Dict[str, np.ndarray],
    trial_seed: int,
) -> tuple[Dict[str, np.ndarray], Dict[str, object]]:
    """Create a synthetic benchmark copy with independent noise, calibration perturbation, and init."""
    cfg = MULTISEED_CONFIGS[int(trial_seed)]
    rng = np.random.default_rng(int(trial_seed))
    vla_csdms, vla_eig_max, vla_cal_coh = _noisy_csdm(
        clean_ref["p_vla_clean"], cal_rel=float(cfg["cal_vla"]),
        snr_db=float(cfg["snr_db"]), n_snaps=int(cfg["n_snaps"]), rng=rng,
    )
    tla_csdms, tla_eig_max, tla_cal_coh = _noisy_csdm(
        clean_ref["p_tla_clean"], cal_rel=float(cfg["cal_tla"]),
        snr_db=float(cfg["snr_db"]), n_snaps=int(cfg["n_snaps"]), rng=rng,
    )
    trial_data = dict(base_data)
    trial_data["vla_csdms"] = vla_csdms
    trial_data["vla_eig_max"] = vla_eig_max
    trial_data["vla_cal_coh"] = np.array(vla_cal_coh, dtype=np.float32)
    trial_data["tla_csdms"] = tla_csdms
    trial_data["tla_eig_max"] = tla_eig_max
    trial_data["tla_cal_coh"] = np.array(tla_cal_coh, dtype=np.float32)
    trial_data["init_vals"] = np.array(cfg["init_vals"], dtype=np.float32)

    meta = {
        "seed": int(trial_seed),
        "snr_db": float(cfg["snr_db"]),
        "cal_vla": float(cfg["cal_vla"]),
        "cal_tla": float(cfg["cal_tla"]),
        "vla_cal_coh": float(vla_cal_coh),
        "tla_cal_coh": float(tla_cal_coh),
        "init_vals": {str(k): float(v) for k, v in zip(base_data["init_names"], cfg["init_vals"])},
    }
    return trial_data, meta
