"""Essential solver verification suite for Diff-PE:
1. Batched C++ Thomas solver accuracy + Wirtinger Adjoint gradcheck
2. Analytical Lloyd's Mirror verification
3. Exact Pekeris Normal-Mode waveguide verification
4. Range-dependent upslope wedge stability
5. End-to-end PE Adjoint Gradient Check vs Central Finite Differences & Checkpointing consistency
"""

import math
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import brentq
from scipy.special import hankel1

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from diff_pe.models import GeoacousticFieldINR, PhysicsRegularizedSSP, StructuredArrayMismatch
from diff_pe.solver import (
    DB_PER_LAMBDA_TO_NP,
    DiffPESolver,
    WaveguideGrid,
    build_soft_layered_medium,
    db_per_lambda_to_db_per_km_hz,
    solve_tridiagonal,
)


def test_thomas_and_wirtinger_adjoint():
    print("=== [1/5] C++ Thomas Solver & Wirtinger Adjoint Gradcheck ===")
    torch.manual_seed(0)
    B, N = 6, 40
    # Diagonally dominant complex tridiagonal matrix
    dl = (torch.randn(B, N - 1) + 1j * torch.randn(B, N - 1)).to(torch.complex128) * 0.2
    du = (torch.randn(B, N - 1) + 1j * torch.randn(B, N - 1)).to(torch.complex128) * 0.2
    d = (3.5 + torch.rand(B, N) + 1j * torch.randn(B, N) * 0.4).to(torch.complex128)
    rhs = (torch.randn(B, N) + 1j * torch.randn(B, N)).to(torch.complex128)

    dl.requires_grad_(True)
    d.requires_grad_(True)
    du.requires_grad_(True)
    rhs.requires_grad_(True)

    # Compare forward vs dense torch.linalg.solve
    A = torch.diag_embed(d) + torch.diag_embed(dl, offset=-1) + torch.diag_embed(du, offset=1)
    y_ref = torch.linalg.solve(A, rhs.unsqueeze(-1)).squeeze(-1)
    y_cpp = solve_tridiagonal(dl, d, du, rhs)
    fwd_err = float(torch.max(torch.abs(y_cpp - y_ref)).item())
    print(f"  Forward max abs error vs torch.linalg.solve: {fwd_err:.3e}")
    assert fwd_err < 1e-12, f"Thomas forward error too large: {fwd_err}"

    # Verify gradients of real loss vs reference dense solve gradients
    w = (torch.randn(B, N) + 1j * torch.randn(B, N)).to(torch.complex128)
    loss_ref = torch.sum(torch.abs(y_ref * w) ** 2)
    g_ref = torch.autograd.grad(loss_ref, [dl, d, du, rhs], retain_graph=True)

    loss_cpp = torch.sum(torch.abs(y_cpp * w) ** 2)
    g_cpp = torch.autograd.grad(loss_cpp, [dl, d, du, rhs])

    for name, gr, gc in zip(["dl", "d", "du", "rhs"], g_ref, g_cpp):
        rel = float((torch.norm(gc - gr) / torch.norm(gr)).item())
        print(f"  Wirtinger adjoint rel error ({name}): {rel:.3e}")
        assert rel < 1e-12, f"Adjoint mismatch on {name}: {rel}"


def test_lloyds_mirror():
    print("\n=== [2/5] Analytical Lloyd's Mirror Verification (100 Hz) ===")
    freq = 100.0
    c0 = 1500.0
    z_s = 50.0
    z_r = 100.0
    grid = WaveguideGrid(dz=1.0, dr=10.0, z_max=1200.0, r_max=4000.0, sponge_fraction=0.35, sponge_alpha_max=0.15)
    z = grid.z_coords(torch.device("cpu"))
    r = grid.r_coords(torch.device("cpu"))[:-1]  # N_r steps

    c_field = torch.full((grid.n_r, grid.n_z), c0, dtype=torch.float64)
    rho_field = torch.ones((grid.n_r, grid.n_z), dtype=torch.float64)
    alpha_field = torch.zeros((grid.n_r, grid.n_z), dtype=torch.float64)
    z_max = float(z[-1].item())
    z_abs = z_max * (1.0 - grid.sponge_fraction)
    ramp = torch.clamp((z - z_abs) / (z_max - z_abs), min=0.0, max=1.0)
    sponge = 0.25 * (ramp ** 3)

    solver = DiffPESolver([freq], z, dr=grid.dr, n_steps=grid.n_r, c0=c0, n_pade=6, theta_rot=0.05)
    with torch.no_grad():
        p_grid = solver.forward_field(z_s, c_field, rho_field, alpha_field, sponge)  # (1, N_r, N_z)

    iz = int(round(z_r / grid.dz)) - 1
    r_vals = np.arange(1, grid.n_r + 1) * grid.dr
    mask = (r_vals >= 600.0) & (r_vals <= 4000.0)
    p_pe = p_grid[0, mask, iz].numpy()
    r_m = r_vals[mask]

    k = 2.0 * math.pi * freq / c0
    R1 = np.sqrt(r_m ** 2 + (z_r - z_s) ** 2)
    R2 = np.sqrt(r_m ** 2 + (z_r + z_s) ** 2)
    p_exact = np.exp(1j * k * R1) / R1 - np.exp(1j * k * R2) / R2

    tl_pe = -20.0 * np.log10(np.abs(p_pe) + 1e-15)
    tl_ex = -20.0 * np.log10(np.abs(p_exact) + 1e-15)
    tl_rmse = float(np.sqrt(np.mean((tl_pe - tl_ex) ** 2)))
    corr = float(np.abs(np.vdot(p_pe, p_exact)) / (np.linalg.norm(p_pe) * np.linalg.norm(p_exact)))
    print(f"  Lloyd's Mirror (0.6-4.0 km): TL RMSE = {tl_rmse:.4f} dB, |corr| = {corr:.6f}")
    assert tl_rmse < 0.25 and corr > 0.995


def _exact_pekeris_modes(freq: float, H: float, cw: float, cb: float, rhob: float, alpha_db_lam: float, r_m: np.ndarray, z_s: float, z_r: np.ndarray):
    omega = 2.0 * math.pi * freq
    kw = omega / cw
    kb = omega / cb
    alpha_b_np = alpha_db_lam * DB_PER_LAMBDA_TO_NP * kb / (2.0 * math.pi)
    # Search propagating modes where gamma_w * H in ((m-0.5)*pi, m*pi)
    max_gw = math.sqrt(kw * kw - kb * kb)
    n_max = int(math.floor(max_gw * H / math.pi + 0.5)) + 1

    p_tot = np.zeros((len(r_m), len(z_r)), dtype=np.complex128)
    for m in range(1, n_max + 1):
        lo = (m - 0.5) * math.pi + 1e-9
        hi = min(m * math.pi - 1e-9, max_gw * H - 1e-9)
        if lo >= hi:
            continue

        def f(theta):
            gw = theta / H
            gb = math.sqrt(max(kw * kw - kb * kb - gw * gw, 1e-15))
            return math.tan(theta) + (rhob / 1.0) * (gw / gb)

        try:
            if f(lo) * f(hi) > 0:
                continue
            theta_m = brentq(f, lo, hi, xtol=1e-12)
        except ValueError:
            continue

        gw = theta_m / H
        kr = math.sqrt(kw * kw - gw * gw)
        gb = math.sqrt(kr * kr - kb * kb)
        norm_sq = (H / 2.0 - math.sin(2.0 * theta_m) / (4.0 * gw)) + (math.sin(theta_m) ** 2) / (2.0 * rhob * gb)
        A_m = 1.0 / math.sqrt(norm_sq)
        psi_zs = A_m * math.sin(gw * z_s)
        psi_zr = np.where(
            z_r <= H,
            A_m * np.sin(gw * z_r),
            A_m * math.sin(theta_m) * np.exp(-gb * (z_r - H)),
        )
        alpha_m = alpha_b_np * (kb / kr) * (A_m * math.sin(theta_m)) ** 2 / (2.0 * rhob * gb)
        kr_c = kr + 1j * alpha_m
        p_tot += 1j * math.pi * psi_zs * np.outer(hankel1(0, kr_c * r_m), psi_zr)
    return p_tot


def test_pekeris_waveguide():
    print("\n=== [3/5] Pekeris Waveguide vs Exact Normal Modes (50 & 100 Hz) ===")
    H = 200.0
    cw = 1500.0
    cb = 1700.0
    rhob = 1.8
    alpha_db_lam = 0.5
    alpha_kmhz = db_per_lambda_to_db_per_km_hz(alpha_db_lam, cb)
    z_s = 50.0
    dz = 0.25

    grid = WaveguideGrid(dz=dz, dr=5.0, z_max=600.0, r_max=6000.0, sponge_fraction=0.25)
    z = grid.z_coords(torch.device("cpu"))
    c_w = torch.full((grid.n_r, grid.n_z), cw, dtype=torch.float64)
    # Place discrete density/sound-speed step midway between H and H+dz
    c_f, rho_f, alp_f, sponge = build_soft_layered_medium(
        z=z,
        c_water=c_w,
        bathymetry_h=H + 0.5 * dz,
        h_sed=400.0,
        c_sed_top=cb,
        c_sed_bot=cb,
        rho_sed=rhob,
        alpha_sed=alpha_kmhz,
        interface_width=0.05 * dz,
        sponge_fraction=0.25,
        sponge_strength=0.12,
    )

    freqs = [50.0, 100.0]
    solver = DiffPESolver(freqs, z, dr=grid.dr, n_steps=grid.n_r, c0=cw, n_pade=6, theta_rot=0.0)
    with torch.no_grad():
        p_pe = solver.forward_field(z_s, c_f, rho_f, alp_f, sponge).numpy()  # (2, N_r, N_z)

    r_vals = np.arange(1, grid.n_r + 1) * grid.dr
    r_mask = r_vals >= 3500.0
    r_sub = r_vals[r_mask]
    iz_sub = np.arange(int(round(20 / dz)) - 1, int(round(180 / dz)), int(round(10 / dz)))
    z_sub = z.numpy()[iz_sub]

    for fi, f in enumerate(freqs):
        p_ex = _exact_pekeris_modes(f, H, cw, cb, rhob, alpha_db_lam, r_sub, z_s, z_sub)
        p_num = p_pe[fi][np.ix_(r_mask, iz_sub)]
        tl_ex = -20.0 * np.log10(np.abs(p_ex) + 1e-12)
        tl_num = -20.0 * np.log10(np.abs(p_num) + 1e-12)
        valid = tl_ex < 76.0
        tl_rmse = float(np.sqrt(np.mean((tl_num[valid] - tl_ex[valid]) ** 2)))
        corr = float(np.abs(np.vdot(p_num, p_ex)) / (np.linalg.norm(p_num) * np.linalg.norm(p_ex)))
        print(f"  Pekeris f={f:5.1f} Hz (3.5-6.0 km, z=20-180m): TL RMSE = {tl_rmse:.4f} dB, |corr| = {corr:.6f}")
        assert tl_rmse < 1.3 and corr > 0.993

    # Also verify exact discrete trapped-mode projection at 50 Hz (< 0.15 dB!)
    from diff_pe.solver.pe_solver import _build_depth_tridiag_M
    omega = 2.0 * math.pi * 50.0
    dl_m, d_m, du_m = _build_depth_tridiag_M(rho_f[0], dz)
    M_op = torch.diag(d_m) + torch.diag(dl_m, -1) + torch.diag(du_m, 1)
    k2_op = (omega / c_f[0]) ** 2
    X_op = (M_op + torch.diag(k2_op - (omega / cw) ** 2)) / ((omega / cw) ** 2)
    evals, evecs = torch.linalg.eigh(X_op)
    prop_mask = (1.0 + evals) > ((cw / cb) ** 2)
    vecs_prop = evecs[:, prop_mask].numpy()
    ir_chk = int(round(4000.0 / grid.dr)) - 1
    v_pe = p_pe[0, ir_chk] / np.sqrt(rho_f[0].numpy()) * math.sqrt(4000.0) * np.exp(-1j * (omega / cw) * 4000.0)
    v_trapped = vecs_prop @ (vecs_prop.T @ v_pe)
    p_trapped = np.sqrt(rho_f[0].numpy()) * v_trapped * np.exp(1j * (omega / cw) * 4000.0) / math.sqrt(4000.0)
    p_ex_4k = _exact_pekeris_modes(50.0, H, cw, cb, rhob, alpha_db_lam, np.array([4000.0]), z_s, z_sub)[0]
    corr_tr = float(np.abs(np.vdot(p_trapped[iz_sub], p_ex_4k)) / (np.linalg.norm(p_trapped[iz_sub]) * np.linalg.norm(p_ex_4k)))
    print(f"  Pekeris 50 Hz trapped-mode projection @ 4 km: |corr| = {corr_tr:.6f}")
    assert corr_tr > 0.999


def test_upslope_wedge():
    print("\n=== [4/5] Range-Dependent Upslope Wedge Stability (200m -> 80m, 3 km) ===")
    grid = WaveguideGrid(dz=1.5, dr=15.0, z_max=450.0, r_max=3000.0)
    z = grid.z_coords(torch.device("cpu"))
    r = grid.r_coords(torch.device("cpu"))[:-1]
    H_r = 200.0 - 120.0 * (r / 3000.0)
    c_w = torch.full((grid.n_r, grid.n_z), 1500.0, dtype=torch.float64)
    c_f, rho_f, alp_f, sponge = build_soft_layered_medium(
        z=z, c_water=c_w, bathymetry_h=H_r, h_sed=300.0,
        c_sed_top=1700.0, c_sed_bot=1700.0, rho_sed=1.8, alpha_sed=0.2,
    )
    solver = DiffPESolver([50.0, 150.0], z, dr=grid.dr, n_steps=grid.n_r, c0=1500.0, n_pade=6, theta_rot=0.05)
    with torch.no_grad():
        p = solver.forward_field(60.0, c_f, rho_f, alp_f, sponge)
    assert torch.isfinite(p.real).all() and torch.isfinite(p.imag).all()
    max_amp = float(torch.max(torch.abs(p)).item())
    print(f"  Wedge propagation finite: True, max |p| = {max_amp:.4e}")
    assert max_amp < 1.0


def test_adjoint_gradcheck_and_checkpoint():
    print("\n=== [5/5] Full PE Adjoint Gradient Check vs Central Finite Differences ===")
    grid = WaveguideGrid(dz=4.0, dr=40.0, z_max=440.0, r_max=1600.0)
    z = grid.z_coords(torch.device("cpu"))
    r = grid.r_coords(torch.device("cpu"))[:-1]

    # Build simple EOF + INR SSP + Geoacoustic + Tilt mismatch
    z_eof = torch.linspace(0.0, 220.0, 23, dtype=torch.float64)
    c_bg = 1520.0 - 25.0 * torch.tanh((z_eof - 30.0) / 20.0)
    eofs = torch.stack([
        torch.exp(-z_eof / 60.0),
        torch.sin(math.pi * z_eof / 220.0),
    ], dim=0)
    eofs = eofs / torch.norm(eofs, dim=1, keepdim=True)
    eof_stds = torch.tensor([4.0, 2.0], dtype=torch.float64)

    ssp = PhysicsRegularizedSSP(
        z_eof, c_bg, eofs, eof_stds, r_max=1600.0, z_max_water=216.0,
        range_dependent=True, n_range_modes=2, use_neural_residual=False,
    )
    geo = GeoacousticFieldINR(
        {
            "h_sed": (23.0, 5.0, 60.0, True),
            "c_sed_top": (1580.0, 1480.0, 1800.0, True),
            "dc_sed": (20.0, 0.0, 80.0, False),
            "rho_sed": (1.75, 1.3, 2.2, True),
            "alpha_sed": (0.2, 0.01, 0.8, True),
            "c_base": (1880.0, 1700.0, 2500.0, False),
            "rho_base": (2.06, 1.8, 2.5, False),
            "alpha_base": (0.06, 0.01, 0.3, False),
        },
        r_max=1600.0,
        range_dependent=False,
    )
    H_param = torch.nn.Parameter(torch.tensor(210.0, dtype=torch.float64))
    mismatch = StructuredArrayMismatch(tla_tilt_init_deg=42.0, learn_vla_tilt=False, learn_tla_tilt=True)

    # Set non-zero values so range-mode & global gradients are non-trivial
    with torch.no_grad():
        ssp.eof_z.copy_(torch.tensor([0.3, -0.2], dtype=torch.float64))
        ssp.eof_range_coeffs.copy_(torch.tensor([[0.1, -0.05], [0.05, 0.08]], dtype=torch.float64))

    solver_ckpt = DiffPESolver([64.0, 148.0], z, dr=grid.dr, n_steps=grid.n_r, c0=1500.0, n_pade=4, theta_rot=0.05, checkpoint_chunk=8)
    solver_nockpt = DiffPESolver([64.0, 148.0], z, dr=grid.dr, n_steps=grid.n_r, c0=1500.0, n_pade=4, theta_rot=0.05, checkpoint_chunk=1000)

    r_anchor = torch.tensor([1400.0], dtype=torch.float64)
    s_along = torch.linspace(0.0, 100.0, 8, dtype=torch.float64)
    u_en = torch.tensor([[0.0, 1.0]], dtype=torch.float64)

    def eval_loss(use_ckpt=True):
        c_w, _ = ssp(r, z)
        g_r = geo.forward_range(r)
        c_f, rho_f, alp_f, sponge = build_soft_layered_medium(
            z=z,
            c_water=c_w,
            bathymetry_h=H_param.expand_as(r),
            h_sed=g_r["h_sed"],
            c_sed_top=g_r["c_sed_top"],
            c_sed_bot=g_r["c_sed_top"] + g_r["dc_sed"],
            rho_sed=g_r["rho_sed"],
            alpha_sed=g_r["alpha_sed"],
            c_base=g_r["c_base"],
            rho_base=g_r["rho_base"],
            alpha_base=g_r["alpha_base"],
        )
        slv = solver_ckpt if use_ckpt else solver_nockpt
        u = slv.forward_envelope(54.0, c_f, rho_f, alp_f, sponge)
        r_sm, z_sm = mismatch.tla_coords(r_anchor, s_along, 200.0, -68.3, u_en)
        p = slv.sample_pressure_at_coords(u, r_sm, z_sm)  # (F, 1, 8)
        return torch.sum(p.real ** 2 + 0.5 * p.imag ** 2) * 1e4

    # 1. Checkpointed vs uncheckpointed gradient consistency
    params = [ssp.eof_z, ssp.eof_range_coeffs, geo.u_global, H_param, mismatch.tla_tilt_u]
    L1 = eval_loss(use_ckpt=True)
    grads_ckpt = torch.autograd.grad(L1, params, retain_graph=False)
    L2 = eval_loss(use_ckpt=False)
    grads_nockpt = torch.autograd.grad(L2, params, retain_graph=False)
    for name, gc, gn in zip(["eof_z", "eof_range", "geo_u", "H", "tla_tilt"], grads_ckpt, grads_nockpt):
        diff = float(torch.max(torch.abs(gc - gn)).item())
        print(f"  Ckpt vs No-Ckpt max abs diff ({name}): {diff:.3e}")
        assert diff < 1e-11

    # 2. Central finite differences vs Adjoint gradients
    eps = 1e-6
    for name, p_tensor, g_adj in zip(["eof_z", "eof_range", "geo_u", "H", "tla_tilt"], params, grads_ckpt):
        flat_p = p_tensor.data.view(-1)
        flat_g = g_adj.view(-1)
        fd_g = torch.zeros_like(flat_g)
        with torch.no_grad():
            for idx in range(flat_p.numel()):
                orig = flat_p[idx].item()
                flat_p[idx] = orig + eps
                lp = float(eval_loss(use_ckpt=True).item())
                flat_p[idx] = orig - eps
                lm = float(eval_loss(use_ckpt=True).item())
                flat_p[idx] = orig
                fd_g[idx] = (lp - lm) / (2.0 * eps)
        rel_err = float((torch.norm(flat_g - fd_g) / (torch.norm(fd_g) + 1e-15)).item())
        print(f"  Adjoint vs CFD rel error ({name}): {rel_err:.3e}")
        assert rel_err < 1e-5, f"Gradient check failed on {name}: rel_err={rel_err}"


if __name__ == "__main__":
    test_thomas_and_wirtinger_adjoint()
    test_lloyds_mirror()
    test_pekeris_waveguide()
    test_upslope_wedge()
    test_adjoint_gradcheck_and_checkpoint()
    print("\nALL 5 STAGE-1 SOLVER SANITY CHECKS PASSED!")
