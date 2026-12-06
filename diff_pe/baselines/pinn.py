"""Weak-PDE Physics-Informed Neural Network (PINN) joint wavefield & geoacoustic/SSP baseline."""

from __future__ import annotations

import math
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from diff_pe.losses.hybrid_loss import bartlett_csdm_loss
from diff_pe.models.inr import GeoacousticFieldINR, PhysicsRegularizedSSP
from diff_pe.models.priors import PhysicsPriors
from diff_pe.solver.medium import DB_PER_KM_HZ_TO_NP_PER_M, build_soft_layered_medium
from diff_pe.solver.pe_solver import greene_self_starter


class WavefieldPINN(nn.Module):
    """Multi-frequency complex PE envelope surrogate u_theta(r, z, f) = (u_re, u_im).

    Takes physical coordinates (r [m], z [m], f_hz [Hz]) directly so PyTorch autograd
    computes exact physical derivatives du/dr and d^2u/dz^2 cleanly.
    Enforces exact surface Dirichlet condition u(r, 0, f) = 0 via smooth factor tanh(z / z_bc).
    """

    def __init__(
        self,
        r_max: float,
        z_max: float,
        f_min: float,
        f_max: float,
        hidden_dim: int = 96,
        n_layers: int = 4,
        n_rff: int = 16,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.r_max = float(max(r_max, 1.0))
        self.z_max = float(max(z_max, 1.0))
        self.f_min = float(f_min)
        self.f_span = float(max(f_max - f_min, 1.0))
        self.dtype = dtype

        # Fixed multi-scale Fourier positional encoding for oscillatory PE envelope
        B = torch.randn(3, n_rff, dtype=dtype) * torch.tensor([[3.5], [4.5], [1.5]], dtype=dtype)
        self.register_buffer("B_rff", B)

        in_dim = 3 + 2 * n_rff
        layers: List[nn.Module] = []
        dims = [in_dim] + [hidden_dim] * (n_layers - 1) + [2]
        for i in range(len(dims) - 1):
            lin = nn.Linear(dims[i], dims[i + 1], dtype=dtype)
            if i < len(dims) - 2:
                nn.init.xavier_uniform_(lin.weight)
            else:
                nn.init.normal_(lin.weight, mean=0.0, std=0.05)
            nn.init.zeros_(lin.bias)
            layers.append(lin)
        self.layers = nn.ModuleList(layers)

    def forward(self, r: torch.Tensor, z: torch.Tensor, f_hz: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        rn = (r / self.r_max) * 2.0 - 1.0
        zn = (z / self.z_max) * 2.0 - 1.0
        fn = ((f_hz - self.f_min) / self.f_span) * 2.0 - 1.0
        x = torch.stack([rn, zn, fn], dim=-1)  # (N, 3)

        proj = x @ self.B_rff  # (N, n_rff)
        h = torch.cat([x, torch.sin(proj), torch.cos(proj)], dim=-1)
        for lin in self.layers[:-1]:
            h = torch.tanh(lin(h))
        raw = self.layers[-1](h)

        # Smooth hard Dirichlet boundary factor u(r, 0) = 0 at sea surface
        bc_surf = torch.tanh(torch.clamp(z, min=0.0) / 12.0)
        return raw[..., 0] * bc_surf, raw[..., 1] * bc_surf

    def sample_pressure(self, r: torch.Tensor, z: torch.Tensor, f_hz: torch.Tensor, c0: float = 1500.0) -> torch.Tensor:
        u_re, u_im = self.forward(r, z, f_hz)
        u = torch.complex(u_re, u_im).to(torch.complex64 if self.dtype == torch.float32 else torch.complex128)
        k0 = (2.0 * math.pi / c0) * f_hz
        r_safe = torch.clamp(r, min=1.0)
        phase = k0 * r_safe
        carrier = torch.complex(torch.cos(phase), torch.sin(phase)).to(u.dtype)
        spread = (1.0 / torch.sqrt(r_safe)).to(u.dtype)
        return u * carrier * spread


def _interp1d(r_grid: torch.Tensor, y_grid: torch.Tensor, r_query: torch.Tensor) -> torch.Tensor:
    """Linear interpolation of 1D range profile onto unstructured collocation r_query."""
    r_c = torch.clamp(r_query, min=r_grid[0], max=r_grid[-1])
    idx_hi = torch.clamp(torch.searchsorted(r_grid, r_c, right=False), min=1, max=r_grid.numel() - 1)
    idx_lo = idx_hi - 1
    r0, r1 = r_grid[idx_lo], r_grid[idx_hi]
    w = (r_c - r0) / torch.clamp(r1 - r0, min=1e-6)
    return y_grid[idx_lo] + w * (y_grid[idx_hi] - y_grid[idx_lo])


def run_pinn_inversion(
    ssp_model: PhysicsRegularizedSSP,
    geo_model: GeoacousticFieldINR,
    bathy_fn: Callable[[torch.Tensor], torch.Tensor],
    freqs_hz: Sequence[float],
    z_s: float,
    r_max: float,
    z_max: float,
    receivers: Sequence[Dict[str, object]],
    n_iters: int = 650,
    n_col: int = 1024,
    lr: float = 2.5e-3,
    sponge_fraction: float = 0.22,
    sponge_strength: float = 0.08,
    c0: float = 1500.0,
    priors: Optional[PhysicsPriors] = None,
    seed: int = 2026,
    verbose: bool = True,
) -> Dict[str, object]:
    """Jointly optimize a weak-PDE WavefieldPINN surrogate + global geoacoustic/SSP parameters.

    Args:
        bathy_fn: Callable returning differentiable/interpolated bathymetry H(r) for any 1D tensor r.
        receivers: List of array dicts, each having:
            - r_recv: (S, M) or (M,) tensor [m]
            - z_recv: (S, M) or (M,) tensor [m]
            - r_obs: (F, S, M, M) or (F, M, M) complex tensor
            - eig_max: (F, S) or (F,) real tensor
        Each dict specifies observations aligned to `freqs_hz`.
    """
    t0 = time.time()
    torch.manual_seed(seed)
    dtype = ssp_model.dtype
    device = torch.device("cpu")

    # Standard pure-PINN environmental parameterization: global parameters without range/SIREN complexity
    ssp_model.range_dependent = False
    geo_model.set_range_dependent(False)

    f_t = torch.tensor(list(freqs_hz), device=device, dtype=dtype)
    n_f = int(f_t.numel())
    pinn = WavefieldPINN(r_max=r_max, z_max=z_max, f_min=float(f_t.min()), f_max=float(f_t.max()), dtype=dtype).to(device)

    if priors is None:
        priors = PhysicsPriors(w_eof=0.25, w_hamilton=0.20, w_geo_prior=0.02)

    params = [p for p in list(pinn.parameters()) + [ssp_model.eof_z, geo_model.u_global] if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(n_iters, 1), eta_min=lr * 0.08)

    # Pre-build Greene self-starter IC depth grid for exact r=0 anchoring
    n_z_ic = 96
    z_ic_grid = torch.linspace(max(2.0, 0.5 * z_max / n_z_ic), z_max, n_z_ic, device=device, dtype=dtype)
    k0_f = (2.0 * math.pi / c0) * f_t  # (F,)
    u_ic_target = greene_self_starter(z_ic_grid, z_s, k0_f.unsqueeze(-1))  # (F, N_zic) complex

    has_mud = "c_mud_top" in geo_model.param_names
    has_base = "c_base" in geo_model.param_names
    z_abs = z_max * (1.0 - sponge_fraction)

    def _compute_pde_res(r_pts: torch.Tensor, z_pts: torch.Tensor, f_pts: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        r_pts = r_pts.detach().requires_grad_(True)
        z_pts = z_pts.detach().requires_grad_(True)

        u_re, u_im = pinn(r_pts, z_pts, f_pts)
        du_re_dr = torch.autograd.grad(u_re.sum(), r_pts, create_graph=True)[0]
        du_im_dr = torch.autograd.grad(u_im.sum(), r_pts, create_graph=True)[0]
        du_re_dz = torch.autograd.grad(u_re.sum(), z_pts, create_graph=True)[0]
        du_im_dz = torch.autograd.grad(u_im.sum(), z_pts, create_graph=True)[0]
        d2u_re_dz2 = torch.autograd.grad(du_re_dz.sum(), z_pts, create_graph=True)[0]
        d2u_im_dz2 = torch.autograd.grad(du_im_dz.sum(), z_pts, create_graph=True)[0]

        # Evaluate water SSP and layered seabed medium pointwise at (r_pts, z_pts)
        c_water_mat, ssp_aux = ssp_model(r_pts[:1], z_pts)  # (1, N_col) since range_dependent=False
        c_water_pt = c_water_mat.squeeze(0)
        H_pt = bathy_fn(r_pts)
        g = geo_model.forward_global()

        delta_z = 2.0
        w_ws = torch.sigmoid((z_pts - H_pt) / delta_z)
        h1 = torch.clamp(g["h_sed"], min=1e-3)
        c1 = g["c_sed_top"] + g["dc_sed"] * torch.clamp((z_pts - H_pt) / h1, min=0.0, max=1.0)
        if has_mud and has_base:
            z1 = H_pt + h1
            z2 = z1 + torch.clamp(g["h_mud"], min=1e-3)
            w12 = torch.sigmoid((z_pts - z1) / delta_z)
            w23 = torch.sigmoid((z_pts - z2) / delta_z)
            c2 = g["c_mud_top"] + g["dc_mud"] * torch.clamp((z_pts - z1) / torch.clamp(g["h_mud"], min=1e-3), min=0.0, max=1.0)
            w_w = 1.0 - w_ws
            w_s = w_ws * (1.0 - w12)
            w_m = w_ws * w12 * (1.0 - w23)
            w_b = w_ws * w12 * w23
            c_pt = 1.0 / (w_w / c_water_pt + w_s / c1 + w_m / c2 + w_b / g["c_base"])
            alp_pt = w_s * g["alpha_sed"] + w_m * g["alpha_mud"] + w_b * g["alpha_base"]
        elif has_base:
            w12 = torch.sigmoid((z_pts - (H_pt + h1)) / delta_z)
            w_w = 1.0 - w_ws
            w_s = w_ws * (1.0 - w12)
            w_b = w_ws * w12
            c_pt = 1.0 / (w_w / c_water_pt + w_s / c1 + w_b / g["c_base"])
            alp_pt = w_s * g["alpha_sed"] + w_b * g["alpha_base"]
        else:
            c_pt = 1.0 / ((1.0 - w_ws) / c_water_pt + w_ws / c1)
            alp_pt = w_ws * g["alpha_sed"]

        k0 = (2.0 * math.pi / c0) * f_pts
        ramp = torch.clamp((z_pts - z_abs) / max(z_max - z_abs, 1e-6), min=0.0, max=1.0)
        alp_np = alp_pt * f_pts * DB_PER_KM_HZ_TO_NP_PER_M + sponge_strength * (ramp ** 3)

        k_re = 2.0 * math.pi * f_pts / c_pt
        # Complex squared refractive index deviation m = (k_c^2 - k0^2) / k0^2
        m_re = ((k_re * k_re - alp_np * alp_np) - k0 * k0) / (k0 * k0)
        m_im = (2.0 * k_re * alp_np) / (k0 * k0)

        # Normalized paraxial PE residual: (2i/k0)*du/dr + (1/k0^2)*d2u/dz2 + (m_re + i*m_im)*u = 0
        res_re = (-2.0 / k0) * du_im_dr + (1.0 / (k0 * k0)) * d2u_re_dz2 + m_re * u_re - m_im * u_im
        res_im = (2.0 / k0) * du_re_dr + (1.0 / (k0 * k0)) * d2u_im_dz2 + m_re * u_im + m_im * u_re
        return res_re, res_im, ssp_aux

    history: List[Dict[str, float]] = []
    n_evals = 0
    for it in range(n_iters):
        opt.zero_grad(set_to_none=True)

        # Sample interior collocation points across (r, z, f)
        r_col = torch.empty(n_col, device=device, dtype=dtype).uniform_(15.0, r_max)
        z_col = torch.empty(n_col, device=device, dtype=dtype).uniform_(2.0, z_max - 2.0)
        f_idx_col = torch.randint(0, n_f, (n_col,), device=device)
        f_col = f_t[f_idx_col]

        res_re, res_im, ssp_aux = _compute_pde_res(r_col, z_col, f_col)
        l_pde = torch.mean(res_re ** 2 + res_im ** 2)

        # Initial condition at r=0 (Greene self-starter)
        r_ic = torch.zeros(n_f * n_z_ic, device=device, dtype=dtype)
        z_ic = z_ic_grid.repeat(n_f)
        f_ic = f_t.repeat_interleave(n_z_ic)
        u_ic_re, u_ic_im = pinn(r_ic, z_ic, f_ic)
        l_ic = torch.mean(
            (u_ic_re - u_ic_target.real.reshape(-1)) ** 2
            + (u_ic_im - u_ic_target.imag.reshape(-1)) ** 2
        )

        # Bottom boundary condition z = z_max -> u = 0
        n_bc = 128
        r_bc = torch.empty(n_bc, device=device, dtype=dtype).uniform_(0.0, r_max)
        z_bc = torch.full((n_bc,), z_max, device=device, dtype=dtype)
        f_bc = f_t[torch.randint(0, n_f, (n_bc,), device=device)]
        u_b_re, u_b_im = pinn(r_bc, z_bc, f_bc)
        l_bc = torch.mean(u_b_re ** 2 + u_b_im ** 2)

        # Receiver array observation matching (Bartlett CSDM loss)
        l_data_list = []
        for arr in receivers:
            r_rec = torch.as_tensor(arr["r_recv"], device=device, dtype=dtype)
            z_rec = torch.as_tensor(arr["z_recv"], device=device, dtype=dtype)
            r_obs = torch.as_tensor(arr["r_obs"], device=device)
            eig_max = torch.as_tensor(arr["eig_max"], device=device, dtype=dtype)
            # Evaluate pinn across all training freqs at receiver coordinates
            orig_shape = r_rec.shape  # (S, M) or (M,)
            n_pts = r_rec.numel()
            r_rep = r_rec.reshape(-1).repeat(n_f)
            z_rep = z_rec.reshape(-1).repeat(n_f)
            f_rep = f_t.repeat_interleave(n_pts)
            p_pred = pinn.sample_pressure(r_rep, z_rep, f_rep, c0=c0).reshape(n_f, *orig_shape)
            if p_pred.ndim == 3:
                # p_pred is (F, S, M), r_obs is (F, S, M, M)
                pass
            l_arr, _ = bartlett_csdm_loss(p_pred, r_obs, eig_max=eig_max)
            l_data_list.append(l_arr)
        l_data = torch.mean(torch.stack(l_data_list))

        l_prior, _ = priors(ssp_model, geo_model, ssp_aux)
        # Weight schedule ramps observation term gently after starter/PDE settle
        w_data = 0.5 + 2.5 * min(1.0, (it + 1) / max(0.35 * n_iters, 1.0))
        loss = 2.0 * l_pde + 4.0 * l_ic + 2.0 * l_bc + w_data * l_data + 0.05 * l_prior

        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()
        sched.step()
        n_evals += 1

        if verbose and (it == 0 or (it + 1) % max(1, n_iters // 4) == 0 or it == n_iters - 1):
            b_est = 1.0 - float(l_data.detach().item())
            print(
                f"[PINN {it+1}/{n_iters}] total={loss.item():.4f} | pde={l_pde.item():.4e} "
                f"| ic={l_ic.item():.4f} | bartlett={b_est:.4f}",
                flush=True,
            )
        if it == 0 or (it + 1) % 25 == 0 or it == n_iters - 1:
            history.append({
                "iter": float(it + 1),
                "total": float(loss.detach().item()),
                "pde_loss": float(l_pde.detach().item()),
                "bartlett_pinn": float(1.0 - l_data.detach().item()),
            })

    # Dense validation PDE residual check (quantifies weak-PDE physics violation vs hard PE=0)
    torch.manual_seed(seed + 999)
    n_val = 1536
    r_val = torch.empty(n_val, device=device, dtype=dtype).uniform_(25.0, r_max)
    z_val = torch.empty(n_val, device=device, dtype=dtype).uniform_(3.0, z_max - 5.0)
    f_val = f_t[torch.randint(0, n_f, (n_val,), device=device)]
    res_re_v, res_im_v, _ = _compute_pde_res(r_val, z_val, f_val)
    with torch.no_grad():
        u_v_re, u_v_im = pinn(r_val, z_val, f_val)
        pde_rms = float(torch.sqrt(torch.mean(res_re_v ** 2 + res_im_v ** 2)).item())
        u_rms = float(torch.sqrt(torch.mean(u_v_re ** 2 + u_v_im ** 2) + 1e-12).item())
        pde_rel = pde_rms / max(u_rms, 1e-8)

    return {
        "pinn": pinn,
        "pde_residual_rms": pde_rms,
        "pde_residual_rel": pde_rel,
        "n_forward_evals": int(n_evals),
        "elapsed_s": float(time.time() - t0),
        "history": history,
    }
