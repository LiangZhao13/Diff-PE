"""Energy-conserving differentiable wide-angle Split-Step Padé Parabolic Equation solver."""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .medium import DB_PER_KM_HZ_TO_NP_PER_M
from .pade import compute_pade_coefficients
from .thomas import solve_tridiagonal


def greene_self_starter(
    z: torch.Tensor,
    z_s: torch.Tensor | float,
    k0: torch.Tensor,
    rho0: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Wide-angle Greene self-starter for a 3D cylindrical point source.

    Matches unit point source p_free(R) = exp(i*k0*R) / R at R=1 m.
    Returns v0(f, z) = u0(f, z) / sqrt(rho(0, z)) with shape (..., N_z) complex.

    Args:
        z: Depth grid (N_z,), float.
        z_s: Source depth(s), scalar or shape (..., 1).
        k0: Reference wavenumber 2*pi*f/c0, shape (F, 1) or scalar.
        rho0: Density profile at r=0, shape (..., N_z). If None, assumes 1.0.
    """
    z_s_t = torch.as_tensor(z_s, device=z.device, dtype=z.dtype)
    if z_s_t.ndim == 0:
        z_s_t = z_s_t.view(1, 1)
    elif z_s_t.ndim == 1:
        z_s_t = z_s_t.unsqueeze(-1)

    k0_t = torch.as_tensor(k0, device=z.device, dtype=z.dtype)
    if k0_t.ndim == 0:
        k0_t = k0_t.view(1, 1)
    elif k0_t.ndim == 1:
        k0_t = k0_t.unsqueeze(-1)

    z_row = z.view(1, -1)

    def _greene_raw(xi: torch.Tensor) -> torch.Tensor:
        return (1.4467 - 0.4201 * xi * xi) * torch.exp(-(xi * xi) / 3.0512)

    # Exact analytical integral of (1.4467 - 0.4201 * xi^2) * exp(-xi^2 / 3.0512):
    # sqrt(3.0512 * pi) * (1.4467 - 0.4201 * 3.0512 / 2) = 2.49485118...
    # Ratio sqrt(2*pi) / integral_raw = 1.0047202...
    c_norm = math.sqrt(2.0 * math.pi) / (
        math.sqrt(3.0512 * math.pi) * (1.4467 - 0.4201 * 3.0512 / 2.0)
    )

    xi_minus = k0_t * (z_row - z_s_t)
    xi_plus = k0_t * (z_row + z_s_t)
    g = c_norm * (_greene_raw(xi_minus) - _greene_raw(xi_plus))

    amp = torch.sqrt(k0_t) * g
    phase = complex(math.cos(math.pi / 4.0), math.sin(math.pi / 4.0))
    u0 = amp.to(torch.complex128 if z.dtype == torch.float64 else torch.complex64) * phase
    if rho0 is not None:
        u0 = u0 / torch.sqrt(rho0)
    return u0


def _build_depth_tridiag_M(
    rho_step: torch.Tensor, dz: float
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build symmetric energy-conserving tridiagonal depth operator M for v = u/sqrt(rho).

    Args:
        rho_step: Density profile along depth, shape (..., N_z).
        dz: Depth grid spacing.

    Returns:
        dl: Subdiagonal (..., N_z - 1)
        d: Main diagonal (..., N_z)
        du: Superdiagonal (..., N_z - 1)
    """
    inv_dz2 = 1.0 / (dz * dz)
    # Interface densities rho_{j+1/2} for j = 0 .. N_z - 2
    rho_half = 0.5 * (rho_step[..., :-1] + rho_step[..., 1:])
    off_diag = torch.sqrt(rho_step[..., :-1] * rho_step[..., 1:]) / rho_half * inv_dz2

    # Main diagonal: -rho_j / dz^2 * (1/rho_{j-1/2} + 1/rho_{j+1/2})
    inv_rho_half = 1.0 / rho_half
    inv_rho_left = torch.cat([1.0 / rho_step[..., :1], inv_rho_half], dim=-1)
    inv_rho_right = torch.cat([inv_rho_half, 1.0 / rho_step[..., -1:]], dim=-1)
    diag = -rho_step * (inv_rho_left + inv_rho_right) * inv_dz2

    return off_diag, diag, off_diag


def _apply_tridiag_rhs(
    dl: torch.Tensor, d: torch.Tensor, du: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    """Compute matrix-vector product T v where T is tridiagonal (dl, d, du)."""
    out = d * v
    out[..., 1:] = out[..., 1:] + dl * v[..., :-1]
    out[..., :-1] = out[..., :-1] + du * v[..., 1:]
    return out


class DiffPESolver(nn.Module):
    """Differentiable Wide-Angle Energy-Conserving Split-Step Padé PE Solver.

    Features:
      - Custom C++17 OpenMP batched Thomas solver + exact Wirtinger Adjoint VJP
      - Gradient checkpointing over range chunks to bound memory to O(sqrt(N_r) * N_z)
      - Batched multi-frequency (or multi-particle * multi-frequency) vectorization
      - Differentiable bilinear envelope interpolation + exact analytical exp(i*k0*r)/sqrt(r)
        extraction at arbitrary 2D receiver coordinates (r_m, z_m).
    """

    def __init__(
        self,
        freqs: Sequence[float],
        z_grid: torch.Tensor,
        dr: float,
        n_steps: int,
        c0: float = 1500.0,
        n_pade: int = 4,
        theta_rot: float = 0.0,
        checkpoint_chunk: Optional[int] = None,
        dtype: torch.dtype = torch.complex128,
    ) -> None:
        super().__init__()
        self.freqs = [float(f) for f in freqs]
        self.n_freqs = len(self.freqs)
        self.dr = float(dr)
        self.n_steps = int(n_steps)
        self.c0 = float(c0)
        self.n_pade = int(n_pade)
        self.theta_rot = float(theta_rot)
        self.cdtype = dtype
        self.rdtype = torch.float64 if dtype == torch.complex128 else torch.float32

        z_t = torch.as_tensor(z_grid, dtype=self.rdtype)
        self.register_buffer("z_grid", z_t)
        self.dz = float((z_t[1] - z_t[0]).item())
        self.n_z = int(z_t.numel())

        if checkpoint_chunk is None:
            self.checkpoint_chunk = max(1, int(math.sqrt(max(n_steps, 1))))
        else:
            self.checkpoint_chunk = max(1, int(checkpoint_chunk))

        freqs_t = torch.tensor(self.freqs, dtype=self.rdtype)
        k0_t = 2.0 * math.pi * freqs_t / self.c0  # (F,)
        self.register_buffer("freqs_t", freqs_t)
        self.register_buffer("k0_t", k0_t)

        # Precompute Split-Step Padé coefficients (F, n_pade)
        a_list = []
        b_list = []
        for f_val in self.freqs:
            kappa = (2.0 * math.pi * f_val / self.c0) * self.dr
            a_np, b_np = compute_pade_coefficients(kappa, n_pade=self.n_pade, theta_rot=self.theta_rot)
            a_list.append(a_np)
            b_list.append(b_np)
        a_arr = np.stack(a_list, axis=0)  # (F, P)
        b_arr = np.stack(b_list, axis=0)  # (F, P)
        self.register_buffer("pade_a", torch.tensor(a_arr, dtype=self.cdtype))
        self.register_buffer("pade_b", torch.tensor(b_arr, dtype=self.cdtype))

    def _step_chunk(
        self,
        v_in: torch.Tensor,
        c_chunk: torch.Tensor,
        rho_chunk: torch.Tensor,
        alpha_chunk: torch.Tensor,
        sponge_np: torch.Tensor,
        save_steps: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """March PE through a range chunk of steps (vectorized operator construction)."""
        L = c_chunk.shape[-2]
        v = v_in
        u_steps = [] if save_steps else None

        # Pre-expand frequency tensors cleanly to match leading dims of v: (*batch, F, 1)
        f_col = self.freqs_t.view(*([1] * (v.ndim - 2)), self.n_freqs, 1)
        k0_col = self.k0_t.view(*([1] * (v.ndim - 2)), self.n_freqs, 1)
        inv_k02_c = (1.0 / (k0_col * k0_col)).to(self.cdtype).unsqueeze(-2)  # (..., F, 1, 1)

        two_pi_f = (2.0 * math.pi) * f_col.unsqueeze(-2)          # (..., F, 1, 1)
        alpha_scale = (f_col * DB_PER_KM_HZ_TO_NP_PER_M).unsqueeze(-2)
        sponge_row = sponge_np.view(*([1] * (v.ndim - 1)), 1, self.n_z)

        # Vectorize depth operator M and complex k over all L steps in chunk at once!
        # chunk tensors: (..., L, N_z) -> insert F dim at -3: (..., 1, L, N_z)
        c_b = c_chunk.unsqueeze(-3)
        rho_b = rho_chunk.unsqueeze(-3)
        alp_b = alpha_chunk.unsqueeze(-3)

        m_dl_all, m_d_all, m_du_all = _build_depth_tridiag_M(rho_b, self.dz)
        k_re_all = two_pi_f / c_b
        k_im_all = alp_b * alpha_scale + sponge_row
        k_c_all = torch.complex(k_re_all, k_im_all).to(self.cdtype)
        k02_c = (k0_col * k0_col).to(self.cdtype).unsqueeze(-2)
        k2_minus_k02_all = k_c_all * k_c_all - k02_c

        x_dl_all = (m_dl_all.to(self.cdtype) * inv_k02_c).expand(*v.shape[:-1], L, self.n_z - 1)
        x_du_all = (m_du_all.to(self.cdtype) * inv_k02_c).expand(*v.shape[:-1], L, self.n_z - 1)
        x_d_all = (m_d_all.to(self.cdtype) + k2_minus_k02_all) * inv_k02_c
        sqrt_rho_all = torch.sqrt(rho_b.to(self.cdtype)) if save_steps else None

        a_all = self.pade_a.view(*([1] * (v.ndim - 2)), self.n_freqs, self.n_pade)
        b_all = self.pade_b.view(*([1] * (v.ndim - 2)), self.n_freqs, self.n_pade)

        for s in range(L):
            x_dl = x_dl_all[..., s, :]
            x_du = x_du_all[..., s, :]
            x_d = x_d_all[..., s, :]

            for l_idx in range(self.n_pade):
                a_l = a_all[..., l_idx : l_idx + 1]
                b_l = b_all[..., l_idx : l_idx + 1]
                rhs = _apply_tridiag_rhs(a_l * x_dl, 1.0 + a_l * x_d, a_l * x_du, v)
                v = solve_tridiagonal(b_l * x_dl, 1.0 + b_l * x_d, b_l * x_du, rhs)

            if save_steps:
                u_steps.append(sqrt_rho_all[..., s, :] * v)

        u_hist = torch.stack(u_steps, dim=-2) if save_steps else None
        return v, u_hist

    def forward_envelope(
        self,
        z_s: torch.Tensor | float,
        c_field: torch.Tensor,
        rho_field: torch.Tensor,
        alpha_kmhz: torch.Tensor,
        sponge_np: torch.Tensor,
        keep_range_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """March Split-Step Padé PE from r=0 to r=n_steps*dr.

        Args:
            z_s: Source depth in meters (scalar or leading-batch tensor).
            c_field: Sound speed (..., N_r_steps, N_z) where N_r_steps >= n_steps.
                Index s corresponds to step from r_s to r_{s+1} (evaluated at midpoint/end).
            rho_field: Density (..., N_r_steps, N_z).
            alpha_kmhz: Attenuation in dB/(km*Hz) (..., N_r_steps, N_z).
            sponge_np: Absorbing sponge (N_z,).
            keep_range_indices: Optional 1D int tensor of range grid indices [1..n_steps]
                to store (reduces memory when only specific range windows are needed).
                If None, returns all steps [1..n_steps] -> shape (..., F, n_steps, N_z).

        Returns:
            u_out: Envelope u(r, z) = sqrt(rho)*v at requested range steps.
        """
        device = c_field.device
        z = self.z_grid.to(device=device, dtype=self.rdtype)
        sponge = sponge_np.to(device=device, dtype=self.rdtype)

        # Initial field v0 at r=0: (*batch, F, N_z)
        rho0 = rho_field[..., 0, :].unsqueeze(-2)  # (..., 1, N_z)
        k0_col = self.k0_t.to(device=device, dtype=self.rdtype).view(
            *([1] * (c_field.ndim - 2)), self.n_freqs, 1
        )
        v = greene_self_starter(z, z_s, k0_col, rho0=rho0)

        need_grad = torch.is_grad_enabled() and (
            c_field.requires_grad
            or rho_field.requires_grad
            or alpha_kmhz.requires_grad
            or (isinstance(z_s, torch.Tensor) and z_s.requires_grad)
        )

        # If keeping specific range indices, we still chunk through all n_steps
        # and slice after each chunk to avoid storing unused dense fields
        chunk_outputs = []
        keep_set = None
        if keep_range_indices is not None:
            keep_np = keep_range_indices.detach().cpu().numpy().tolist()
            keep_set = {int(idx): pos for pos, idx in enumerate(keep_np)}

        for start in range(0, self.n_steps, self.checkpoint_chunk):
            end = min(start + self.checkpoint_chunk, self.n_steps)
            c_c = c_field[..., start:end, :]
            rho_c = rho_field[..., start:end, :]
            alp_c = alpha_kmhz[..., start:end, :]

            # Determine if this chunk contains any kept range index (1-indexed step start+1..end)
            if keep_set is None:
                save_this = True
            else:
                save_this = any((step_idx in keep_set) for step_idx in range(start + 1, end + 1))

            if need_grad:
                v, u_chunk = checkpoint(
                    lambda v_arg, cc, rc, ac: self._step_chunk(
                        v_arg, cc, rc, ac, sponge, save_steps=save_this
                    ),
                    v,
                    c_c,
                    rho_c,
                    alp_c,
                    use_reentrant=False,
                )
            else:
                v, u_chunk = self._step_chunk(v, c_c, rho_c, alp_c, sponge, save_steps=save_this)

            if save_this and u_chunk is not None:
                if keep_set is None:
                    chunk_outputs.append(u_chunk)
                else:
                    local_indices = [
                        (keep_set[step_idx], step_idx - (start + 1))
                        for step_idx in range(start + 1, end + 1)
                        if step_idx in keep_set
                    ]
                    for global_pos, local_idx in local_indices:
                        chunk_outputs.append((global_pos, u_chunk[..., local_idx, :]))

        if keep_set is None:
            return torch.cat(chunk_outputs, dim=-2)
        else:
            # Reassemble in exact order of keep_range_indices
            ordered = [None] * len(keep_set)
            for global_pos, tensor_slice in chunk_outputs:
                ordered[global_pos] = tensor_slice
            return torch.stack(ordered, dim=-2)

    def sample_pressure_at_coords(
        self,
        u_grid: torch.Tensor,
        r_recv: torch.Tensor,
        z_recv: torch.Tensor,
        r_start_step: int = 1,
    ) -> torch.Tensor:
        """Differentiable bilinear interpolation of envelope u(r, z) + exact phase factor.

        CRITICAL: Interpolates slowly-varying envelope u first, THEN multiplies by exact
        analytical exp(i * k0 * r_recv) / sqrt(r_recv) so horizontal/tilted arrays preserve
        exact phase across sub-grid range offsets!

        Args:
            u_grid: Envelope tensor of shape (..., F, N_r_stored, N_z) corresponding to
                range steps r = r_start_step * dr ... (r_start_step + N_r_stored - 1) * dr.
            r_recv: Receiver range(s) in meters, shape (M,) or (..., M). Must be >= r_start_step*dr.
            z_recv: Receiver depth(s) in meters, shape (M,) or (..., M).
            r_start_step: Starting integer range step index in u_grid (default 1).

        Returns:
            p_recv: Complex pressure of shape (..., F, M).
        """
        device = u_grid.device
        r_t = torch.as_tensor(r_recv, device=device, dtype=self.rdtype)
        z_t = torch.as_tensor(z_recv, device=device, dtype=self.rdtype)

        n_r_stored = u_grid.shape[-2]
        n_z = u_grid.shape[-1]

        # Handle snapshot dimensions in r_recv/z_recv when u_grid is (F, N_r, N_z)
        # or (B, F, N_r, N_z) and r_recv is (S, M) or (M,)
        squeeze_snapshot = False
        recv_extra_shape = None
        if r_t.ndim >= 2 and (u_grid.ndim == 3 or (u_grid.ndim == 4 and r_t.shape[0] != u_grid.shape[0])):
            recv_extra_shape = r_t.shape[:-1]
            m_dim = r_t.shape[-1]
            r_flat = r_t.reshape(-1)
            z_flat = z_t.reshape(-1)
        else:
            r_flat = r_t
            z_flat = z_t

        # Continuous grid coordinates
        ir_f = r_flat / self.dr - float(r_start_step)
        iz_f = z_flat / self.dz - 1.0  # since z[0] = dz

        ir_f = torch.clamp(ir_f, min=0.0, max=max(float(n_r_stored - 1) - 1e-7, 0.0))
        iz_f = torch.clamp(iz_f, min=0.0, max=max(float(n_z - 1) - 1e-7, 0.0))

        ir0 = torch.floor(ir_f).long()
        iz0 = torch.floor(iz_f).long()
        ir1 = torch.clamp(ir0 + 1, max=n_r_stored - 1)
        iz1 = torch.clamp(iz0 + 1, max=n_z - 1)

        wr = (ir_f - ir0.to(self.rdtype)).to(self.cdtype)
        wz = (iz_f - iz0.to(self.rdtype)).to(self.cdtype)

        # Gather the 4 corners along (-2, -1)
        u_flat = u_grid.reshape(*u_grid.shape[:-2], n_r_stored * n_z)

        def _gather_corner(ir_idx: torch.Tensor, iz_idx: torch.Tensor) -> torch.Tensor:
            flat_idx = ir_idx * n_z + iz_idx
            if flat_idx.ndim == 1:
                return u_flat[..., flat_idx]
            target_shape = (*u_flat.shape[:-1], flat_idx.shape[-1])
            exp_idx = flat_idx.unsqueeze(-2).expand(*target_shape)
            return torch.gather(u_flat, dim=-1, index=exp_idx)

        u00 = _gather_corner(ir0, iz0)
        u01 = _gather_corner(ir0, iz1)
        u10 = _gather_corner(ir1, iz0)
        u11 = _gather_corner(ir1, iz1)

        if wr.ndim == 1:
            wr_b = wr.view(*([1] * (u00.ndim - 1)), -1)
            wz_b = wz.view(*([1] * (u00.ndim - 1)), -1)
            r_b = r_flat.view(*([1] * (u00.ndim - 1)), -1)
        else:
            wr_b = wr.unsqueeze(-2)
            wz_b = wz.unsqueeze(-2)
            r_b = r_flat.unsqueeze(-2)

        u_interp = (
            (1.0 - wr_b) * (1.0 - wz_b) * u00
            + (1.0 - wr_b) * wz_b * u01
            + wr_b * (1.0 - wz_b) * u10
            + wr_b * wz_b * u11
        )

        # Exact analytical cylindrical phase and spreading factor
        k0_col = self.k0_t.to(device=device, dtype=self.rdtype).view(
            *([1] * (u_interp.ndim - 2)), self.n_freqs, 1
        )
        phase_arg = k0_col * torch.clamp(r_b, min=1e-3)
        carrier = torch.complex(torch.cos(phase_arg), torch.sin(phase_arg)).to(self.cdtype)
        spread = (1.0 / torch.sqrt(torch.clamp(r_b, min=1e-3))).to(self.cdtype)
        p_out = u_interp * carrier * spread

        if recv_extra_shape is not None:
            p_out = p_out.reshape(*p_out.shape[:-1], *recv_extra_shape, m_dim)
        return p_out

    def forward_field(
        self,
        z_s: torch.Tensor | float,
        c_field: torch.Tensor,
        rho_field: torch.Tensor,
        alpha_kmhz: torch.Tensor,
        sponge_np: torch.Tensor,
    ) -> torch.Tensor:
        """Compute full 2D complex pressure field p(f, r_step, z) for r = dr .. n_steps*dr."""
        u = self.forward_envelope(z_s, c_field, rho_field, alpha_kmhz, sponge_np)
        r_steps = (
            torch.arange(1, self.n_steps + 1, device=c_field.device, dtype=self.rdtype) * self.dr
        )
        k0_col = self.k0_t.to(device=c_field.device, dtype=self.rdtype).view(
            *([1] * (u.ndim - 3)), self.n_freqs, 1, 1
        )
        r_col = r_steps.view(*([1] * (u.ndim - 2)), self.n_steps, 1)
        phase_arg = k0_col * r_col
        carrier = torch.complex(torch.cos(phase_arg), torch.sin(phase_arg)).to(self.cdtype)
        spread = (1.0 / torch.sqrt(r_col)).to(self.cdtype)
        return u * carrier * spread
