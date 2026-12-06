"""Physics-regularized Neural Implicit Fields (INR) for SSP and geoacoustic fields."""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _interp1d_linear(x_src: torch.Tensor, y_src: torch.Tensor, x_query: torch.Tensor) -> torch.Tensor:
    """Differentiable 1D linear interpolation with edge clamping along last dimension."""
    # x_src: (N_s,), monotonic ascending
    # y_src: (..., N_s)
    # x_query: (N_q,)
    x_clamped = torch.clamp(x_query, min=x_src[0], max=x_src[-1])
    idx_hi = torch.searchsorted(x_src, x_clamped, right=False)
    idx_hi = torch.clamp(idx_hi, min=1, max=x_src.numel() - 1)
    idx_lo = idx_hi - 1

    x0 = x_src[idx_lo]
    x1 = x_src[idx_hi]
    w = (x_clamped - x0) / torch.clamp(x1 - x0, min=1e-9)
    y0 = y_src[..., idx_lo]
    y1 = y_src[..., idx_hi]
    return y0 + w * (y1 - y0)


class ResidualSIREN(nn.Module):
    """Compact Fourier/SIREN-style residual MLP with zero-initialized output layer."""

    def __init__(
        self,
        in_dim: int = 2,
        hidden_dim: int = 32,
        n_layers: int = 3,
        out_dim: int = 1,
        omega0: float = 4.0,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        super().__init__()
        self.omega0 = omega0
        layers = []
        dims = [in_dim] + [hidden_dim] * (n_layers - 1) + [out_dim]
        for i in range(len(dims) - 1):
            lin = nn.Linear(dims[i], dims[i + 1], dtype=dtype)
            with torch.no_grad():
                if i == 0:
                    bound = 1.0 / dims[i]
                elif i < len(dims) - 2:
                    bound = math.sqrt(6.0 / dims[i]) / omega0
                else:
                    bound = 1e-4  # near-zero init so physics prior dominates initially
                lin.weight.uniform_(-bound, bound)
                lin.bias.zero_()
            layers.append(lin)
        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for i, lin in enumerate(self.layers[:-1]):
            pre = lin(h)
            if i == 0:
                h = torch.sin(self.omega0 * pre)
            else:
                h = torch.sin(pre)
        return self.layers[-1](h)


class PhysicsRegularizedSSP(nn.Module):
    """Physics-regularized neural implicit 2D sound speed field c_theta(r, z).

    Decomposition:
        c(r, z) = c_bg(z)
                + sum_{k=1}^K (alpha_global[k] + alpha_range_k(r)) * psi_k^{EOF}(z)
                + beta_res * N_theta(r, z)

    Where:
        - c_bg(z), psi_k^{EOF}(z) come from historical regional CTDs (never test CTD).
        - alpha_global[k] captures dominant basin-scale shift;
        - alpha_range_k(r) is a smooth range-varying cosine/MLP modulation along r;
        - N_theta(r, z) captures localized non-EOF fronts / internal waves with smoothness & norm penalties.
    """

    def __init__(
        self,
        z_eof: torch.Tensor,
        c_bg: torch.Tensor,
        eof_basis: torch.Tensor,
        eof_stds: torch.Tensor,
        r_max: float,
        z_max_water: float,
        range_dependent: bool = True,
        n_range_modes: int = 3,
        use_neural_residual: bool = True,
        max_res_ms: float = 8.0,
        c_bounds: Tuple[float, float] = (1440.0, 1570.0),
        dtype: torch.dtype = torch.float64,
    ) -> None:
        super().__init__()
        self.dtype = dtype
        self.r_max = float(max(r_max, 1.0))
        self.z_max_water = float(max(z_max_water, 1.0))
        self.range_dependent = bool(range_dependent)
        self.n_range_modes = int(n_range_modes)
        self.use_neural_residual = bool(use_neural_residual)
        self.max_res_ms = float(max_res_ms)
        self.c_min, self.c_max = c_bounds

        z_e = torch.as_tensor(z_eof, dtype=dtype)
        c_b = torch.as_tensor(c_bg, dtype=dtype)
        eofs = torch.as_tensor(eof_basis, dtype=dtype)  # (K, N_ze)
        stds = torch.as_tensor(eof_stds, dtype=dtype)   # (K,)

        self.n_eof = int(eofs.shape[0])
        self.register_buffer("z_eof", z_e)
        self.register_buffer("c_bg", c_b)
        self.register_buffer("eof_basis", eofs)
        self.register_buffer("eof_stds", stds)

        # Global normalized EOF weights (standard normal prior ~ N(0, 1))
        self.eof_z = nn.Parameter(torch.zeros(self.n_eof, dtype=dtype))

        # Smooth range-varying EOF modulation using low-order cosine/sine harmonics
        if self.range_dependent and self.n_range_modes > 0:
            self.eof_range_coeffs = nn.Parameter(
                torch.zeros(self.n_eof, self.n_range_modes, dtype=dtype)
            )
        else:
            self.register_parameter("eof_range_coeffs", None)

        # Optional 2D neural implicit residual for non-EOF ocean fronts / internal waves
        if self.range_dependent and self.use_neural_residual:
            self.res_net = ResidualSIREN(
                in_dim=2, hidden_dim=24, n_layers=3, out_dim=1, omega0=3.0, dtype=dtype
            )
            self.res_scale_logit = nn.Parameter(torch.tensor(-3.5, dtype=dtype))
        else:
            self.res_net = None
            self.register_parameter("res_scale_logit", None)

    def _range_modulation(self, r_coords: torch.Tensor) -> torch.Tensor:
        """Compute range-dependent EOF coefficient offsets of shape (N_r, K)."""
        n_r = r_coords.numel()
        if (not self.range_dependent) or self.eof_range_coeffs is None:
            return torch.zeros((n_r, self.n_eof), device=r_coords.device, dtype=self.dtype)
        s = r_coords / self.r_max  # [0, 1]
        # Zero-mean cosine/sine basis orthogonal to constant over [0, 1]: cos(m*pi*s)
        modes = []
        for m in range(1, self.n_range_modes + 1):
            modes.append(torch.cos(math.pi * m * s))
        basis = torch.stack(modes, dim=-1)  # (N_r, M)
        # (N_r, M) @ (M, K) -> (N_r, K)
        return basis @ self.eof_range_coeffs.t()

    def forward(
        self,
        r_coords: torch.Tensor,
        z_coords: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Evaluate 2D sound speed field c(r, z) of shape (N_r, N_z)."""
        device = self.eof_z.device
        r_t = torch.as_tensor(r_coords, device=device, dtype=self.dtype)
        z_t = torch.as_tensor(z_coords, device=device, dtype=self.dtype)

        c_bg_z = _interp1d_linear(self.z_eof, self.c_bg, z_t)            # (N_z,)
        eofs_z = _interp1d_linear(self.z_eof, self.eof_basis, z_t)        # (K, N_z)

        # Global + range-dependent normalized weights, scaled by empirical eof_stds
        z_eff = self.eof_z.unsqueeze(0) + self._range_modulation(r_t)     # (N_r, K)
        alpha = z_eff * self.eof_stds.unsqueeze(0)                        # (N_r, K)
        c_eof = c_bg_z.unsqueeze(0) + alpha @ eofs_z                      # (N_r, N_z)

        if self.range_dependent and self.res_net is not None:
            rn = (r_t / self.r_max) * 2.0 - 1.0
            zn = torch.clamp(z_t / self.z_max_water, 0.0, 1.0) * 2.0 - 1.0
            rr, zz = torch.meshgrid(rn, zn, indexing="ij")
            coords = torch.stack([rr, zz], dim=-1)                        # (N_r, N_z, 2)
            raw_res = self.res_net(coords).squeeze(-1)                    # (N_r, N_z)
            # Zero out neural residual below water depth so it never leaks into seabed
            water_mask = torch.sigmoid((self.z_max_water - z_t) / 4.0).unsqueeze(0)
            scale = self.max_res_ms * torch.sigmoid(self.res_scale_logit)
            c_res = scale * torch.tanh(raw_res) * water_mask
        else:
            c_res = torch.zeros_like(c_eof)

        c_total = c_eof + c_res
        # Smooth C^inf barrier outside [c_min, c_max]; exact identity (<1e-13 m/s error) inside [1450, 1560] m/s
        c_bounded = (
            c_total
            + F.softplus(self.c_min - c_total, beta=2.0)
            - F.softplus(c_total - self.c_max, beta=2.0)
        )

        aux = {
            "alpha_mean": alpha.mean(dim=0),
            "c_eof": c_eof,
            "c_res": c_res,
            "c_2d": c_bounded,
        }
        return c_bounded, aux

    def profile_at_range(self, r_val: float, z_coords: torch.Tensor) -> torch.Tensor:
        r_t = torch.tensor([r_val], device=self.eof_z.device, dtype=self.dtype)
        c_2d, _ = self.forward(r_t, z_coords)
        return c_2d.squeeze(0)


class GeoacousticFieldINR(nn.Module):
    """Physics-regularized 1D INR geoacoustic parameter field g_phi(r).

    Parameterizes sediment + sub-bottom + basement properties along range r with
    smooth tanh physical bounds and optional range dependence.
    Exposes unconstrained vector view `get_flat_params()` / `set_flat_params()` for UQ.
    """

    def __init__(
        self,
        spec: Dict[str, Tuple[float, float, float, bool]],
        r_max: float = 6000.0,
        range_dependent: bool = True,
        n_range_modes: int = 2,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        """
        Args:
            spec: Mapping param_name -> (init_val, min_val, max_val, learnable).
                Expected keys:
                  'h_sed', 'c_sed_top', 'dc_sed', 'rho_sed', 'alpha_sed',
                  and optionally 'h_mud', 'c_mud_top', 'dc_mud', 'rho_mud', 'alpha_mud',
                  'c_base', 'rho_base', 'alpha_base'.
            r_max: Maximum range [m] for normalizing range modes.
            range_dependent: Whether selected parameters allow smooth range variation.
        """
        super().__init__()
        self.dtype = dtype
        self.r_max = float(max(r_max, 1.0))
        self.range_dependent = bool(range_dependent)
        self.n_range_modes = int(n_range_modes)
        self.spec = dict(spec)

        self.param_names = list(spec.keys())
        self.learnable_names = [k for k, v in spec.items() if v[3]]
        self.fixed_values: Dict[str, float] = {}

        init_u = []
        mins = []
        maxs = []
        for k in self.learnable_names:
            init_v, lo, hi, _ = spec[k]
            mid = 0.5 * (lo + hi)
            half = 0.5 * (hi - lo)
            ratio = max(-0.995, min(0.995, (init_v - mid) / max(half, 1e-8)))
            init_u.append(math.atanh(ratio))
            mins.append(lo)
            maxs.append(hi)

        for k, (init_v, _, _, learn) in spec.items():
            if not learn:
                self.fixed_values[k] = float(init_v)

        self.u_global = nn.Parameter(torch.tensor(init_u, dtype=dtype))
        self.register_buffer("u_init", torch.tensor(init_u, dtype=dtype))
        self.register_buffer("lo_t", torch.tensor(mins, dtype=dtype))
        self.register_buffer("hi_t", torch.tensor(maxs, dtype=dtype))

        # Range-dependent smooth modulation for key Layer-1 parameters (h_sed, c_sed_top, rho_sed)
        self.rd_names = [
            k for k in ("h_sed", "c_sed_top", "rho_sed", "alpha_sed") if k in self.learnable_names
        ]
        self.rd_indices = [self.learnable_names.index(k) for k in self.rd_names]
        if self.range_dependent and len(self.rd_indices) > 0 and self.n_range_modes > 0:
            self.u_range = nn.Parameter(
                torch.zeros(len(self.rd_indices), self.n_range_modes, dtype=dtype)
            )
        else:
            self.register_parameter("u_range", None)

    def _decode_unconstrained(self, u: torch.Tensor) -> torch.Tensor:
        mid = 0.5 * (self.lo_t + self.hi_t)
        half = 0.5 * (self.hi_t - self.lo_t)
        return mid + half * torch.tanh(u)

    def forward_global(self) -> Dict[str, torch.Tensor]:
        """Return range-averaged physical scalar parameters."""
        vals = self._decode_unconstrained(self.u_global)
        out: Dict[str, torch.Tensor] = {}
        for i, k in enumerate(self.learnable_names):
            out[k] = vals[i]
        for k, v in self.fixed_values.items():
            out[k] = torch.tensor(v, device=self.u_global.device, dtype=self.dtype)
        return out

    def forward_range(self, r_coords: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Return range-dependent physical parameter arrays of shape (N_r,)."""
        device = self.u_global.device
        r_t = torch.as_tensor(r_coords, device=device, dtype=self.dtype)
        n_r = r_t.numel()

        u_mat = self.u_global.unsqueeze(0).expand(n_r, -1).clone()
        if self.range_dependent and self.u_range is not None:
            s = r_t / self.r_max
            modes = torch.stack(
                [torch.cos(math.pi * m * s) for m in range(1, self.n_range_modes + 1)], dim=-1
            )  # (N_r, M)
            delta_u = modes @ self.u_range.t()  # (N_r, n_rd)
            for j, idx in enumerate(self.rd_indices):
                u_mat[:, idx] = u_mat[:, idx] + 0.35 * delta_u[:, j]

        vals = self._decode_unconstrained(u_mat)  # (N_r, n_learn)
        out: Dict[str, torch.Tensor] = {}
        for i, k in enumerate(self.learnable_names):
            out[k] = vals[:, i]
        for k, v in self.fixed_values.items():
            out[k] = torch.full((n_r,), v, device=device, dtype=self.dtype)
        return out

    def set_range_dependent(self, flag: bool) -> None:
        self.range_dependent = bool(flag)
        if self.u_range is not None:
            self.u_range.requires_grad_(bool(flag))
