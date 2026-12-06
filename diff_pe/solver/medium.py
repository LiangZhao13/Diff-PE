"""Differentiable range-dependent ocean-seabed waveguide medium parameterization."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch

# Exact conversion constants:
# alpha [Np/m] = alpha [dB/(km*Hz)] * f [Hz] / (1000 * 20 / ln(10))
# 1000 * 20 / ln(10) = 8685.889638065037
DB_PER_KM_HZ_TO_NP_PER_M = math.log(10.0) / 20000.0  # ~ 1.1512925465e-4
DB_PER_LAMBDA_TO_NP = math.log(10.0) / 20.0  # ~ 0.11512925465


def db_per_lambda_to_db_per_km_hz(alpha_db_lambda: float, c_ref: float) -> float:
    """Convert attenuation from dB/wavelength to dB/(km*Hz) at speed c_ref."""
    return alpha_db_lambda * 1000.0 / c_ref


def db_per_km_hz_to_db_per_lambda(alpha_db_km_hz: float, c_ref: float) -> float:
    """Convert attenuation from dB/(km*Hz) to dB/wavelength at speed c_ref."""
    return alpha_db_km_hz * c_ref / 1000.0


@dataclass
class WaveguideGrid:
    """Uniform computational grid for the parabolic equation."""

    dz: float
    dr: float
    z_max: float
    r_max: float
    sponge_fraction: float = 0.22
    sponge_alpha_max: float = 0.12  # max Np/m added in sponge layer (scaled gently)

    @property
    def n_z(self) -> int:
        return int(round(self.z_max / self.dz))

    @property
    def n_r(self) -> int:
        return int(round(self.r_max / self.dr))

    def z_coords(self, device: torch.device, dtype: torch.dtype = torch.float64) -> torch.Tensor:
        # z[0] = dz so z = 0 is Dirichlet pressure-release surface
        return torch.arange(1, self.n_z + 1, device=device, dtype=dtype) * self.dz

    def r_coords(self, device: torch.device, dtype: torch.dtype = torch.float64) -> torch.Tensor:
        # r[0] = 0, r[n] = n * dr for n = 0 .. n_r
        return torch.arange(0, self.n_r + 1, device=device, dtype=dtype) * self.dr


def build_soft_layered_medium(
    z: torch.Tensor,
    c_water: torch.Tensor,
    bathymetry_h: torch.Tensor,
    h_sed: torch.Tensor,
    c_sed_top: torch.Tensor,
    c_sed_bot: torch.Tensor,
    rho_sed: torch.Tensor,
    alpha_sed: torch.Tensor,
    h_mud: Optional[torch.Tensor] = None,
    c_mud_top: Optional[torch.Tensor] = None,
    c_mud_bot: Optional[torch.Tensor] = None,
    rho_mud: Optional[torch.Tensor] = None,
    alpha_mud: Optional[torch.Tensor] = None,
    c_base: Optional[torch.Tensor] = None,
    rho_base: Optional[torch.Tensor] = None,
    alpha_base: Optional[torch.Tensor] = None,
    interface_width: Optional[float] = None,
    rho_water: float = 1.0,
    alpha_water: float = 0.0,
    sponge_fraction: float = 0.22,
    sponge_strength: float = 0.08,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build differentiable 2D range-dependent (c, rho, alpha_base_np) profiles.

    Supports either:
      - 1 seabed halfspace (when h_mud is None and c_base is None -> sed acts as halfspace)
      - 2-layer seabed (sediment + basement halfspace, when h_mud is None and c_base is given)
      - 3-layer seabed (sediment + mudstone + basement halfspace, SWellEx-96 structure)

    All spatial inputs may be scalar, (N_r,), or (N_r, N_z) tensors so gradients flow
    smoothly into bathymetry H(r), sediment thickness h_sed(r), geoacoustic speeds,
    densities, attenuations, and 2D water SSP c_water(r, z).

    Args:
        z: Depth grid (N_z,) in meters.
        c_water: Water SSP, shape (N_z,) or (N_r, N_z) in m/s.
        bathymetry_h: Water depth H(r) in meters, scalar or (N_r,).
        h_sed: Top sediment thickness in meters, scalar or (N_r,).
        c_sed_top, c_sed_bot: Top/bottom sediment speeds in m/s.
        rho_sed: Sediment density in g/cm^3.
        alpha_sed: Sediment compressional attenuation in dB/(km*Hz).
        h_mud, c_mud_top, c_mud_bot, rho_mud, alpha_mud: Optional middle layer (e.g. mudstone).
        c_base, rho_base, alpha_base: Optional basement halfspace parameters.
        interface_width: Smooth sigmoid transition half-width delta_z in meters.
            Defaults to 0.75 * dz.
        sponge_fraction: Fraction at bottom of z-domain for absorbing sponge layer.
        sponge_strength: Peak sponge attenuation in Np/m (frequency-independent damping).

    Returns:
        c_field: (N_r, N_z) sound speed [m/s]
        rho_field: (N_r, N_z) bulk density [g/cm^3]
        alpha_kmhz: (N_r, N_z) intrinsic attenuation [dB/(km*Hz)]
        sponge_np: (N_z,) frequency-independent absorbing layer attenuation [Np/m]
    """
    device = z.device
    dtype = z.dtype
    dz = float((z[1] - z[0]).item()) if z.numel() > 1 else 1.0
    delta_z = interface_width if interface_width is not None else 0.75 * dz

    if c_water.ndim == 1:
        c_w = c_water.unsqueeze(0)
    else:
        c_w = c_water

    def _to_col(val, default=None):
        if val is None:
            val = default
        t = torch.as_tensor(val, device=device, dtype=dtype)
        if t.ndim == 0:
            return t.view(1, 1)
        elif t.ndim == 1:
            return t.view(-1, 1)
        return t

    H = _to_col(bathymetry_h)
    h1 = _to_col(h_sed)
    c1t = _to_col(c_sed_top)
    c1b = _to_col(c_sed_bot)
    r1 = _to_col(rho_sed)
    a1 = _to_col(alpha_sed)

    z_row = z.view(1, -1)
    n_r = max(c_w.shape[0], H.shape[0], h1.shape[0], c1t.shape[0])

    # Soft indicator for entering sediment: z > H(r)
    w_water_to_sed = torch.sigmoid((z_row - H) / delta_z)

    # Linear sound speed profile within layer 1 (clamped softly within [0, 1])
    frac1 = torch.clamp((z_row - H) / torch.clamp(h1, min=1e-3), min=0.0, max=1.0)
    c1_prof = c1t + (c1b - c1t) * frac1

    if c_base is None and h_mud is None:
        # Single homogeneous/gradient seabed halfspace
        # Blend slowness (1/c) smoothly across seafloor interface
        inv_c = (1.0 - w_water_to_sed) / c_w + w_water_to_sed / c1_prof
        c_field = 1.0 / inv_c
        rho_field = (1.0 - w_water_to_sed) * rho_water + w_water_to_sed * r1
        alpha_kmhz = (1.0 - w_water_to_sed) * alpha_water + w_water_to_sed * a1
    elif h_mud is None:
        # 2-layer seabed: sediment + basement halfspace
        cb = _to_col(c_base)
        rb = _to_col(rho_base)
        ab = _to_col(alpha_base)
        z_bot1 = H + h1
        w_sed_to_base = torch.sigmoid((z_row - z_bot1) / delta_z)

        w_water = 1.0 - w_water_to_sed
        w_sed = w_water_to_sed * (1.0 - w_sed_to_base)
        w_base = w_water_to_sed * w_sed_to_base

        inv_c = w_water / c_w + w_sed / c1_prof + w_base / cb
        c_field = 1.0 / inv_c
        rho_field = w_water * rho_water + w_sed * r1 + w_base * rb
        alpha_kmhz = w_water * alpha_water + w_sed * a1 + w_base * ab
    else:
        # 3-layer seabed: sediment + mudstone + basement halfspace
        h2 = _to_col(h_mud)
        c2t = _to_col(c_mud_top)
        c2b = _to_col(c_mud_bot)
        r2 = _to_col(rho_mud)
        a2 = _to_col(alpha_mud)
        cb = _to_col(c_base)
        rb = _to_col(rho_base)
        ab = _to_col(alpha_base)

        z_bot1 = H + h1
        z_bot2 = z_bot1 + h2
        w_12 = torch.sigmoid((z_row - z_bot1) / delta_z)
        w_23 = torch.sigmoid((z_row - z_bot2) / delta_z)

        frac2 = torch.clamp((z_row - z_bot1) / torch.clamp(h2, min=1e-3), min=0.0, max=1.0)
        c2_prof = c2t + (c2b - c2t) * frac2

        w_water = 1.0 - w_water_to_sed
        w_sed = w_water_to_sed * (1.0 - w_12)
        w_mud = w_water_to_sed * w_12 * (1.0 - w_23)
        w_base = w_water_to_sed * w_12 * w_23

        inv_c = w_water / c_w + w_sed / c1_prof + w_mud / c2_prof + w_base / cb
        c_field = 1.0 / inv_c
        rho_field = w_water * rho_water + w_sed * r1 + w_mud * r2 + w_base * rb
        alpha_kmhz = w_water * alpha_water + w_sed * a1 + w_mud * a2 + w_base * ab

    if c_field.shape[0] != n_r:
        c_field = c_field.expand(n_r, -1)
    if rho_field.shape[0] != n_r:
        rho_field = rho_field.expand(n_r, -1)
    if alpha_kmhz.shape[0] != n_r:
        alpha_kmhz = alpha_kmhz.expand(n_r, -1)

    # Bottom absorbing sponge layer (frequency-independent smooth cubic ramp)
    if sponge_fraction > 0.0 and sponge_strength > 0.0:
        z_max = float(z[-1].item())
        z_abs = z_max * (1.0 - sponge_fraction)
        ramp = torch.clamp((z - z_abs) / max(z_max - z_abs, 1e-6), min=0.0, max=1.0)
        sponge_np = sponge_strength * (ramp ** 3)
    else:
        sponge_np = torch.zeros_like(z)

    return c_field, rho_field, alpha_kmhz, sponge_np
