"""Structured array/source mismatch and sparse low-rank residual decoupling."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn


class StructuredArrayMismatch(nn.Module):
    """Differentiable physical nuisance parameters for real sea-trial geometries.

    Supports:
      1. SWellEx-96 VLA and TLA unknown tilt angles (projected along each snapshot's
         source-to-array bearing!) plus small source depth / range nuisance offsets.
      2. OOI per-ship effective propeller source depth z_s,i and AIS range bias delta_r_i.
    """

    def __init__(
        self,
        vla_tilt_init_deg: float = 0.0,
        vla_tilt_azimuth_deg: float = 270.0,  # West ~ 270 deg clockwise from North
        tla_tilt_init_deg: float = 45.0,
        tla_tilt_bounds_deg: Tuple[float, float] = (30.0, 60.0),
        vla_tilt_bounds_deg: Tuple[float, float] = (-8.0, 8.0),
        learn_vla_tilt: bool = True,
        learn_tla_tilt: bool = True,
        n_ships: int = 0,
        z_s_init: float = 6.0,
        z_s_bounds: Tuple[float, float] = (2.5, 11.0),
        dr_ship_max: float = 120.0,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        super().__init__()
        self.dtype = dtype
        self.vla_bounds = vla_tilt_bounds_deg
        self.tla_bounds = tla_tilt_bounds_deg
        self.z_s_bounds = z_s_bounds
        self.dr_ship_max = float(dr_ship_max)
        self.learn_tla_tilt = bool(learn_tla_tilt)

        # VLA tilt vector (tilt_E, tilt_N) in degrees -> allows recovering both magnitude and direction
        rad_az = math.radians(vla_tilt_azimuth_deg)
        vla_e_init = vla_tilt_init_deg * math.sin(rad_az)
        vla_n_init = vla_tilt_init_deg * math.cos(rad_az)
        self.vla_tilt_en = nn.Parameter(
            torch.tensor([vla_e_init, vla_n_init], dtype=dtype),
            requires_grad=learn_vla_tilt,
        )

        # TLA effective vertical tilt angle theta_TLA (from vertical, nominal ~45-47 deg)
        # Parameterized smoothly within tla_tilt_bounds_deg
        t_mid = 0.5 * (tla_tilt_bounds_deg[0] + tla_tilt_bounds_deg[1])
        t_half = 0.5 * (tla_tilt_bounds_deg[1] - tla_tilt_bounds_deg[0])
        ratio = max(-0.99, min(0.99, (tla_tilt_init_deg - t_mid) / max(t_half, 1e-6)))
        self.tla_tilt_u = nn.Parameter(
            torch.tensor(math.atanh(ratio), dtype=dtype),
            requires_grad=learn_tla_tilt,
        )
        self.register_buffer("tla_tilt_u_init", torch.tensor(math.atanh(ratio), dtype=dtype))
        # Optional small TLA heading/azimuth offset (deg)
        self.tla_az_offset_deg = nn.Parameter(
            torch.tensor(0.0, dtype=dtype),
            requires_grad=learn_tla_tilt,
        )

        # Source depth nuisance (for controlled tow like SWellEx-96)
        self.delta_z_src = nn.Parameter(torch.tensor(0.0, dtype=dtype), requires_grad=False)
        self.delta_r_src = nn.Parameter(torch.tensor(0.0, dtype=dtype), requires_grad=False)

        # OOI per-ship nuisance parameters
        self.n_ships = int(n_ships)
        if self.n_ships > 0:
            z_mid = 0.5 * (z_s_bounds[0] + z_s_bounds[1])
            z_half = 0.5 * (z_s_bounds[1] - z_s_bounds[0])
            z_ratio = max(-0.99, min(0.99, (z_s_init - z_mid) / max(z_half, 1e-6)))
            self.ship_zs_u = nn.Parameter(torch.full((self.n_ships,), math.atanh(z_ratio), dtype=dtype))
            self.ship_dr_u = nn.Parameter(torch.zeros(self.n_ships, dtype=dtype))
        else:
            self.register_parameter("ship_zs_u", None)
            self.register_parameter("ship_dr_u", None)

    def vla_tilt_deg(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (vla_tilt_mag_deg, vla_tilt_vec_en_deg)."""
        # Soft clamp tilt magnitude inside max bound
        max_t = max(abs(self.vla_bounds[0]), abs(self.vla_bounds[1]))
        mag = torch.sqrt(torch.sum(self.vla_tilt_en ** 2) + 1e-8)
        scale = torch.clamp(mag, max=max_t) / mag
        vec = self.vla_tilt_en * scale
        return torch.sqrt(torch.sum(vec ** 2) + 1e-8), vec

    def tla_tilt_deg(self) -> torch.Tensor:
        t_mid = 0.5 * (self.tla_bounds[0] + self.tla_bounds[1])
        t_half = 0.5 * (self.tla_bounds[1] - self.tla_bounds[0])
        return t_mid + t_half * torch.tanh(self.tla_tilt_u)

    def vla_coords(
        self,
        r_center: torch.Tensor,
        z_nominal: torch.Tensor,
        z_ref: float,
        u_src_to_arr_en: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute differentiable VLA element (r_sm, z_sm) for snapshots S and elements M.

        Args:
            r_center: (S,) horizontal range from source to VLA top/reference [m].
            z_nominal: (M,) nominal element depths [m].
            z_ref: Pivot depth (e.g., shallowest element depth or seafloor anchor).
            u_src_to_arr_en: (S, 2) unit vector (East, North) from source to array.

        Returns:
            r_sm: (S, M), z_sm: (S, M)
        """
        _, tilt_vec_en = self.vla_tilt_deg()
        tilt_rad_en = tilt_vec_en * (math.pi / 180.0)
        # Horizontal offset vector of element m relative to pivot: d_en = (z_m - z_ref) * tan(tilt)
        # Projected onto radial vector u_src_to_arr_en gives range shift!
        dz_rel = z_nominal - z_ref  # (M,)
        # Apparent radial tilt in radians: (S,)
        apparent_tilt_rad = torch.sum(u_src_to_arr_en * tilt_rad_en.unsqueeze(0), dim=-1)  # (S,)
        r_sm = r_center.unsqueeze(-1) + torch.sin(apparent_tilt_rad).unsqueeze(-1) * dz_rel.unsqueeze(0)
        z_sm = z_ref + torch.cos(apparent_tilt_rad).unsqueeze(-1) * dz_rel.unsqueeze(0)
        return r_sm, z_sm

    def tla_coords(
        self,
        r_anchor: torch.Tensor,
        s_along_array: torch.Tensor,
        z_anchor: float,
        line_bearing_deg: float,
        u_src_to_arr_en: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute differentiable TLA element (r_sm, z_sm) parameterized by TLA tilt & azimuth.

        Args:
            r_anchor: (S,) range from source to TLA reference element (e.g. deepest element #1).
            s_along_array: (M,) arc distance along cable from reference element (0 .. 120 m).
            z_anchor: Depth of anchor/reference element [m].
            line_bearing_deg: Nominal azimuth clockwise from North of TLA cable (Element #1 -> last).
            u_src_to_arr_en: (S, 2) unit vector (East, North) from source to TLA reference.
        """
        theta_rad = self.tla_tilt_deg() * (math.pi / 180.0)
        az_deg = line_bearing_deg + 8.0 * torch.tanh(self.tla_az_offset_deg / 8.0)
        az_rad = az_deg * (math.pi / 180.0)
        u_cable_en = torch.stack([torch.sin(az_rad), torch.cos(az_rad)])  # (2,)

        # Horizontal projection of cable unit vector onto source-to-array radial direction:
        cos_rel = torch.sum(u_src_to_arr_en * u_cable_en.unsqueeze(0), dim=-1)  # (S,)
        horiz_disp = torch.sin(theta_rad) * s_along_array.unsqueeze(0) * cos_rel.unsqueeze(-1)
        # Note: Element #1 is deepest -> ascending s goes upward (smaller depth)
        r_sm = r_anchor.unsqueeze(-1) + horiz_disp
        z_sm = z_anchor - torch.cos(theta_rad) * s_along_array.unsqueeze(0)
        z_sm = z_sm.expand_as(r_sm)
        return r_sm, z_sm

    def ship_nuisances(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return OOI per-ship (z_s_ships, dr_ships)."""
        z_mid = 0.5 * (self.z_s_bounds[0] + self.z_s_bounds[1])
        z_half = 0.5 * (self.z_s_bounds[1] - self.z_s_bounds[0])
        z_s = z_mid + z_half * torch.tanh(self.ship_zs_u)
        dr = self.dr_ship_max * torch.tanh(self.ship_dr_u)
        return z_s, dr

    def prior_loss(self) -> torch.Tensor:
        loss = 0.05 * torch.sum((self.vla_tilt_en / 4.0) ** 2)
        if self.learn_tla_tilt:
            loss = loss + 0.02 * ((self.tla_tilt_u - self.tla_tilt_u_init) ** 2) + 0.05 * (self.tla_az_offset_deg / 5.0) ** 2
        if self.ship_zs_u is not None:
            loss = loss + 0.02 * torch.sum(self.ship_zs_u ** 2) + 0.05 * torch.sum(self.ship_dr_u ** 2)
        return loss


class SparseLowRankResidual(nn.Module):
    """Sparse low-rank complex residual correction Delta P = U V^H to absorb unmodeled
    system mismatch (e.g. sensor calibration drift, array bow, aspect-dependent ship radiation)
    without contaminating environmental geoacoustic/SSP parameters.
    """

    def __init__(
        self,
        n_rows: int,
        n_cols: int,
        rank: int = 2,
        complex_output: bool = True,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        super().__init__()
        self.n_rows = int(n_rows)
        self.n_cols = int(n_cols)
        self.rank = int(rank)
        self.complex_output = bool(complex_output)
        self.dtype = dtype
        self.enabled = False

        if complex_output:
            self.u_re = nn.Parameter(torch.zeros(n_rows, rank, dtype=dtype))
            self.u_im = nn.Parameter(torch.zeros(n_rows, rank, dtype=dtype))
            self.v_re = nn.Parameter(torch.zeros(n_cols, rank, dtype=dtype))
            self.v_im = nn.Parameter(torch.zeros(n_cols, rank, dtype=dtype))
        else:
            self.u_re = nn.Parameter(torch.zeros(n_rows, rank, dtype=dtype))
            self.v_re = nn.Parameter(torch.zeros(n_cols, rank, dtype=dtype))
            self.register_parameter("u_im", None)
            self.register_parameter("v_im", None)

    def set_enabled(self, flag: bool, init_scale: float = 1e-4) -> None:
        self.enabled = bool(flag)
        for p in self.parameters():
            p.requires_grad_(self.enabled)
        if self.enabled and torch.all(self.u_re == 0):
            with torch.no_grad():
                self.u_re.normal_(0.0, init_scale)
                self.v_re.normal_(0.0, init_scale)
                if self.u_im is not None:
                    self.u_im.normal_(0.0, init_scale)
                    self.v_im.normal_(0.0, init_scale)

    def forward(self) -> torch.Tensor:
        if not self.enabled:
            if self.complex_output:
                cdtype = torch.complex128 if self.dtype == torch.float64 else torch.complex64
                return torch.zeros(
                    (self.n_rows, self.n_cols), device=self.u_re.device, dtype=cdtype
                )
            return torch.zeros((self.n_rows, self.n_cols), device=self.u_re.device, dtype=self.dtype)

        if self.complex_output:
            u = torch.complex(self.u_re, self.u_im)
            v = torch.complex(self.v_re, self.v_im)
            return u @ v.conj().t()
        return self.u_re @ self.v_re.t()

    def reg_loss(self, w_nuc: float = 0.05, w_l1: float = 0.02) -> torch.Tensor:
        if not self.enabled:
            return torch.tensor(0.0, device=self.u_re.device, dtype=self.dtype)
        # Variational nuclear norm bound: 0.5 * (||U||_F^2 + ||V||_F^2)
        u_sq = torch.sum(self.u_re ** 2) + (torch.sum(self.u_im ** 2) if self.u_im is not None else 0.0)
        v_sq = torch.sum(self.v_re ** 2) + (torch.sum(self.v_im ** 2) if self.v_im is not None else 0.0)
        mat = self.forward()
        l1 = torch.mean(torch.abs(mat))
        return w_nuc * 0.5 * (u_sq + v_sq) + w_l1 * l1
