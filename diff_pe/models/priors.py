"""Physical priors and regularizers: Hamilton rock-physics correlation, EOF Gaussian prior, spatial smoothness."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from .inr import GeoacousticFieldINR, PhysicsRegularizedSSP


def hamilton_density_from_vp(c_p: torch.Tensor) -> torch.Tensor:
    """Hamilton (1978) continental terrace empirical density rho(c_p) [g/cm^3].

    Inverts Hamilton's polynomial V_p [km/s] = 2.3304 - 1.2570*rho + 0.4877*rho^2
    over rho in [1.29, 2.25] g/cm^3, clamped smoothly for high speeds.
    """
    vp_kms = c_p / 1000.0
    # Complete the square: 0.4877*(rho - 1.2887)^2 + 1.5204 = vp_kms
    disc = torch.clamp((vp_kms - 1.5204) / 0.4877, min=0.0)
    rho_ham = 1.2887 + torch.sqrt(disc + 1e-6)
    return torch.clamp(rho_ham, min=1.30, max=2.25)


class PhysicsPriors(nn.Module):
    """Combined physical regularization & log-prior terms for MAP and Bayesian UQ."""

    def __init__(
        self,
        w_eof: float = 0.05,
        w_eof_range: float = 0.25,
        w_res_norm: float = 0.20,
        w_res_smooth_r: float = 0.15,
        w_res_smooth_z: float = 0.15,
        w_hamilton: float = 0.50,
        hamilton_sigma_rho: float = 0.18,
        w_geo_range: float = 0.25,
        w_geo_prior: float = 0.02,
    ) -> None:
        super().__init__()
        self.w_eof = float(w_eof)
        self.w_eof_range = float(w_eof_range)
        self.w_res_norm = float(w_res_norm)
        self.w_res_smooth_r = float(w_res_smooth_r)
        self.w_res_smooth_z = float(w_res_smooth_z)
        self.w_hamilton = float(w_hamilton)
        self.hamilton_sigma_rho = float(hamilton_sigma_rho)
        self.w_geo_range = float(w_geo_range)
        self.w_geo_prior = float(w_geo_prior)

    def forward(
        self,
        ssp_model: PhysicsRegularizedSSP,
        geo_model: GeoacousticFieldINR,
        ssp_aux: Dict[str, torch.Tensor],
        geo_range_dict: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        # 1. EOF Gaussian prior (eof_z ~ N(0, I))
        loss_eof = self.w_eof * 0.5 * torch.sum(ssp_model.eof_z ** 2)

        # 2. Range-dependent EOF smoothness penalty
        if ssp_model.eof_range_coeffs is not None and ssp_model.range_dependent:
            # Penalize higher-order harmonics more strongly
            m_idx = torch.arange(
                1, ssp_model.n_range_modes + 1, device=ssp_model.eof_z.device, dtype=ssp_model.dtype
            ).unsqueeze(0)
            loss_eof_r = self.w_eof_range * 0.5 * torch.sum((m_idx * ssp_model.eof_range_coeffs) ** 2)
        else:
            loss_eof_r = torch.zeros_like(loss_eof)

        # 3. Non-EOF neural residual sparsity & 2D smoothness
        c_res = ssp_aux["c_res"]
        loss_res_norm = self.w_res_norm * torch.mean(c_res ** 2)
        if c_res.shape[0] > 1:
            dr_res = c_res[1:, :] - c_res[:-1, :]
            loss_res_r = self.w_res_smooth_r * torch.mean(dr_res ** 2)
        else:
            loss_res_r = torch.zeros_like(loss_eof)
        if c_res.shape[1] > 1:
            dz_res = c_res[:, 1:] - c_res[:, :-1]
            loss_res_z = self.w_res_smooth_z * torch.mean(dz_res ** 2)
        else:
            loss_res_z = torch.zeros_like(loss_eof)

        # 4. Hamilton rock-physics empirical constraint on top sediment (rho_sed vs c_sed_top)
        g_glob = geo_model.forward_global()
        if "rho_sed" in g_glob and "c_sed_top" in g_glob:
            rho_ham = hamilton_density_from_vp(g_glob["c_sed_top"])
            loss_ham = self.w_hamilton * 0.5 * (
                (g_glob["rho_sed"] - rho_ham) / self.hamilton_sigma_rho
            ) ** 2
        else:
            loss_ham = torch.zeros_like(loss_eof)

        # 5. Weak Gaussian prior on unconstrained geoacoustic coords centered on init
        u_ref = getattr(geo_model, "u_init", torch.zeros_like(geo_model.u_global))
        loss_geo_prior = self.w_geo_prior * 0.5 * torch.sum((geo_model.u_global - u_ref) ** 2)

        # 6. Range variation penalty for geoacoustic parameters
        if geo_model.u_range is not None and geo_model.range_dependent:
            loss_geo_r = self.w_geo_range * 0.5 * torch.sum(geo_model.u_range ** 2)
        else:
            loss_geo_r = torch.zeros_like(loss_eof)

        total = (
            loss_eof
            + loss_eof_r
            + loss_res_norm
            + loss_res_r
            + loss_res_z
            + loss_ham
            + loss_geo_prior
            + loss_geo_r
        )
        breakdown = {
            "prior_eof": loss_eof.detach(),
            "prior_eof_range": loss_eof_r.detach(),
            "prior_res": (loss_res_norm + loss_res_r + loss_res_z).detach(),
            "prior_hamilton": loss_ham.detach(),
            "prior_geo": (loss_geo_prior + loss_geo_r).detach(),
        }
        return total, breakdown
