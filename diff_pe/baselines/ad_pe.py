"""Unregularized deterministic AD-PE (Lytaev 2024 paradigm) baseline without priors, mismatch decoupling, or UQ."""

from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from diff_pe.models.inr import GeoacousticFieldINR, _interp1d_linear


class UnconstrainedSSPGrid(nn.Module):
    """Direct learnable 2D sound speed grid perturbation c_bg(z) + bilinear(delta_c(r_c, z_c)).

    Represents deterministic grid-based AD-PE inversion without ocean EOF basis,
    SIREN smoothness prior, or Hamilton regularization.
    """

    def __init__(
        self,
        z_eof: torch.Tensor,
        c_bg: torch.Tensor,
        r_max: float,
        z_max_water: float,
        n_rc: int = 5,
        n_zc: int = 12,
        max_delta_ms: float = 25.0,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.dtype = dtype
        self.r_max = float(max(r_max, 1.0))
        self.z_max_water = float(max(z_max_water, 1.0))
        self.max_delta_ms = float(max_delta_ms)

        self.register_buffer("z_eof", torch.as_tensor(z_eof, dtype=dtype))
        self.register_buffer("c_bg", torch.as_tensor(c_bg, dtype=dtype))
        self.delta_c = nn.Parameter(torch.zeros((n_rc, n_zc), dtype=dtype))

    def forward(self, r_coords: torch.Tensor, z_coords: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        device = self.delta_c.device
        r_t = torch.as_tensor(r_coords, device=device, dtype=self.dtype)
        z_t = torch.as_tensor(z_coords, device=device, dtype=self.dtype)

        c_bg_z = _interp1d_linear(self.z_eof, self.c_bg, z_t)  # (N_z,)
        # Bilinearly interpolate coarse grid delta_c (1, 1, N_rc, N_zc) onto normalized (r, z)
        # Note grid_sample expects grid (1, H_out, W_out, 2) with x -> W (z) and y -> H (r) in [-1, 1]
        rn = (r_t / self.r_max) * 2.0 - 1.0
        zn = torch.clamp(z_t / self.z_max_water, 0.0, 1.0) * 2.0 - 1.0
        rr, zz = torch.meshgrid(rn, zn, indexing="ij")
        grid = torch.stack([zz, rr], dim=-1).unsqueeze(0)  # (1, N_r, N_z, 2)

        dc_map = F.grid_sample(
            self.delta_c.unsqueeze(0).unsqueeze(0),
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        ).squeeze(0).squeeze(0)  # (N_r, N_z)

        water_mask = torch.sigmoid((self.z_max_water - z_t) / 4.0).unsqueeze(0)
        dc_bounded = self.max_delta_ms * torch.tanh(dc_map / self.max_delta_ms) * water_mask
        c_2d = c_bg_z.unsqueeze(0) + dc_bounded
        return c_2d, {"c_res": dc_bounded, "c_2d": c_2d}

    def profile_at_range(self, r_val: float, z_coords: torch.Tensor) -> torch.Tensor:
        r_t = torch.tensor([r_val], device=self.delta_c.device, dtype=self.dtype)
        c_2d, _ = self.forward(r_t, z_coords)
        return c_2d.squeeze(0)


def run_ad_pe_baseline(
    ssp_grid: UnconstrainedSSPGrid,
    geo_model: GeoacousticFieldINR,
    eval_bartlett_loss_fn: Callable[[], Tuple[torch.Tensor, float]],
    n_iters: int = 40,
    lr: float = 0.03,
    grad_clip: float = 5.0,
    verbose: bool = True,
) -> Dict[str, object]:
    """Single-stage broadband deterministic AD-PE optimization without priors or mismatch decoupling."""
    t0 = time.time()
    geo_model.set_range_dependent(True)
    params = [p for p in list(ssp_grid.parameters()) + list(geo_model.parameters()) if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(n_iters, 1), eta_min=lr * 0.1)

    history: List[Dict[str, float]] = []
    n_evals = 0
    for it in range(n_iters):
        opt.zero_grad(set_to_none=True)
        l_bart, b_score = eval_bartlett_loss_fn()
        # Only tiny Tikhonov stability damping on delta_c (no EOF prior, no Hamilton constraint)
        loss = l_bart + 1e-4 * torch.mean(ssp_grid.delta_c ** 2)
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(params, grad_clip)
        opt.step()
        sched.step()
        n_evals += 1

        history.append({"iter": float(it + 1), "loss": float(loss.detach().item()), "bartlett": float(b_score)})
        if verbose and (it == 0 or (it + 1) % max(1, n_iters // 4) == 0 or it == n_iters - 1):
            print(f"[AD-PE {it+1}/{n_iters}] loss={loss.item():.4f} | bartlett={b_score:.4f}", flush=True)

    return {
        "elapsed_s": float(time.time() - t0),
        "n_forward_evals": int(n_evals),
        "history": history,
        "pde_residual_rms": 0.0,
    }
