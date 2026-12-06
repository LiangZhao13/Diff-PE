"""Hybrid physics-informed underwater acoustic inversion losses."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F


def wasserstein_1d_loss(
    i_mod: torch.Tensor,
    i_obs: torch.Tensor,
    dim: int = -1,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Exact closed-form 1D Wasserstein-1 distance between normalized intensity distributions.

    Computes mean(|CDF(p_mod) - CDF(p_obs)|) along `dim`, mitigating cycle skipping.
    """
    p_mod = torch.clamp(i_mod, min=0.0) + eps
    p_obs = torch.clamp(i_obs, min=0.0) + eps
    q_mod = p_mod / torch.sum(p_mod, dim=dim, keepdim=True)
    q_obs = p_obs / torch.sum(p_obs, dim=dim, keepdim=True)
    cdf_mod = torch.cumsum(q_mod, dim=dim)
    cdf_obs = torch.cumsum(q_obs, dim=dim)
    return torch.mean(torch.abs(cdf_mod - cdf_obs))


def envelope_correlation_loss(
    i_mod: torch.Tensor,
    i_obs: torch.Tensor,
    dim: int = -1,
    eps: float = 1e-12,
) -> torch.Tensor:
    """1 - cosine similarity of de-meaned (or raw) intensity envelopes along `dim`."""
    a_mod = torch.sqrt(torch.clamp(i_mod, min=0.0) + eps)
    a_obs = torch.sqrt(torch.clamp(i_obs, min=0.0) + eps)
    num = torch.sum(a_mod * a_obs, dim=dim)
    den = torch.sqrt(torch.sum(a_mod ** 2, dim=dim) * torch.sum(a_obs ** 2, dim=dim) + eps)
    return torch.mean(1.0 - num / den)


def bartlett_csdm_loss(
    p_mod: torch.Tensor,
    r_obs: torch.Tensor,
    eig_max: Optional[torch.Tensor] = None,
    weights: Optional[torch.Tensor] = None,
    eps: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Normalized Bartlett matched-field processor loss on complex CSDM R_obs.

    Args:
        p_mod: Complex model replica vector, shape (..., F, S, M).
        r_obs: Complex Hermitian CSDM, shape (..., F, S, M, M).
        eig_max: Optional leading eigenvalue of r_obs, shape (..., F, S), used to normalize
            Bartlett power into [0, 1]. If None, uses trace(r_obs).
        weights: Optional non-negative snapshot/freq weights (..., F, S).

    Returns:
        loss: Scalar mean (1 - Bartlett).
        bartlett_scores: Tensor of shape (..., F, S) in [0, 1].
    """
    norm_sq = torch.sum(p_mod.real ** 2 + p_mod.imag ** 2, dim=-1) + eps  # (..., F, S)
    # R_obs @ p_mod: (..., F, S, M)
    rp = torch.einsum("...ij,...j->...i", r_obs, p_mod)
    quad = torch.sum(p_mod.conj() * rp, dim=-1).real  # (..., F, S)

    if eig_max is None:
        denom_r = torch.diagonal(r_obs, dim1=-2, dim2=-1).real.sum(dim=-1) + eps
    else:
        denom_r = eig_max + eps

    scores = torch.clamp(quad / (norm_sq * denom_r), min=0.0, max=1.0)
    err = 1.0 - scores
    if weights is not None:
        w = weights / (torch.sum(weights) + eps)
        loss = torch.sum(w * err)
    else:
        loss = torch.mean(err)
    return loss, scores


def profile_likelihood_tl_loss(
    tl_mod: torch.Tensor,
    rl_obs: torch.Tensor,
    weights: Optional[torch.Tensor] = None,
    w_huber: float = 1.0,
    w_w1: float = 4.0,
    w_grad: float = 0.5,
    huber_delta: float = 3.0,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Profile-likelihood relative TL loss eliminating unknown per-frequency ship source level SL(f).

    Observation model: RL_obs(f, r_k) = SL(f) - TL_mod(f, r_k) + eps.
    Analytically profiles out SL(f) via weighted mean per frequency/ship:
        SL_hat(f) = sum_k w_k * (RL_obs + TL_mod) / sum_k w_k.

    Args:
        tl_mod: Modeled transmission loss [dB, positive], shape (..., F, K).
        rl_obs: Observed received level [dB], shape (..., F, K).
        weights: Optional non-negative mask/weights, shape (..., F, K).

    Returns:
        loss: Combined Huber + 1D Wasserstein-1 + range-slope loss.
        sl_hat: Estimated source level SL(f), shape (..., F, 1).
        rmse_db: Weighted relative TL RMSE [dB] (detached metric).
    """
    if weights is None:
        w = torch.ones_like(tl_mod)
    else:
        w = weights

    w_sum = torch.sum(w, dim=-1, keepdim=True) + eps
    sl_hat = torch.sum(w * (rl_obs + tl_mod), dim=-1, keepdim=True) / w_sum

    # Modeled RL minus observed RL: (SL_hat - TL_mod) - RL_obs
    diff = (sl_hat - tl_mod) - rl_obs
    loss_huber = torch.sum(w * F.huber_loss(diff, torch.zeros_like(diff), reduction="none", delta=huber_delta)) / torch.sum(w)

    # 1D Wasserstein-1 along range K on normalized linear intensity
    # Shift by min TL per curve so intensities stay in numerically clean range
    tl_rel_mod = tl_mod - torch.min(tl_mod, dim=-1, keepdim=True).values
    rl_rel_obs = rl_obs - torch.max(rl_obs, dim=-1, keepdim=True).values
    i_mod = torch.pow(10.0, torch.clamp(-tl_rel_mod / 10.0, min=-6.0, max=2.0)) * (w > 0).to(tl_mod.dtype)
    i_obs = torch.pow(10.0, torch.clamp(rl_rel_obs / 10.0, min=-6.0, max=2.0)) * (w > 0).to(tl_mod.dtype)
    loss_w1 = wasserstein_1d_loss(i_mod, i_obs, dim=-1)

    # Range-gradient matching (captures bottom attenuation slope & interference periodicity)
    if tl_mod.shape[-1] > 1 and w_grad > 0.0:
        d_mod = -(tl_mod[..., 1:] - tl_mod[..., :-1])
        d_obs = rl_obs[..., 1:] - rl_obs[..., :-1]
        w_d = torch.minimum(w[..., 1:], w[..., :-1])
        loss_g = torch.sum(w_d * (d_mod - d_obs) ** 2) / (torch.sum(w_d) + eps)
    else:
        loss_g = torch.zeros_like(loss_huber)

    loss = w_huber * loss_huber + w_w1 * loss_w1 + w_grad * loss_g
    with torch.no_grad():
        rmse_db = torch.sqrt(torch.sum(w * diff ** 2) / (torch.sum(w) + eps))
    return loss, sl_hat, rmse_db
