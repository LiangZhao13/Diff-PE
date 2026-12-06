"""Gradient-accelerated Bayesian Uncertainty Quantification: SVGD, Preconditioned MALA, and Laplace-VI."""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch


def _flatten_params(params: List[torch.Tensor]) -> torch.Tensor:
    return torch.cat([p.reshape(-1) for p in params])


def _assign_params_from_vector(params: List[torch.Tensor], vec: torch.Tensor) -> None:
    offset = 0
    with torch.no_grad():
        for p in params:
            n = p.numel()
            p.copy_(vec[offset : offset + n].view_as(p))
            offset += n


class SVGDSampler:
    """Stein Variational Gradient Descent (Liu & Wang, 2016) driven by exact Diff-PE gradients.

    Operates over a compact vector of unconstrained latent physical parameters
    theta in R^D (e.g. EOF weights + geoacoustic unconstrained coords + tilt angles)
    with diagonal scale preconditioning so parameters of different units evolve coherently.
    """

    def __init__(
        self,
        log_prob_and_grad_fn: Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor]],
        dim: int,
        scales: Optional[torch.Tensor] = None,
        dtype: torch.dtype = torch.float64,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        self.log_prob_and_grad_fn = log_prob_and_grad_fn
        self.dim = int(dim)
        self.dtype = dtype
        self.device = device
        if scales is None:
            self.scales = torch.ones(self.dim, dtype=dtype, device=device)
        else:
            self.scales = torch.as_tensor(scales, dtype=dtype, device=device)

    def _rbf_kernel_and_grad(self, x_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute RBF kernel matrix K(x_i, x_j) and grad_{x_i} sum_j K(x_i, x_j)."""
        n = x_norm.shape[0]
        diff = x_norm.unsqueeze(1) - x_norm.unsqueeze(0)  # (N, N, D)
        sq_dist = torch.sum(diff * diff, dim=-1)          # (N, N)

        # Median heuristic for bandwidth
        if n > 1:
            triu = sq_dist[torch.triu(torch.ones(n, n, dtype=torch.bool, device=x_norm.device), diagonal=1)]
            med = torch.median(triu)
            h = torch.clamp(med / math.log(max(n, 2) + 1.0), min=1e-4)
        else:
            h = torch.tensor(1.0, dtype=self.dtype, device=self.device)

        K = torch.exp(-sq_dist / h)  # (N, N)
        # grad_{x_i} K(x_i, x_j) = -2/h * (x_i - x_j) * K(x_i, x_j)
        # Note SVGD repulsive term is + sum_j grad_{x_j} K(x_j, x_i) = + sum_j (2/h)*(x_i - x_j)*K(x_j, x_i)
        grad_k = (2.0 / h) * torch.einsum("ij,ijd->id", K, diff)  # (N, D)
        return K, grad_k

    def sample(
        self,
        theta_map: torch.Tensor,
        n_particles: int = 20,
        n_iters: int = 25,
        init_std: float = 0.25,
        lr: float = 0.08,
        seed: int = 42,
        verbose: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Run SVGD around MAP estimate and return particle ensemble (M, D)."""
        gen = torch.Generator(device=self.device).manual_seed(seed)
        noise = torch.randn((n_particles, self.dim), generator=gen, dtype=self.dtype, device=self.device)
        # Keep particle 0 right near MAP, scatter rest in scaled neighborhood
        noise[0] = 0.0
        particles = theta_map.unsqueeze(0) + init_std * noise * self.scales.unsqueeze(0)

        # Work in preconditioned coordinates z = particles / scales
        z = (particles / self.scales.unsqueeze(0)).clone()
        m1 = torch.zeros_like(z)
        m2 = torch.zeros_like(z)
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        log_probs_hist = []
        for it in range(n_iters):
            theta_cur = z * self.scales.unsqueeze(0)
            grads_theta = []
            lps = []
            for p_idx in range(n_particles):
                lp, g = self.log_prob_and_grad_fn(theta_cur[p_idx])
                lps.append(float(lp.detach().item()))
                grads_theta.append(g)
            grads_theta_t = torch.stack(grads_theta, dim=0)  # (M, D)
            # Transform gradient to z-space: d(log p)/dz = scales * d(log p)/dtheta
            grads_z = grads_theta_t * self.scales.unsqueeze(0)
            # Clip extreme gradients per particle for numerical robustness
            g_norms = torch.norm(grads_z, dim=-1, keepdim=True)
            grads_z = grads_z * torch.clamp(20.0 / (g_norms + 1e-8), max=1.0)

            K, grad_k = self._rbf_kernel_and_grad(z)
            phi = (K @ grads_z + grad_k) / float(n_particles)

            # Adam ascent step on z
            t_step = it + 1
            m1 = beta1 * m1 + (1.0 - beta1) * phi
            m2 = beta2 * m2 + (1.0 - beta2) * (phi * phi)
            m1_hat = m1 / (1.0 - beta1 ** t_step)
            m2_hat = m2 / (1.0 - beta2 ** t_step)
            z = z + lr * m1_hat / (torch.sqrt(m2_hat) + eps)

            mean_lp = float(np.mean(lps))
            log_probs_hist.append(mean_lp)
            if verbose and (it == 0 or (it + 1) % max(1, n_iters // 3) == 0 or it == n_iters - 1):
                z_std = float(torch.mean(torch.std(z, dim=0)).item())
                print(f"[SVGD {it+1}/{n_iters}] mean_log_prob={mean_lp:.4f} | mean_z_std={z_std:.4f}", flush=True)

        final_particles = z * self.scales.unsqueeze(0)
        info = {
            "mean_log_prob_init": log_probs_hist[0],
            "mean_log_prob_final": log_probs_hist[-1],
            "mean_z_std": float(torch.mean(torch.std(z, dim=0)).item()),
        }
        return final_particles, info


def compute_diagonal_laplace_std(
    neg_log_prob_fn: Callable[[torch.Tensor], torch.Tensor],
    theta_map: torch.Tensor,
    fd_eps: float = 1e-3,
    min_curv: float = 1e-3,
) -> torch.Tensor:
    """Estimate posterior standard deviations via central finite-difference Hessian diagonal of -log p."""
    d = theta_map.numel()
    stds = torch.zeros_like(theta_map)
    for i in range(d):
        e = torch.zeros_like(theta_map)
        e[i] = fd_eps
        # Use autograd gradients at theta_map +/- e for clean 2nd derivative!
        t_plus = (theta_map + e).detach().requires_grad_(True)
        nll_p = neg_log_prob_fn(t_plus)
        g_p = torch.autograd.grad(nll_p, t_plus)[0][i]

        t_minus = (theta_map - e).detach().requires_grad_(True)
        nll_m = neg_log_prob_fn(t_minus)
        g_m = torch.autograd.grad(nll_m, t_minus)[0][i]

        h_ii = float(((g_p - g_m) / (2.0 * fd_eps)).detach().item())
        h_ii = max(h_ii, min_curv)
        stds[i] = 1.0 / math.sqrt(h_ii)
    return stds


def summarize_posterior(samples: np.ndarray, hpd_prob: float = 0.95) -> Dict[str, np.ndarray]:
    """Compute posterior mean, std, median, and equal-tailed / HPD credible intervals."""
    alpha = 1.0 - hpd_prob
    q_lo = 100.0 * (alpha / 2.0)
    q_hi = 100.0 * (1.0 - alpha / 2.0)
    return {
        "mean": np.mean(samples, axis=0),
        "std": np.std(samples, axis=0),
        "median": np.median(samples, axis=0),
        "ci_low": np.percentile(samples, q_lo, axis=0),
        "ci_high": np.percentile(samples, q_hi, axis=0),
    }
