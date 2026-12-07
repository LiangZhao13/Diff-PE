"""Gaussian-Process Bayesian Optimization (GP-BO + LogEI) & Trust-Region BO (TuRBO) baselines.

Implements:
  - Global ARD Matérn-5/2 GP Bayesian Optimization with numerically stable Log Expected Improvement
    (Jenkins et al., JASA 2024, doi:10.1121/10.0028177; Ament et al., NeurIPS 2023).
  - Local Trust-Region Bayesian Optimization (TuRBO-1) with ARD-scaled hyperrectangles and
    batch Thompson Sampling (Eriksson et al., NeurIPS 2019; Jenkins et al., ICASSP 2026,
    doi:10.1109/ICASSP55912.2026.11463921).

Operates strictly in normalized [0, 1]^D space and calls user-supplied black-box `eval_batch_fn(X_phys)`
for exact shared-budget, shared-PE-solver, and shared-objective comparisons against SAGA/GA and Diff-PE.
"""

from __future__ import annotations

import math
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.spatial.distance import cdist as sp_cdist
from scipy.stats import qmc

DTYPE = torch.float64


def _sigmoid_inv(val: float, lo: float, hi: float) -> float:
    p = max(1e-5, min(1.0 - 1e-5, (val - lo) / max(hi - lo, 1e-12)))
    return math.log(p / (1.0 - p))


class _ExactARDMatern52GP:
    """Exact GP with ARD Matérn-5/2 kernel, smooth hyperpriors, and L-BFGS MLL fitting."""

    def __init__(self, dim: int) -> None:
        self.dim = int(dim)
        self.raw_ls = torch.full((self.dim,), _sigmoid_inv(0.35, 0.005, 4.0), dtype=DTYPE)
        self.raw_os = torch.tensor(_sigmoid_inv(1.0, 0.05, 10.0), dtype=DTYPE)
        self.raw_noise = torch.tensor(_sigmoid_inv(5e-3, 1e-4, 0.25), dtype=DTYPE)
        self.mean_c = torch.tensor(0.0, dtype=DTYPE)

        self.x_train: Optional[torch.Tensor] = None
        self.y_train: Optional[torch.Tensor] = None
        self.y_mean: float = 0.0
        self.y_std: float = 1.0
        self._chol: Optional[torch.Tensor] = None
        self._alpha: Optional[torch.Tensor] = None

    @staticmethod
    def _unpack(
        raw_ls: torch.Tensor,
        raw_os: torch.Tensor,
        raw_noise: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ls = 0.005 + (4.0 - 0.005) * torch.sigmoid(raw_ls)
        os = 0.05 + (10.0 - 0.05) * torch.sigmoid(raw_os)
        noise = 1e-4 + (0.25 - 1e-4) * torch.sigmoid(raw_noise)
        return ls, os, noise

    @property
    def lengthscales(self) -> torch.Tensor:
        with torch.no_grad():
            ls, _, _ = self._unpack(self.raw_ls, self.raw_os, self.raw_noise)
            return ls.clone()

    @staticmethod
    def _matern52_ard(
        x1: torch.Tensor,
        x2: torch.Tensor,
        ls: torch.Tensor,
        os: torch.Tensor,
    ) -> torch.Tensor:
        x1_s = x1 / ls.unsqueeze(0)
        x2_s = x2 / ls.unsqueeze(0)
        sq1 = torch.sum(x1_s * x1_s, dim=-1, keepdim=True)
        sq2 = torch.sum(x2_s * x2_s, dim=-1, keepdim=True)
        d2 = torch.clamp(sq1 + sq2.T - 2.0 * torch.matmul(x1_s, x2_s.T), min=0.0)
        s = math.sqrt(5.0) * torch.sqrt(d2 + 1e-12)
        return os * (1.0 + s + (s ** 2) / 3.0) * torch.exp(-s)

    @staticmethod
    def _cholesky_with_jitter(mat: torch.Tensor) -> Tuple[torch.Tensor, float]:
        n = mat.shape[0]
        eye = torch.eye(n, dtype=mat.dtype, device=mat.device)
        for jit in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
            try:
                L = torch.linalg.cholesky(mat + jit * eye)
                if torch.all(torch.isfinite(L)):
                    return L, jit
            except RuntimeError:
                continue
        # Last resort eigenvalue clamp
        eigvals, eigvecs = torch.linalg.eigh(0.5 * (mat + mat.T))
        mat_pd = (eigvecs * torch.clamp(eigvals, min=1e-3).unsqueeze(0)) @ eigvecs.T
        return torch.linalg.cholesky(mat_pd), 1e-3

    def _neg_mll_and_cache(
        self,
        raw_ls: torch.Tensor,
        raw_os: torch.Tensor,
        raw_noise: torch.Tensor,
        mean_c: torch.Tensor,
        x_tr: torch.Tensor,
        y_tr: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ls, os, noise = self._unpack(raw_ls, raw_os, raw_noise)
        n = x_tr.shape[0]
        K = self._matern52_ard(x_tr, x_tr, ls, os)
        eye = torch.eye(n, dtype=DTYPE)
        K_reg = K + noise * eye
        L, jit = self._cholesky_with_jitter(K_reg)
        # Reconstruct PD diagonal shift consistently when backpropagating hyperparameters
        if jit > 1e-6:
            K_jit = K + (noise + jit) * eye
            L = torch.linalg.cholesky(K_jit)
        diff = (y_tr - mean_c).unsqueeze(-1)
        alpha = torch.cholesky_solve(diff, L).squeeze(-1)
        nll = (
            0.5 * torch.sum((y_tr - mean_c) * alpha)
            + torch.sum(torch.log(torch.clamp(torch.diagonal(L), min=1e-12)))
            + 0.5 * n * math.log(2.0 * math.pi)
        )
        # Weakly informative LogNormal hyperpriors for robustness at modest N
        prior_ls = 0.5 * torch.sum(((torch.log(ls) - math.log(0.30)) / 1.25) ** 2)
        prior_os = 0.5 * ((torch.log(os) - 0.0) / 1.1) ** 2
        prior_ns = 0.5 * ((torch.log(noise) - math.log(5e-3)) / 1.6) ** 2
        prior_mc = 0.5 * (mean_c / 2.0) ** 2
        return nll + prior_ls + prior_os + prior_ns + prior_mc, L, alpha

    def fit(self, u_train: np.ndarray, y_raw: np.ndarray, n_restarts: int = 1, seed: int = 0) -> None:
        x_tr = torch.tensor(u_train, dtype=DTYPE)
        y_np = np.asarray(y_raw, dtype=np.float64)
        self.y_mean = float(np.mean(y_np))
        y_std = float(np.std(y_np))
        self.y_std = y_std if y_std > 1e-8 else 1.0
        y_norm = (y_np - self.y_mean) / self.y_std
        y_tr = torch.tensor(y_norm, dtype=DTYPE)
        self.x_train = x_tr
        self.y_train = y_tr

        rng = np.random.default_rng(seed)
        best_obj = float("inf")
        best_params: Optional[Tuple[torch.Tensor, ...]] = None

        for ri in range(max(1, n_restarts)):
            if ri == 0:
                r_ls = self.raw_ls.clone().requires_grad_(True)
                r_os = self.raw_os.clone().requires_grad_(True)
                r_ns = self.raw_noise.clone().requires_grad_(True)
                m_c = self.mean_c.clone().requires_grad_(True)
            else:
                r_ls = torch.tensor(
                    rng.normal(_sigmoid_inv(0.35, 0.005, 4.0), 0.7, size=self.dim),
                    dtype=DTYPE,
                    requires_grad=True,
                )
                r_os = torch.tensor(rng.normal(0.0, 0.7), dtype=DTYPE, requires_grad=True)
                r_ns = torch.tensor(rng.normal(_sigmoid_inv(5e-3, 1e-4, 0.25), 0.8), dtype=DTYPE, requires_grad=True)
                m_c = torch.tensor(0.0, dtype=DTYPE, requires_grad=True)

            params = [r_ls, r_os, r_ns, m_c]
            opt = torch.optim.LBFGS(params, lr=0.8, max_iter=20, line_search_fn="strong_wolfe")

            def _closure():
                opt.zero_grad()
                obj, _, _ = self._neg_mll_and_cache(r_ls, r_os, r_ns, m_c, x_tr, y_tr)
                obj.backward()
                return obj

            failed = False
            try:
                opt.step(_closure)
                with torch.no_grad():
                    fin_obj, _, _ = self._neg_mll_and_cache(r_ls, r_os, r_ns, m_c, x_tr, y_tr)
                    val = float(fin_obj.item())
                if not math.isfinite(val):
                    failed = True
            except RuntimeError:
                failed = True

            if failed:
                # Fallback Adam optimization
                r_ls_a = self.raw_ls.clone().detach().requires_grad_(True)
                r_os_a = self.raw_os.clone().detach().requires_grad_(True)
                r_ns_a = self.raw_noise.clone().detach().requires_grad_(True)
                m_c_a = torch.tensor(0.0, dtype=DTYPE, requires_grad=True)
                adam = torch.optim.Adam([r_ls_a, r_os_a, r_ns_a, m_c_a], lr=0.05)
                for _ in range(30):
                    adam.zero_grad()
                    obj, _, _ = self._neg_mll_and_cache(r_ls_a, r_os_a, r_ns_a, m_c_a, x_tr, y_tr)
                    if torch.isfinite(obj):
                        obj.backward()
                        adam.step()
                params = [r_ls_a, r_os_a, r_ns_a, m_c_a]
                with torch.no_grad():
                    val = float(self._neg_mll_and_cache(r_ls_a, r_os_a, r_ns_a, m_c_a, x_tr, y_tr)[0].item())

            if math.isfinite(val) and val < best_obj:
                best_obj = val
                best_params = tuple(p.detach().clone() for p in params)

        if best_params is not None:
            self.raw_ls, self.raw_os, self.raw_noise, self.mean_c = best_params

        with torch.no_grad():
            _, L, alpha = self._neg_mll_and_cache(
                self.raw_ls, self.raw_os, self.raw_noise, self.mean_c, x_tr, y_tr
            )
            self._chol = L.detach()
            self._alpha = alpha.detach()

    def predict(self, x_test: torch.Tensor, full_cov: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        assert self.x_train is not None and self._chol is not None and self._alpha is not None
        ls, os, _ = self._unpack(self.raw_ls, self.raw_os, self.raw_noise)
        K_s = self._matern52_ard(self.x_train, x_test, ls, os)  # (N, M)
        mu = self.mean_c + torch.matmul(K_s.T, self._alpha)
        v = torch.linalg.solve_triangular(self._chol, K_s, upper=False)  # (N, M)
        if not full_cov:
            var = torch.clamp(os - torch.sum(v ** 2, dim=0), min=1e-9)
            return mu, var
        K_ss = self._matern52_ard(x_test, x_test, ls, os)
        cov = K_ss - torch.matmul(v.T, v)
        cov = 0.5 * (cov + cov.T)
        return mu, cov


def _log_expected_improvement(mu: torch.Tensor, var: torch.Tensor, best_f: float) -> torch.Tensor:
    """Numerically smooth Log Expected Improvement (Ament et al., NeurIPS 2023)."""
    sigma = torch.sqrt(torch.clamp(var, min=1e-12))
    z = (mu - best_f) / sigma

    z1 = torch.clamp(z, min=-6.0)
    phi1 = torch.exp(-0.5 * z1 * z1) / math.sqrt(2.0 * math.pi)
    Phi1 = 0.5 * torch.erfc(-z1 / math.sqrt(2.0))
    log_h1 = torch.log(torch.clamp(phi1 + z1 * Phi1, min=1e-30))

    z2 = torch.clamp(z, max=-6.0)
    inv_z2 = 1.0 / (z2 * z2)
    poly = torch.clamp(1.0 - 3.0 * inv_z2 + 15.0 * (inv_z2 ** 2), min=1e-12)
    log_h2 = -0.5 * (z2 * z2) - 0.5 * math.log(2.0 * math.pi) - 2.0 * torch.log(-z2) + torch.log(poly)

    log_h = torch.where(z >= -6.0, log_h1, log_h2)
    return torch.log(sigma) + log_h


def _sobol_unit(n: int, dim: int, seed: int) -> np.ndarray:
    eng = qmc.Sobol(d=dim, scramble=True, seed=int(seed))
    m = max(1, int(math.ceil(math.log2(max(2, int(n))))))
    pts = eng.random_base2(m=m)[: int(n)]
    return np.clip(pts, 0.0, 1.0)


def _optimize_log_ei(
    gp: _ExactARDMatern52GP,
    best_f_std: float,
    u_best: np.ndarray,
    u_seen: np.ndarray,
    step_seed: int,
) -> np.ndarray:
    dim = len(u_best)
    rng = np.random.default_rng(step_seed)
    cands_global = _sobol_unit(1536, dim, seed=step_seed)
    cands_local = np.clip(u_best[None, :] + rng.normal(0.0, 0.12, size=(512, dim)), 0.0, 1.0)
    cands_np = np.concatenate([cands_global, cands_local], axis=0)
    cands_t = torch.tensor(cands_np, dtype=DTYPE)

    with torch.no_grad():
        mu, var = gp.predict(cands_t, full_cov=False)
        scores = _log_expected_improvement(mu, var, best_f_std).numpy()

    # Mask exact duplicates
    if len(u_seen) > 0:
        dmin = np.min(sp_cdist(cands_np, u_seen), axis=1)
        scores = np.where(dmin < 1e-8, -1e9, scores)

    top_idx = np.argsort(scores)[-8:][::-1]
    u_seeds = torch.tensor(cands_np[top_idx].copy(), dtype=DTYPE, requires_grad=True)
    opt = torch.optim.Adam([u_seeds], lr=0.05)
    for _ in range(18):
        opt.zero_grad()
        mu_s, var_s = gp.predict(u_seeds, full_cov=False)
        loss = -torch.sum(_log_expected_improvement(mu_s, var_s, best_f_std))
        if torch.isfinite(loss):
            loss.backward()
            opt.step()
            with torch.no_grad():
                u_seeds.clamp_(0.0, 1.0)

    with torch.no_grad():
        mu_f, var_f = gp.predict(u_seeds, full_cov=False)
        sc_f = _log_expected_improvement(mu_f, var_f, best_f_std).numpy()
        cand_f = u_seeds.numpy()
    if len(u_seen) > 0:
        dmin_f = np.min(sp_cdist(cand_f, u_seen), axis=1)
        sc_f = np.where(dmin_f < 1e-8, -1e9, sc_f)
    best_i = int(np.argmax(sc_f))
    chosen = cand_f[best_i]
    if sc_f[best_i] <= -1e8:
        chosen = rng.uniform(0.0, 1.0, size=dim)
    return np.clip(chosen, 0.0, 1.0)


def run_gp_bo(
    eval_batch_fn: Callable[[np.ndarray], np.ndarray],
    bounds: Sequence[Tuple[float, float]],
    x_init: Optional[np.ndarray] = None,
    max_evals: int = 212,
    n_init: Optional[int] = None,
    seed: int = 2026,
    verbose: bool = True,
) -> Dict[str, object]:
    """Run Global ARD-GP Bayesian Optimization with LogEI (Jenkins et al., JASA 2024)."""
    t0 = time.perf_counter()
    b_arr = np.asarray(bounds, dtype=np.float64)
    lo = b_arr[:, 0]
    hi = b_arr[:, 1]
    span = np.maximum(hi - lo, 1e-12)
    dim = len(bounds)
    if n_init is None:
        n_init = min(max_evals // 2, 2 * dim)
    n_init = max(2, min(int(n_init), int(max_evals)))

    pe_eval_time = 0.0

    def _eval_u_batch(u_mat: np.ndarray) -> np.ndarray:
        nonlocal pe_eval_time
        x_phys = lo[None, :] + np.clip(u_mat, 0.0, 1.0) * span[None, :]
        ts = time.perf_counter()
        vals = np.asarray(eval_batch_fn(x_phys), dtype=np.float64)
        pe_eval_time += time.perf_counter() - ts
        return np.where(np.isfinite(vals), vals, 1e6)

    u_init = _sobol_unit(n_init, dim, seed=seed)
    if x_init is not None:
        u0 = np.clip((np.asarray(x_init, dtype=np.float64) - lo) / span, 0.0, 1.0)
        u_init[0] = u0

    losses_init = _eval_u_batch(u_init)
    u_all = u_init.copy()
    losses_all = losses_init.copy()
    n_evals = int(n_init)

    best_idx = int(np.argmin(losses_all))
    best_u = u_all[best_idx].copy()
    best_loss = float(losses_all[best_idx])

    gp = _ExactARDMatern52GP(dim=dim)
    history: List[Dict[str, float]] = [
        {"eval": float(n_evals), "best_loss": best_loss, "phase": 0.0}
    ]
    if verbose:
        print(f"[GP-BO init {n_evals}/{max_evals}] best_loss={best_loss:.5f}", flush=True)

    step = 0
    while n_evals < max_evals:
        step += 1
        y_raw = -losses_all  # Maximize negative training loss
        n_restarts = 3 if (step == 1 or step % 10 == 0) else 1
        gp.fit(u_all, y_raw, n_restarts=n_restarts, seed=int(seed) + step * 31)
        best_f_std = float((float(np.max(y_raw)) - gp.y_mean) / gp.y_std)
        u_next = _optimize_log_ei(gp, best_f_std, best_u, u_all, step_seed=int(seed) + step * 97)
        loss_next = float(_eval_u_batch(u_next[None, :])[0])

        u_all = np.vstack([u_all, u_next[None, :]])
        losses_all = np.append(losses_all, loss_next)
        n_evals += 1

        if loss_next < best_loss:
            best_loss = loss_next
            best_u = u_next.copy()

        history.append({"eval": float(n_evals), "best_loss": best_loss, "last_loss": loss_next})
        if verbose and (n_evals == max_evals or step == 1 or n_evals % max(20, (max_evals - n_init) // 5) == 0):
            print(f"[GP-BO {n_evals}/{max_evals}] best_loss={best_loss:.5f} | last={loss_next:.5f}", flush=True)

    total_time = time.perf_counter() - t0
    best_x = lo + best_u * span
    return {
        "best_x": best_x,
        "best_loss": float(best_loss),
        "n_forward_evals": int(n_evals),
        "elapsed_s": float(total_time),
        "pe_eval_time_s": float(pe_eval_time),
        "surrogate_time_s": float(max(0.0, total_time - pe_eval_time)),
        "n_init": int(n_init),
        "history": history,
        "pde_residual_rms": 0.0,
    }


def _select_turbo_batch(
    gp: _ExactARDMatern52GP,
    u_center: np.ndarray,
    tr_length: float,
    q: int,
    u_seen: np.ndarray,
    step_seed: int,
) -> np.ndarray:
    dim = len(u_center)
    ls = gp.lengthscales.numpy()
    log_ls = np.log(np.clip(ls, 1e-6, 1e3))
    weights = np.exp(log_ls - np.mean(log_ls))  # prod(weights) == 1
    tr_lb = np.clip(u_center - 0.5 * tr_length * weights, 0.0, 1.0)
    tr_ub = np.clip(u_center + 0.5 * tr_length * weights, 0.0, 1.0)

    n_cand = 512
    sobol_c = _sobol_unit(n_cand, dim, seed=step_seed)
    pert = tr_lb[None, :] + sobol_c * (tr_ub[None, :] - tr_lb[None, :])
    prob_perturb = min(20.0 / dim, 1.0)
    rng = np.random.default_rng(step_seed + 13)
    if prob_perturb < 1.0:
        mask = rng.uniform(0.0, 1.0, size=(n_cand, dim)) <= prob_perturb
        bad = np.where(~np.any(mask, axis=1))[0]
        for bi in bad:
            mask[bi, int(rng.integers(0, dim))] = True
        u_cand = np.where(mask, pert, u_center[None, :])
    else:
        u_cand = pert

    x_cand_t = torch.tensor(u_cand, dtype=DTYPE)
    with torch.no_grad():
        mu, cov = gp.predict(x_cand_t, full_cov=True)
        L_c, _ = _ExactARDMatern52GP._cholesky_with_jitter(cov + 1e-6 * torch.eye(n_cand, dtype=DTYPE))
        tgen = torch.Generator()
        tgen.manual_seed(int(step_seed) + 1009)
        z = torch.randn((n_cand, q), generator=tgen, dtype=DTYPE)
        samples = (mu.unsqueeze(1) + L_c @ z).numpy()  # (n_cand, q)

    chosen_list: List[np.ndarray] = []
    used_mask = np.zeros(n_cand, dtype=bool)
    if len(u_seen) > 0:
        dmin = np.min(sp_cdist(u_cand, u_seen), axis=1)
        used_mask |= (dmin < 1e-9)

    for qi in range(q):
        sc = np.where(used_mask, -1e9, samples[:, qi])
        idx = int(np.argmax(sc))
        if sc[idx] <= -1e8:
            pt = rng.uniform(tr_lb, tr_ub)
        else:
            pt = u_cand[idx].copy()
            used_mask[idx] = True
            # Mask identical rows across remaining draws
            ddup = np.linalg.norm(u_cand - pt[None, :], axis=-1)
            used_mask |= (ddup < 1e-9)
        chosen_list.append(pt)
    return np.stack(chosen_list, axis=0)


def run_turbo(
    eval_batch_fn: Callable[[np.ndarray], np.ndarray],
    bounds: Sequence[Tuple[float, float]],
    x_init: Optional[np.ndarray] = None,
    max_evals: int = 212,
    n_init: Optional[int] = None,
    batch_size: int = 4,
    seed: int = 2026,
    verbose: bool = True,
) -> Dict[str, object]:
    """Run TuRBO-1 Local GP Trust-Region Optimization with batch TS (Jenkins et al., ICASSP 2026)."""
    t0 = time.perf_counter()
    b_arr = np.asarray(bounds, dtype=np.float64)
    lo = b_arr[:, 0]
    hi = b_arr[:, 1]
    span = np.maximum(hi - lo, 1e-12)
    dim = len(bounds)
    if n_init is None:
        n_init = min(max_evals // 2, 2 * dim)
    n_init = max(2, min(int(n_init), int(max_evals)))
    batch_size = max(1, int(batch_size))

    length_init = 0.8
    length_min = 0.5 ** 7
    length_max = 1.6
    success_tolerance = 3
    failure_tolerance = max(4, math.ceil(dim / batch_size))

    pe_eval_time = 0.0

    def _eval_u_batch(u_mat: np.ndarray) -> np.ndarray:
        nonlocal pe_eval_time
        x_phys = lo[None, :] + np.clip(u_mat, 0.0, 1.0) * span[None, :]
        ts = time.perf_counter()
        vals = np.asarray(eval_batch_fn(x_phys), dtype=np.float64)
        pe_eval_time += time.perf_counter() - ts
        return np.where(np.isfinite(vals), vals, 1e6)

    u_init = _sobol_unit(n_init, dim, seed=seed)
    if x_init is not None:
        u0 = np.clip((np.asarray(x_init, dtype=np.float64) - lo) / span, 0.0, 1.0)
        u_init[0] = u0

    losses_init = _eval_u_batch(u_init)
    u_all = u_init.copy()
    losses_all = losses_init.copy()
    u_tr = u_init.copy()
    losses_tr = losses_init.copy()
    n_evals = int(n_init)

    best_idx = int(np.argmin(losses_all))
    best_u = u_all[best_idx].copy()
    best_loss = float(losses_all[best_idx])

    length = length_init
    succcount = 0
    failcount = 0
    n_restarts = 0
    gp = _ExactARDMatern52GP(dim=dim)

    history: List[Dict[str, float]] = [
        {"eval": float(n_evals), "best_loss": best_loss, "tr_length": length, "n_restarts": float(n_restarts)}
    ]
    if verbose:
        print(f"[TuRBO init {n_evals}/{max_evals}] best_loss={best_loss:.5f} | L={length:.3f}", flush=True)

    step = 0
    while n_evals < max_evals:
        step += 1
        if length < length_min:
            n_restarts += 1
            length = length_init
            succcount = 0
            failcount = 0
            k_re = min(n_init, max_evals - n_evals)
            if k_re <= 0:
                break
            u_re = _sobol_unit(k_re, dim, seed=int(seed) + 7919 * n_restarts)
            losses_re = _eval_u_batch(u_re)
            u_all = np.vstack([u_all, u_re])
            losses_all = np.append(losses_all, losses_re)
            u_tr = u_re.copy()
            losses_tr = losses_re.copy()
            n_evals += k_re
            g_best = int(np.argmin(losses_all))
            if float(losses_all[g_best]) < best_loss:
                best_loss = float(losses_all[g_best])
                best_u = u_all[g_best].copy()
            history.append({"eval": float(n_evals), "best_loss": best_loss, "tr_length": length, "n_restarts": float(n_restarts)})
            if verbose:
                print(f"[TuRBO restart#{n_restarts} {n_evals}/{max_evals}] best_loss={best_loss:.5f}", flush=True)
            continue

        y_tr_raw = -losses_tr
        n_restarts_gp = 3 if (step == 1 or len(u_tr) == n_init or step % 6 == 0) else 1
        gp.fit(u_tr, y_tr_raw, n_restarts=n_restarts_gp, seed=int(seed) + step * 37)

        tr_best_idx = int(np.argmin(losses_tr))
        u_center = u_tr[tr_best_idx].copy()
        best_tr_y_prev = float(y_tr_raw[tr_best_idx])

        q = min(batch_size, max_evals - n_evals)
        u_next_b = _select_turbo_batch(gp, u_center, length, q, u_all, step_seed=int(seed) + step * 101)
        losses_b = _eval_u_batch(u_next_b)

        u_all = np.vstack([u_all, u_next_b])
        losses_all = np.append(losses_all, losses_b)
        u_tr = np.vstack([u_tr, u_next_b])
        losses_tr = np.append(losses_tr, losses_b)
        n_evals += q

        max_new_y = float(np.max(-losses_b))
        if max_new_y > best_tr_y_prev + 1e-3 * max(abs(best_tr_y_prev), 1e-6):
            succcount += 1
            failcount = 0
        else:
            succcount = 0
            failcount += 1

        if succcount >= success_tolerance:
            length = min(2.0 * length, length_max)
            succcount = 0
        elif failcount >= failure_tolerance:
            length = 0.5 * length
            failcount = 0

        batch_best_i = int(np.argmin(losses_b))
        if float(losses_b[batch_best_i]) < best_loss:
            best_loss = float(losses_b[batch_best_i])
            best_u = u_next_b[batch_best_i].copy()

        history.append({"eval": float(n_evals), "best_loss": best_loss, "tr_length": length, "n_restarts": float(n_restarts)})
        if verbose and (n_evals == max_evals or step == 1 or step % max(6, ((max_evals - n_init) // max(1, batch_size)) // 5) == 0):
            print(
                f"[TuRBO {n_evals}/{max_evals}] best_loss={best_loss:.5f} | L={length:.4f} | restarts={n_restarts}",
                flush=True,
            )

    total_time = time.perf_counter() - t0
    best_x = lo + best_u * span
    return {
        "best_x": best_x,
        "best_loss": float(best_loss),
        "n_forward_evals": int(n_evals),
        "elapsed_s": float(total_time),
        "pe_eval_time_s": float(pe_eval_time),
        "surrogate_time_s": float(max(0.0, total_time - pe_eval_time)),
        "n_init": int(n_init),
        "batch_size": int(batch_size),
        "n_restarts": int(n_restarts),
        "history": history,
        "pde_residual_rms": 0.0,
    }
