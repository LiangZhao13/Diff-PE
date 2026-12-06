"""Gerstoft (1994)-style SAGA/Genetic Algorithm + Powell local polish global geoacoustic baseline."""

from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize


def run_saga_ga(
    eval_batch_fn: Callable[[np.ndarray], np.ndarray],
    bounds: Sequence[Tuple[float, float]],
    x_init: Optional[np.ndarray] = None,
    pop_size: int = 24,
    n_gens: int = 14,
    powell_maxfev: int = 60,
    seed: int = 2026,
    verbose: bool = True,
) -> Dict[str, object]:
    """Run real-coded Genetic Algorithm (BLX-alpha + decaying Gaussian mutation) + Powell polish.

    Operates in normalized [0, 1]^D parameter space for scale-invariant evolutionary search,
    calling `eval_batch_fn(X_phys)` where `X_phys` has shape `(B, D)`.
    """
    t0 = time.time()
    rng = np.random.default_rng(seed)
    b_arr = np.asarray(bounds, dtype=np.float64)
    lo = b_arr[:, 0]
    hi = b_arr[:, 1]
    span = np.maximum(hi - lo, 1e-12)
    dim = len(bounds)

    pop_u = rng.uniform(0.0, 1.0, size=(pop_size, dim))
    if x_init is not None:
        u0 = np.clip((np.asarray(x_init, dtype=np.float64) - lo) / span, 0.0, 1.0)
        pop_u[0] = u0
        if pop_size > 2:
            pop_u[1] = np.clip(u0 + rng.normal(0.0, 0.08, size=dim), 0.0, 1.0)

    n_evals = 0
    history: List[Dict[str, float]] = []

    def _eval_u(u_mat: np.ndarray) -> np.ndarray:
        nonlocal n_evals
        x_phys = lo[None, :] + np.clip(u_mat, 0.0, 1.0) * span[None, :]
        vals = np.asarray(eval_batch_fn(x_phys), dtype=np.float64)
        n_evals += int(x_phys.shape[0])
        return np.where(np.isfinite(vals), vals, 1e6)

    fitness = _eval_u(pop_u)
    best_idx = int(np.argmin(fitness))
    best_u = pop_u[best_idx].copy()
    best_loss = float(fitness[best_idx])

    for gen in range(n_gens):
        order = np.argsort(fitness)
        next_u = np.zeros_like(pop_u)
        # Elitism: preserve top 2 individuals
        n_elite = min(2, pop_size)
        next_u[:n_elite] = pop_u[order[:n_elite]]

        # Decaying Gaussian mutation scale in normalized [0, 1] space
        frac = gen / max(n_gens - 1, 1)
        sigma = 0.22 * (0.18 ** frac)

        for ci in range(n_elite, pop_size):
            # Tournament selection (k=3)
            cands1 = rng.integers(0, pop_size, size=3)
            p1 = pop_u[cands1[int(np.argmin(fitness[cands1]))]]
            cands2 = rng.integers(0, pop_size, size=3)
            p2 = pop_u[cands2[int(np.argmin(fitness[cands2]))]]

            # BLX-alpha crossover
            alpha = 0.35
            c_min = np.minimum(p1, p2)
            c_max = np.maximum(p1, p2)
            diff = c_max - c_min
            low_b = c_min - alpha * diff
            high_b = c_max + alpha * diff
            child = rng.uniform(low_b, high_b)

            # Gaussian mutation per coordinate with prob 0.35
            mut_mask = rng.uniform(0.0, 1.0, size=dim) < 0.35
            if not np.any(mut_mask):
                mut_mask[int(rng.integers(0, dim))] = True
            child[mut_mask] += rng.normal(0.0, sigma, size=int(np.sum(mut_mask)))
            next_u[ci] = np.clip(child, 0.0, 1.0)

        pop_u = next_u
        fitness = _eval_u(pop_u)
        gen_best_idx = int(np.argmin(fitness))
        if float(fitness[gen_best_idx]) < best_loss:
            best_loss = float(fitness[gen_best_idx])
            best_u = pop_u[gen_best_idx].copy()

        history.append({"gen": float(gen + 1), "best_loss": best_loss, "mean_loss": float(np.mean(fitness))})
        if verbose and (gen == 0 or (gen + 1) % max(1, n_gens // 4) == 0 or gen == n_gens - 1):
            print(f"[SAGA/GA gen {gen+1}/{n_gens}] best_loss={best_loss:.5f} | n_evals={n_evals}", flush=True)

    # Local Powell polish around GA winner
    if powell_maxfev > 0:
        def _powell_obj(u_vec: np.ndarray) -> float:
            u_c = np.clip(u_vec, 0.0, 1.0)
            val = float(_eval_u(u_c[None, :])[0])
            # Soft bound barrier so Powell stays in [0, 1]^D cleanly
            out_pen = float(np.sum((u_vec - u_c) ** 2))
            return val + 10.0 * out_pen

        res = minimize(
            _powell_obj,
            best_u,
            method="Powell",
            options={"maxfev": int(powell_maxfev), "ftol": 1e-4, "xtol": 1e-3},
        )
        cand_u = np.clip(res.x, 0.0, 1.0)
        cand_val = float(_eval_u(cand_u[None, :])[0])
        if cand_val <= best_loss:
            best_loss = cand_val
            best_u = cand_u
        if verbose:
            print(f"[SAGA+Powell] final_loss={best_loss:.5f} | total_evals={n_evals}", flush=True)

    best_x = lo + best_u * span
    return {
        "best_x": best_x,
        "best_loss": float(best_loss),
        "n_forward_evals": int(n_evals),
        "elapsed_s": float(time.time() - t0),
        "history": history,
        "pde_residual_rms": 0.0,
    }
