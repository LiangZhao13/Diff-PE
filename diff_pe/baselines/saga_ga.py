"""Gerstoft (1994)-style SAGA/Genetic Algorithm + Powell local polish global geoacoustic baseline."""

from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize


class _BudgetExhausted(Exception):
    pass


def run_saga_ga(
    eval_batch_fn: Callable[[np.ndarray], np.ndarray],
    bounds: Sequence[Tuple[float, float]],
    x_init: Optional[np.ndarray] = None,
    pop_size: int = 24,
    n_gens: int = 14,
    powell_maxfev: int = 60,
    max_evals: Optional[int] = None,
    seed: int = 2026,
    verbose: bool = True,
) -> Dict[str, object]:
    """Run real-coded Genetic Algorithm (BLX-alpha + decaying Gaussian mutation) + Powell polish.

    Operates in normalized [0, 1]^D parameter space for scale-invariant evolutionary search,
    calling `eval_batch_fn(X_phys)` where `X_phys` has shape `(B, D)`.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    b_arr = np.asarray(bounds, dtype=np.float64)
    lo = b_arr[:, 0]
    hi = b_arr[:, 1]
    span = np.maximum(hi - lo, 1e-12)
    dim = len(bounds)

    if max_evals is not None and max_evals < pop_size:
        pop_size = max(1, int(max_evals))

    pop_u = rng.uniform(0.0, 1.0, size=(pop_size, dim))
    if x_init is not None:
        u0 = np.clip((np.asarray(x_init, dtype=np.float64) - lo) / span, 0.0, 1.0)
        pop_u[0] = u0
        if pop_size > 2:
            pop_u[1] = np.clip(u0 + rng.normal(0.0, 0.08, size=dim), 0.0, 1.0)

    n_evals = 0
    pe_eval_time = 0.0
    history: List[Dict[str, float]] = []
    best_u = pop_u[0].copy()
    best_loss = float("inf")

    def _eval_u(u_mat: np.ndarray) -> np.ndarray:
        nonlocal n_evals, pe_eval_time, best_u, best_loss
        u_clip = np.clip(u_mat, 0.0, 1.0)
        if max_evals is not None:
            rem = int(max_evals) - n_evals
            if rem <= 0:
                raise _BudgetExhausted()
            if u_clip.shape[0] > rem:
                u_clip = u_clip[:rem]
        x_phys = lo[None, :] + u_clip * span[None, :]
        ts = time.perf_counter()
        vals = np.asarray(eval_batch_fn(x_phys), dtype=np.float64)
        pe_eval_time += time.perf_counter() - ts
        vals = np.where(np.isfinite(vals), vals, 1e6)
        n_evals += int(x_phys.shape[0])
        if vals.size > 0:
            bi = int(np.argmin(vals))
            if float(vals[bi]) < best_loss:
                best_loss = float(vals[bi])
                best_u = u_clip[bi].copy()
        return vals

    fitness = _eval_u(pop_u)

    for gen in range(n_gens):
        if max_evals is not None and n_evals >= max_evals:
            break
        order = np.argsort(fitness)
        next_u = np.zeros_like(pop_u)
        n_elite = min(2, pop_size)
        next_u[:n_elite] = pop_u[order[:n_elite]]

        frac = gen / max(n_gens - 1, 1)
        sigma = 0.22 * (0.18 ** frac)

        for ci in range(n_elite, pop_size):
            cands1 = rng.integers(0, pop_size, size=3)
            p1 = pop_u[cands1[int(np.argmin(fitness[cands1]))]]
            cands2 = rng.integers(0, pop_size, size=3)
            p2 = pop_u[cands2[int(np.argmin(fitness[cands2]))]]

            alpha = 0.35
            c_min = np.minimum(p1, p2)
            c_max = np.maximum(p1, p2)
            diff = c_max - c_min
            low_b = c_min - alpha * diff
            high_b = c_max + alpha * diff
            child = rng.uniform(low_b, high_b)

            mut_mask = rng.uniform(0.0, 1.0, size=dim) < 0.35
            if not np.any(mut_mask):
                mut_mask[int(rng.integers(0, dim))] = True
            child[mut_mask] += rng.normal(0.0, sigma, size=int(np.sum(mut_mask)))
            next_u[ci] = np.clip(child, 0.0, 1.0)

        if max_evals is not None and (max_evals - n_evals) < pop_size:
            rem_k = max_evals - n_evals
            next_u = next_u[:rem_k]
            fitness_sub = _eval_u(next_u)
            if len(fitness_sub) > 0:
                pop_u = np.vstack([next_u, pop_u[: max(0, pop_size - rem_k)]])
                fitness = np.concatenate([fitness_sub, fitness[: max(0, pop_size - rem_k)]])
        else:
            pop_u = next_u
            fitness = _eval_u(pop_u)

        history.append({"gen": float(gen + 1), "best_loss": best_loss, "mean_loss": float(np.mean(fitness))})
        if verbose and (gen == 0 or (gen + 1) % max(1, n_gens // 4) == 0 or gen == n_gens - 1):
            print(f"[SAGA/GA gen {gen+1}/{n_gens}] best_loss={best_loss:.5f} | n_evals={n_evals}", flush=True)

    # Local Powell polish around GA winner
    if powell_maxfev > 0 and (max_evals is None or n_evals < max_evals):
        avail = powell_maxfev if max_evals is None else min(int(powell_maxfev), int(max_evals) - n_evals)
        if avail > 0:
            def _powell_obj(u_vec: np.ndarray) -> float:
                u_c = np.clip(u_vec, 0.0, 1.0)
                val = float(_eval_u(u_c[None, :])[0])
                out_pen = float(np.sum((u_vec - u_c) ** 2))
                return val + 10.0 * out_pen

            try:
                res = minimize(
                    _powell_obj,
                    best_u,
                    method="Powell",
                    options={"maxfev": int(avail), "ftol": 1e-4, "xtol": 1e-3},
                )
                if max_evals is None or n_evals < max_evals:
                    cand_u = np.clip(res.x, 0.0, 1.0)
                    _eval_u(cand_u[None, :])
            except _BudgetExhausted:
                pass
        if verbose:
            print(f"[SAGA+Powell] final_loss={best_loss:.5f} | total_evals={n_evals}", flush=True)

    total_time = time.perf_counter() - t0
    best_x = lo + best_u * span
    return {
        "best_x": best_x,
        "best_loss": float(best_loss),
        "n_forward_evals": int(n_evals),
        "elapsed_s": float(total_time),
        "pe_eval_time_s": float(pe_eval_time),
        "surrogate_time_s": float(max(0.0, total_time - pe_eval_time)),
        "history": history,
        "pde_residual_rms": 0.0,
    }
