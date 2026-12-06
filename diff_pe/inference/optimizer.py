"""Multi-frequency continuation MAP optimization with 2-phase residual decoupling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


@dataclass
class ContinuationStage:
    """Single stage in multi-frequency continuation + residual decoupling schedule."""

    name: str
    freq_indices: Sequence[int]
    n_iters: int
    lr: float = 0.03
    w_w1: float = 2.0
    w_env: float = 0.5
    w_coh: float = 1.0
    enable_residual: bool = False
    enable_range_dep: bool = True


class MultiFreqContinuationOptimizer:
    """Runs staged low->mid->full frequency continuation with Adam + cosine LR."""

    def __init__(
        self,
        params_fn: Callable[[], List[torch.nn.Parameter]],
        eval_step_fn: Callable[[ContinuationStage], Tuple[torch.Tensor, Dict[str, float]]],
        on_stage_start: Optional[Callable[[ContinuationStage], None]] = None,
        grad_clip: float = 5.0,
    ) -> None:
        self.params_fn = params_fn
        self.eval_step_fn = eval_step_fn
        self.on_stage_start = on_stage_start
        self.grad_clip = float(grad_clip)

    def run(
        self,
        stages: Sequence[ContinuationStage],
        verbose: bool = True,
    ) -> List[Dict[str, float]]:
        history: List[Dict[str, float]] = []
        global_step = 0

        for stage in stages:
            if self.on_stage_start is not None:
                self.on_stage_start(stage)

            params = [p for p in self.params_fn() if p.requires_grad]
            if not params:
                continue
            opt = torch.optim.Adam(params, lr=stage.lr)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=max(stage.n_iters, 1), eta_min=stage.lr * 0.1
            )

            for it in range(stage.n_iters):
                opt.zero_grad(set_to_none=True)
                loss, metrics = self.eval_step_fn(stage)
                loss.backward()
                if self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(params, self.grad_clip)
                opt.step()
                sched.step()

                rec = {"stage": stage.name, "step": global_step, "loss": float(loss.detach().item())}
                rec.update({k: float(v) for k, v in metrics.items()})
                history.append(rec)
                global_step += 1

                if verbose and (it == 0 or (it + 1) % max(1, stage.n_iters // 3) == 0 or it == stage.n_iters - 1):
                    msg = " | ".join(f"{k}={v:.4f}" for k, v in rec.items() if isinstance(v, float))
                    print(f"[{stage.name} {it+1}/{stage.n_iters}] {msg}", flush=True)

        return history
