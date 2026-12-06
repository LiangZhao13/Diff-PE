"""Multi-frequency continuation MAP optimization with 2-phase residual decoupling."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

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
        params_fn: Callable[[], Union[List[torch.nn.Parameter], List[Dict[str, Any]]]],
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

            raw_items = self.params_fn()
            if not raw_items:
                continue
            if isinstance(raw_items[0], dict):
                param_groups: List[Dict[str, Any]] = []
                params: List[torch.nn.Parameter] = []
                for g in raw_items:
                    gp = [p for p in g["params"] if p.requires_grad]
                    if not gp:
                        continue
                    g_copy = {k: v for k, v in g.items() if k not in ("params", "lr_scale")}
                    g_copy["params"] = gp
                    g_copy["lr"] = stage.lr * float(g.get("lr_scale", 1.0))
                    param_groups.append(g_copy)
                    params.extend(gp)
                if not params:
                    continue
                opt = torch.optim.Adam(param_groups)
            else:
                params = [p for p in raw_items if p.requires_grad]
                if not params:
                    continue
                opt = torch.optim.Adam(params, lr=stage.lr)

            t_max = max(stage.n_iters, 1)
            sched = torch.optim.lr_scheduler.LambdaLR(
                opt,
                lr_lambda=lambda e, tm=t_max: 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(e, tm) / tm)),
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
