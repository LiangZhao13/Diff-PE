"""Benchmark environments and zero-inverse-crime synthetic testbeds for Diff-PE Stage 2."""

from .synthetic_env import generate_synthetic_slope_front_benchmark, eval_ssp_2d_numpy

__all__ = [
    "generate_synthetic_slope_front_benchmark",
    "eval_ssp_2d_numpy",
]
