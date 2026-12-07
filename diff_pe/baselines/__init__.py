"""Literature baselines for Stage 2 benchmarking: SAGA/GA, Pure PINN, and Unregularized AD-PE."""

from .ad_pe import UnconstrainedSSPGrid, run_ad_pe_baseline
from .gp_bo import run_gp_bo, run_turbo
from .pinn import WavefieldPINN, run_pinn_inversion
from .saga_ga import run_saga_ga

__all__ = [
    "run_saga_ga",
    "run_gp_bo",
    "run_turbo",
    "WavefieldPINN",
    "run_pinn_inversion",
    "UnconstrainedSSPGrid",
    "run_ad_pe_baseline",
]
