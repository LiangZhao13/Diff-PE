"""Differentiable batched complex tridiagonal solver with exact Wirtinger adjoint."""

from __future__ import annotations

import ctypes
import math
import os
import subprocess
from pathlib import Path
from typing import Tuple

import torch

_SOLVER_DIR = Path(__file__).resolve().parent
_CPP_PATH = _SOLVER_DIR / "_thomas_cpu.cpp"
_SO_PATH = _SOLVER_DIR / "_thomas_cpu.so"
_LIB = None


def _load_cpu_lib():
    global _LIB
    if _LIB is not None:
        return _LIB

    if not _SO_PATH.exists() or _CPP_PATH.stat().st_mtime > _SO_PATH.stat().st_mtime:
        cmd = [
            "g++",
            "-O3",
            "-std=c++17",
            "-shared",
            "-fPIC",
            "-fopenmp",
            str(_CPP_PATH),
            "-o",
            str(_SO_PATH),
        ]
        # Only pass -march=native if supported cleanly
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(
                f"Failed to compile {_CPP_PATH}:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}"
            )

    lib = ctypes.CDLL(str(_SO_PATH))
    lib.solve_tridiag_complex128.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.solve_tridiag_complex128.restype = None

    lib.solve_tridiag_complex64.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.solve_tridiag_complex64.restype = None

    _LIB = lib
    return _LIB


def _solve_tridiag_forward_impl(
    dl: torch.Tensor, d: torch.Tensor, du: torch.Tensor, rhs: torch.Tensor
) -> torch.Tensor:
    """Solve batched tridiagonal systems A x = rhs without autograd tracking."""
    orig_shape = rhs.shape
    N = orig_shape[-1]
    batch_shape = orig_shape[:-1]
    B = math.prod(batch_shape) if len(batch_shape) > 0 else 1

    dl_c = dl.expand(*batch_shape, N - 1).resolve_conj().resolve_neg().contiguous().view(B, N - 1)
    d_c = d.expand(*batch_shape, N).resolve_conj().resolve_neg().contiguous().view(B, N)
    du_c = du.expand(*batch_shape, N - 1).resolve_conj().resolve_neg().contiguous().view(B, N - 1)
    rhs_c = rhs.resolve_conj().resolve_neg().contiguous().view(B, N)

    if not d_c.is_cuda and d_c.dtype in (torch.complex128, torch.complex64):
        lib = _load_cpu_lib()
        x = torch.empty_like(rhs_c)
        if d_c.dtype == torch.complex128:
            lib.solve_tridiag_complex128(
                B,
                N,
                dl_c.data_ptr(),
                d_c.data_ptr(),
                du_c.data_ptr(),
                rhs_c.data_ptr(),
                x.data_ptr(),
            )
        else:
            lib.solve_tridiag_complex64(
                B,
                N,
                dl_c.data_ptr(),
                d_c.data_ptr(),
                du_c.data_ptr(),
                rhs_c.data_ptr(),
                x.data_ptr(),
            )
        return x.view(orig_shape)

    # Pure PyTorch fallback (for CUDA or non-standard dtypes)
    # Vectorized Thomas algorithm across batch dimension B
    c_prime = [None] * (N - 1)
    y_prime = [None] * N
    denom = d_c[:, 0]
    if N == 1:
        return (rhs_c / denom.unsqueeze(-1)).view(orig_shape)

    c_prime[0] = du_c[:, 0] / denom
    y_prime[0] = rhs_c[:, 0] / denom
    for i in range(1, N - 1):
        a = dl_c[:, i - 1]
        denom = d_c[:, i] - a * c_prime[i - 1]
        c_prime[i] = du_c[:, i] / denom
        y_prime[i] = (rhs_c[:, i] - a * y_prime[i - 1]) / denom

    a = dl_c[:, N - 2]
    denom = d_c[:, N - 1] - a * c_prime[N - 2]
    y_prime[N - 1] = (rhs_c[:, N - 1] - a * y_prime[N - 2]) / denom

    x_cols = [None] * N
    x_cols[N - 1] = y_prime[N - 1]
    for i in range(N - 2, -1, -1):
        x_cols[i] = y_prime[i] - c_prime[i] * x_cols[i + 1]
    x = torch.stack(x_cols, dim=-1)
    return x.view(orig_shape)


def _reduce_grad_to_shape(grad: torch.Tensor, target_shape: Tuple[int, ...]) -> torch.Tensor:
    """Sum broadcasted dimensions so grad matches original tensor shape."""
    if grad.shape == target_shape:
        return grad
    ndim_diff = grad.ndim - len(target_shape)
    if ndim_diff > 0:
        grad = grad.sum(dim=tuple(range(ndim_diff)))
    reduce_dims = tuple(
        i for i, (gs, ts) in enumerate(zip(grad.shape, target_shape)) if ts == 1 and gs != 1
    )
    if reduce_dims:
        grad = grad.sum(dim=reduce_dims, keepdim=True)
    return grad


class TridiagSolveFn(torch.autograd.Function):
    """Custom autograd Function for batched complex tridiagonal solve A y = rhs.

    Uses exact Wirtinger adjoint: A^H lam = grad_y, eliminating unrolled Thomas graph.
    """

    @staticmethod
    def forward(ctx, dl: torch.Tensor, d: torch.Tensor, du: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
        y = _solve_tridiag_forward_impl(dl, d, du, rhs)
        ctx.save_for_backward(dl, d, du, y)
        ctx.input_shapes = (dl.shape, d.shape, du.shape, rhs.shape)
        return y

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        dl, d, du, y = ctx.saved_tensors
        dl_shape, d_shape, du_shape, rhs_shape = ctx.input_shapes

        # Solve A^H lam = grad_y
        # (A^H) has subdiagonal du.conj(), diagonal d.conj(), superdiagonal dl.conj()
        lam = _solve_tridiag_forward_impl(du.conj(), d.conj(), dl.conj(), grad_y)

        grad_rhs = _reduce_grad_to_shape(lam, rhs_shape) if ctx.needs_input_grad[3] else None
        grad_d = (
            _reduce_grad_to_shape(-(lam * y.conj()), d_shape)
            if ctx.needs_input_grad[1]
            else None
        )
        grad_dl = (
            _reduce_grad_to_shape(-(lam[..., 1:] * y[..., :-1].conj()), dl_shape)
            if ctx.needs_input_grad[0]
            else None
        )
        grad_du = (
            _reduce_grad_to_shape(-(lam[..., :-1] * y[..., 1:].conj()), du_shape)
            if ctx.needs_input_grad[2]
            else None
        )
        return grad_dl, grad_d, grad_du, grad_rhs


def solve_tridiagonal(
    dl: torch.Tensor, d: torch.Tensor, du: torch.Tensor, rhs: torch.Tensor
) -> torch.Tensor:
    """Solve batched tridiagonal system A y = rhs with custom Wirtinger adjoint.

    Args:
        dl: Subdiagonal tensor of shape (..., N - 1)
        d: Main diagonal tensor of shape (..., N)
        du: Superdiagonal tensor of shape (..., N - 1)
        rhs: Right-hand side tensor of shape (..., N)

    Returns:
        Solution tensor y of shape (..., N)
    """
    return TridiagSolveFn.apply(dl, d, du, rhs)
