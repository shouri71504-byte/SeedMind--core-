"""
Shared utilities for the SeedMind architecture.

Covers:
- Contractivity projection (Frobenius-norm clamping), generalizing the
  pattern used in gsc.GeneticSeedCore.project()
- Spectral radius computation and rescaling (power iteration), generalizing
  the orthogonality/scale checks used in fee.FractalExpansionEngine
- Gradient projection helpers for use in trainer.py
"""

from typing import Optional

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Contractivity projection
# ---------------------------------------------------------------------------

def frobenius_project(
    tensor: torch.Tensor,
    gamma: float,
    in_place: bool = False,
) -> torch.Tensor:
    """
    Project a tensor onto the Frobenius-norm ball of radius `gamma`.

    If ||tensor||_F > gamma, rescale so ||tensor||_F == gamma.
    Otherwise, return unchanged.

    This is the same operation as gsc.GeneticSeedCore.project(), factored
    out so it can be reused on any tensor (e.g. gradients, intermediate
    activations) rather than only the GSC seed parameter.

    Parameters
    ----------
    tensor : torch.Tensor
        Tensor to project. Any shape.
    gamma : float
        Maximum allowed Frobenius norm.
    in_place : bool
        If True, modify `tensor` in place (requires tensor to allow it,
        e.g. via .data) and return it. If False, return a new tensor.
    """
    with torch.no_grad():
        nrm = torch.norm(tensor, p='fro')
        if nrm > gamma:
            scale = gamma / nrm
            if in_place:
                tensor.mul_(scale)
                return tensor
            return tensor * scale
    return tensor if in_place else tensor.clone()


def is_within_contractivity_bound(tensor: torch.Tensor, gamma: float, atol: float = 1e-6) -> bool:
    """Return True if ||tensor||_F <= gamma (within tolerance)."""
    return torch.norm(tensor, p='fro').item() <= gamma + atol


# ---------------------------------------------------------------------------
# Spectral radius utilities
# ---------------------------------------------------------------------------

def spectral_radius_power_iteration(
    matrix: torch.Tensor,
    num_iters: int = 50,
    tol: float = 1e-6,
    generator: Optional[torch.Generator] = None,
) -> float:
    """
    Estimate the spectral radius (largest-magnitude eigenvalue) of a square
    matrix using power iteration. Works for dense torch tensors.

    For sparse/very large matrices (e.g. ESM's reservoir), prefer
    scipy.sparse.linalg.eigs directly, as done in esm.py — this helper is
    intended for the smaller dense matrices used elsewhere in the
    architecture (e.g. GSC seeds, FEE chaos matrices).

    Parameters
    ----------
    matrix : torch.Tensor
        Square matrix (n x n).
    num_iters : int
        Maximum number of power-iteration steps.
    tol : float
        Convergence tolerance on the estimated eigenvalue.
    generator : torch.Generator, optional
        RNG for reproducible initial vector.
    """
    assert matrix.dim() == 2 and matrix.shape[0] == matrix.shape[1], \
        "spectral_radius_power_iteration expects a square matrix"

    n = matrix.shape[0]
    if generator is not None:
        v = torch.randn(n, device=matrix.device, dtype=matrix.dtype, generator=generator)
    else:
        v = torch.randn(n, device=matrix.device, dtype=matrix.dtype)
    v = v / (torch.norm(v) + 1e-12)

    eigenvalue_est = 0.0
    for _ in range(num_iters):
        v_next = matrix @ v
        norm = torch.norm(v_next)
        if norm < 1e-12:
            return 0.0
        v_next = v_next / norm

        new_est = torch.dot(v_next, matrix @ v_next).item()
        if abs(new_est - eigenvalue_est) < tol:
            eigenvalue_est = new_est
            v = v_next
            break
        eigenvalue_est = new_est
        v = v_next

    return abs(eigenvalue_est)


def scale_to_spectral_radius(
    matrix: torch.Tensor,
    target_rho: float,
    num_iters: int = 50,
    in_place: bool = False,
) -> torch.Tensor:
    """
    Rescale a square matrix so its spectral radius equals `target_rho`.

    Generalizes the rescaling step used in esm._build_reservoir()
    (W <- (rho_target / rho(W)) * W), but for dense torch tensors.
    """
    rho = spectral_radius_power_iteration(matrix, num_iters=num_iters)
    if rho < 1e-10:
        raise ValueError(
            "Matrix spectral radius is ~0; cannot rescale to target_rho."
        )
    scale = target_rho / rho
    if in_place:
        matrix.mul_(scale)
        return matrix
    return matrix * scale


# ---------------------------------------------------------------------------
# Gradient projection (for trainer.py)
# ---------------------------------------------------------------------------

def project_gradients(
    parameters,
    max_norm: float,
) -> float:
    """
    Clip/project the gradients of an iterable of parameters so the total
    gradient Frobenius norm does not exceed `max_norm`. Thin wrapper around
    torch.nn.utils.clip_grad_norm_, provided here so trainer.py has a single
    place to call for gradient projection consistent with the rest of the
    architecture's "projection" terminology.

    Returns the total norm of the gradients (pre-clipping), as reported by
    clip_grad_norm_.
    """
    return nn.utils.clip_grad_norm_(parameters, max_norm=max_norm).item()


def count_parameters(module: nn.Module, trainable_only: bool = True) -> int:
    """Count the number of parameters in an nn.Module."""
    if trainable_only:
        return sum(p.numel() for p in module.parameters() if p.requires_grad)
    return sum(p.numel() for p in module.parameters())
