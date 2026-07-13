"""
Fractal Expansion Engine (FEE)

Specification Compliance:
- Chaos Matrix C: Fixed orthogonal (Haar-distributed) using torch.nn.init.orthogonal_, buffer
- Bias b: Small random values, frozen
- IFS Step: def T(M): phi = torch.tanh(M @ C + b); return M * M + phi
- NO projection during expansion (raw IFS stability test)
"""

from typing import List, Tuple

import torch
import torch.nn as nn


class FractalExpansionEngine(nn.Module):
    """
    Fractal Expansion Engine (FEE) - EXACT specification implementation
    """

    def __init__(self, ds: int = 128, use_bias: bool = True, bias_scale: float = 0.01):
        super().__init__()
        self.ds = ds
        self.use_bias = use_bias

        # Fixed orthogonal chaos matrix (Haar-distributed), stored as buffer (no gradients)
        C = torch.empty(ds, ds)
        nn.init.orthogonal_(C)
        self.register_buffer('C', C)

        # Bias (small random values, frozen)
        if use_bias:
            b = torch.randn(ds) * bias_scale
            self.register_buffer('b', b)
        else:
            self.register_buffer('b', torch.zeros(ds))

    def T(self, M: torch.Tensor) -> torch.Tensor:
        """
        EXACT IFS STEP AS SPECIFIED

        phi = torch.tanh(M @ C + b)
        return M * M + phi
        """
        phi = torch.tanh(torch.mm(M, self.C) + self.b)
        return M * M + phi

    def expand(self, seed: torch.Tensor, num_iterations: int = 4) -> Tuple[torch.Tensor, List[float]]:
        """
        Apply IFS iterations WITHOUT any projection (tests raw IFS stability).
        """
        M_current = seed.clone()
        frob_norms = [torch.norm(M_current, p='fro').item()]

        for _ in range(num_iterations):
            M_current = self.T(M_current)
            frob_norms.append(torch.norm(M_current, p='fro').item())

        return M_current, frob_norms

    def check_orthogonality(self) -> float:
        """Check how orthogonal the chaos matrix is."""
        C = self.C
        ortho_error = torch.norm(C @ C.T - torch.eye(self.ds, device=C.device), p='fro')
        return ortho_error.item()
