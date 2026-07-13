"""
Genetic Seed Core (GSC)

Specification Compliance:
- Initialization: S = torch.empty(d_s, d_s), bound = alpha/(d_s**0.5), nn.init.uniform_(S, -bound, bound)
- Projection: with torch.no_grad(): nrm = torch.norm(seed, p='fro'); if nrm > gamma: seed *= gamma/nrm
"""

import torch
import torch.nn as nn


class GeneticSeedCore(nn.Module):
    """
    Genetic Seed Core (GSC) - EXACT specification implementation
    """

    def __init__(self, ds: int = 128, alpha: float = 0.7, gamma: float = 0.95):
        super().__init__()
        self.ds = ds
        self.alpha = alpha
        self.gamma = gamma

        # EXACT INITIALIZATION FROM SPECIFICATION
        bound = alpha / (ds ** 0.5)
        self.S = nn.Parameter(torch.empty(ds, ds))
        nn.init.uniform_(self.S, a=-bound, b=bound)

    def project(self) -> "GeneticSeedCore":
        """
        EXACT PROJECTION FROM SPECIFICATION
        """
        with torch.no_grad():
            nrm = torch.norm(self.S, p='fro')
            if nrm > self.gamma:
                self.S.data = self.S.data * (self.gamma / nrm)
        return self

    def get_seed(self) -> torch.Tensor:
        return self.S

    def get_frobenius_norm(self) -> torch.Tensor:
        return torch.norm(self.S, p='fro')
